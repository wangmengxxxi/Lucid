"""DAG 执行轨迹与黑板状态持久化仓储（PostgreSQL + InMemory 双实现）。"""

from datetime import datetime, timezone
from typing import Optional, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, dt_to_iso, iso_to_dt, json_dumps, json_loads
from lucid.schemas import DAGNodeRecord, DAGRunRecord, DAGRunStatus, TaskPlan


class DAGRunStore(Protocol):
    """DAG 执行轨迹仓储接口。"""

    async def save(self, record: DAGRunRecord) -> None: ...

    async def get(self, dag_run_id: str) -> Optional[DAGRunRecord]: ...

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[DAGRunRecord]: ...

    async def delete_by_session(self, session_id: str) -> int: ...


class PostgresDAGRunStore:
    """基于 PostgreSQL lucid_dag_runs 表的持久化仓储。"""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def save(self, record: DAGRunRecord) -> None:
        now = datetime.now(timezone.utc)
        record.updated_at = now
        nodes_dump = {nid: n.model_dump(mode="json") for nid, n in record.nodes.items()}
        sql = """
            INSERT INTO lucid_dag_runs (
                dag_run_id, session_id, run_id, goal, status,
                plan_json, nodes_json, blackboard_json, final_summary,
                replan_count, duration_ms, created_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (dag_run_id) DO UPDATE SET
                status = EXCLUDED.status,
                plan_json = EXCLUDED.plan_json,
                nodes_json = EXCLUDED.nodes_json,
                blackboard_json = EXCLUDED.blackboard_json,
                final_summary = EXCLUDED.final_summary,
                replan_count = EXCLUDED.replan_count,
                duration_ms = EXCLUDED.duration_ms,
                updated_at = EXCLUDED.updated_at
        """
        async with self._pool.connection() as conn:
            await conn.execute(
                sql,
                (
                    record.dag_run_id,
                    record.session_id,
                    record.run_id,
                    record.goal,
                    record.status.value,
                    Jsonb(record.plan.model_dump(mode="json")),
                    Jsonb(nodes_dump),
                    Jsonb(record.blackboard),
                    record.final_summary,
                    record.replan_count,
                    record.duration_ms,
                    record.created_at,
                    now,
                ),
            )

    async def get(self, dag_run_id: str) -> Optional[DAGRunRecord]:
        sql = "SELECT * FROM lucid_dag_runs WHERE dag_run_id = %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (dag_run_id,))
            row = await cur.fetchone()
        return self._row_to_record(row) if row else None

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[DAGRunRecord]:
        capped = max(1, min(limit, 200))
        async with self._pool.connection() as conn:
            if session_id:
                cur = await conn.execute(
                    """
                    SELECT * FROM lucid_dag_runs
                    WHERE session_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (session_id, capped),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM lucid_dag_runs ORDER BY created_at DESC LIMIT %s",
                    (capped,),
                )
            rows = await cur.fetchall()
        return [self._row_to_record(r) for r in rows]

    async def delete_by_session(self, session_id: str) -> int:
        sql = "DELETE FROM lucid_dag_runs WHERE session_id = %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id,))
            return cur.rowcount or 0

    @staticmethod
    def _row_to_record(row: dict) -> DAGRunRecord:
        plan = TaskPlan.model_validate(row["plan_json"] or {"goal": row["goal"], "nodes": []})
        raw_nodes = row["nodes_json"] or {}
        nodes = {nid: DAGNodeRecord.model_validate(val) for nid, val in raw_nodes.items()}
        return DAGRunRecord(
            dag_run_id=row["dag_run_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            goal=row["goal"],
            status=DAGRunStatus(row["status"]),
            plan=plan,
            nodes=nodes,
            blackboard=dict(row["blackboard_json"] or {}),
            final_summary=row["final_summary"] or "",
            replan_count=int(row["replan_count"] or 0),
            duration_ms=row["duration_ms"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class InMemoryDAGRunStore:
    """单元测试专用内存态 DAG 轨迹仓储。"""

    def __init__(self) -> None:
        self._runs: dict[str, DAGRunRecord] = {}

    async def save(self, record: DAGRunRecord) -> None:
        record.updated_at = datetime.now(timezone.utc)
        self._runs[record.dag_run_id] = record.model_copy(deep=True)

    async def get(self, dag_run_id: str) -> Optional[DAGRunRecord]:
        rec = self._runs.get(dag_run_id)
        return rec.model_copy(deep=True) if rec else None

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[DAGRunRecord]:
        items = list(self._runs.values())
        if session_id:
            items = [i for i in items if i.session_id == session_id]
        items.sort(key=lambda x: x.created_at, reverse=True)
        return [i.model_copy(deep=True) for i in items[: max(1, min(limit, 200))]]

    async def delete_by_session(self, session_id: str) -> int:
        targets = [k for k, v in self._runs.items() if v.session_id == session_id]
        for k in targets:
            del self._runs[k]
        return len(targets)


class SqliteDAGRunStore:
    """基于 SQLite lucid_dag_runs 表的持久化仓储。"""

    def __init__(self, db: SQLiteDatabaseManager) -> None:
        self._db = db

    async def save(self, record: DAGRunRecord) -> None:
        now = datetime.now(timezone.utc)
        record.updated_at = now
        nodes_dump = {nid: n.model_dump(mode="json") for nid, n in record.nodes.items()}
        await self._db.execute_write(
            """
            INSERT INTO lucid_dag_runs (
                dag_run_id, session_id, run_id, goal, status,
                plan_json, nodes_json, blackboard_json, final_summary,
                replan_count, duration_ms, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (dag_run_id) DO UPDATE SET
                status = excluded.status,
                plan_json = excluded.plan_json,
                nodes_json = excluded.nodes_json,
                blackboard_json = excluded.blackboard_json,
                final_summary = excluded.final_summary,
                replan_count = excluded.replan_count,
                duration_ms = excluded.duration_ms,
                updated_at = excluded.updated_at
            """,
            (
                record.dag_run_id,
                record.session_id,
                record.run_id,
                record.goal,
                record.status.value,
                json_dumps(record.plan.model_dump(mode="json")),
                json_dumps(nodes_dump),
                json_dumps(record.blackboard),
                record.final_summary,
                record.replan_count,
                record.duration_ms,
                dt_to_iso(record.created_at),
                dt_to_iso(now),
            ),
        )

    async def get(self, dag_run_id: str) -> Optional[DAGRunRecord]:
        row = await self._db.fetch_one(
            "SELECT * FROM lucid_dag_runs WHERE dag_run_id = ?", (dag_run_id,)
        )
        return self._row_to_record(row) if row else None

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[DAGRunRecord]:
        capped = max(1, min(limit, 200))
        if session_id:
            rows = await self._db.fetch_all(
                "SELECT * FROM lucid_dag_runs WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, capped),
            )
        else:
            rows = await self._db.fetch_all(
                "SELECT * FROM lucid_dag_runs ORDER BY created_at DESC LIMIT ?",
                (capped,),
            )
        return [self._row_to_record(r) for r in rows]

    async def delete_by_session(self, session_id: str) -> int:
        return await self._db.execute_write(
            "DELETE FROM lucid_dag_runs WHERE session_id = ?", (session_id,)
        )

    @staticmethod
    def _row_to_record(row: dict) -> DAGRunRecord:
        plan_data = json_loads(row["plan_json"], None) or {"goal": row["goal"], "nodes": []}
        plan = TaskPlan.model_validate(plan_data)
        raw_nodes = json_loads(row["nodes_json"], {}) or {}
        nodes = {nid: DAGNodeRecord.model_validate(val) for nid, val in raw_nodes.items()}
        blackboard = json_loads(row["blackboard_json"], {}) or {}
        return DAGRunRecord(
            dag_run_id=row["dag_run_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            goal=row["goal"],
            status=DAGRunStatus(row["status"]),
            plan=plan,
            nodes=nodes,
            blackboard=dict(blackboard),
            final_summary=row["final_summary"] or "",
            replan_count=int(row["replan_count"] or 0),
            duration_ms=row["duration_ms"],
            created_at=iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
            updated_at=iso_to_dt(row["updated_at"]) or datetime.now(timezone.utc),
        )
