"""后台长任务运行态仓储（Protocol + InMemory + PostgreSQL 双实现）。"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Optional, Protocol

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, dt_to_iso, iso_to_dt, json_dumps, json_loads
from lucid.schemas import RunRecord, RunStatus, SteerNote


class RunStore(Protocol):
    """后台运行态存储抽象协议。"""

    async def save(self, record: RunRecord) -> None: ...

    async def get(self, run_id: str) -> Optional[RunRecord]: ...

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        status: Optional[RunStatus] = None,
        limit: int = 50,
    ) -> list[RunRecord]: ...

    async def get_latest_by_session(self, session_id: str) -> Optional[RunRecord]: ...

    async def mark_stale_running_as_interrupted(self, reason: str) -> int: ...

    async def delete_by_session(self, session_id: str) -> int: ...


class InMemoryRunStore:
    """单元测试与零外依运行态仓储实现。"""

    def __init__(self) -> None:
        self._items: dict[str, RunRecord] = {}

    async def save(self, record: RunRecord) -> None:
        record.updated_at = datetime.now(timezone.utc)
        self._items[record.run_id] = record.model_copy(deep=True)

    async def get(self, run_id: str) -> Optional[RunRecord]:
        item = self._items.get(run_id)
        return item.model_copy(deep=True) if item is not None else None

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        status: Optional[RunStatus] = None,
        limit: int = 50,
    ) -> list[RunRecord]:
        items = list(self._items.values())
        if session_id is not None:
            items = [r for r in items if r.session_id == session_id]
        if status is not None:
            items = [r for r in items if r.status == status]
        items.sort(key=lambda r: r.created_at, reverse=True)
        return [r.model_copy(deep=True) for r in items[:limit]]

    async def get_latest_by_session(self, session_id: str) -> Optional[RunRecord]:
        rows = await self.list_runs(session_id=session_id, limit=1)
        return rows[0] if rows else None

    async def mark_stale_running_as_interrupted(self, reason: str) -> int:
        count = 0
        now = datetime.now(timezone.utc)
        for rec in self._items.values():
            if rec.status in (RunStatus.QUEUED, RunStatus.RUNNING):
                rec.status = RunStatus.PAUSED_INTERRUPTED
                rec.error_message = reason
                rec.progress_summary = "上次运行因服务重启中断，可点击从断点继续"
                rec.updated_at = now
                count += 1
        return count

    async def delete_by_session(self, session_id: str) -> int:
        to_del = [rid for rid, rec in self._items.items() if rec.session_id == session_id]
        for rid in to_del:
            del self._items[rid]
        return len(to_del)


class PostgresRunStore:
    """PostgreSQL 持久化后台运行态仓储。"""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    @staticmethod
    def _row_to_record(row: dict[str, Any]) -> RunRecord:
        raw_steers = row.get("steer_notes_json") or []
        if isinstance(raw_steers, str):
            raw_steers = json.loads(raw_steers)
        steers = [SteerNote.model_validate(item) for item in raw_steers]

        raw_approvals = row.get("pending_approvals_json") or []
        if isinstance(raw_approvals, str):
            raw_approvals = json.loads(raw_approvals)

        return RunRecord(
            run_id=row["run_id"],
            session_id=row["session_id"],
            status=RunStatus(row["status"]),
            prompt=row["prompt"],
            execution_mode=row["execution_mode"],
            dag_run_id=row.get("dag_run_id"),
            progress_summary=row.get("progress_summary") or "",
            partial_reply=row.get("partial_reply") or "",
            final_reply=row.get("final_reply") or "",
            error_message=row.get("error_message"),
            steer_notes=steers,
            pending_approvals=list(raw_approvals),
            duration_ms=row.get("duration_ms"),
            heartbeat_at=row["heartbeat_at"],
            started_at=row.get("started_at"),
            completed_at=row.get("completed_at"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    async def save(self, record: RunRecord) -> None:
        now = datetime.now(timezone.utc)
        record.updated_at = now
        steers_json = json.dumps([n.model_dump(mode="json") for n in record.steer_notes], ensure_ascii=False)
        approvals_json = json.dumps(record.pending_approvals, ensure_ascii=False)

        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO lucid_runs (
                    run_id, session_id, status, prompt, execution_mode,
                    dag_run_id, progress_summary, partial_reply, final_reply,
                    error_message, steer_notes_json, pending_approvals_json,
                    duration_ms, heartbeat_at, started_at, completed_at,
                    created_at, updated_at
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s::jsonb, %s::jsonb,
                    %s, %s, %s, %s,
                    %s, %s
                )
                ON CONFLICT (run_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    dag_run_id = EXCLUDED.dag_run_id,
                    progress_summary = EXCLUDED.progress_summary,
                    partial_reply = EXCLUDED.partial_reply,
                    final_reply = EXCLUDED.final_reply,
                    error_message = EXCLUDED.error_message,
                    steer_notes_json = EXCLUDED.steer_notes_json,
                    pending_approvals_json = EXCLUDED.pending_approvals_json,
                    duration_ms = EXCLUDED.duration_ms,
                    heartbeat_at = EXCLUDED.heartbeat_at,
                    started_at = EXCLUDED.started_at,
                    completed_at = EXCLUDED.completed_at,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    record.run_id,
                    record.session_id,
                    record.status.value,
                    record.prompt,
                    record.execution_mode,
                    record.dag_run_id,
                    record.progress_summary,
                    record.partial_reply,
                    record.final_reply,
                    record.error_message,
                    steers_json,
                    approvals_json,
                    record.duration_ms,
                    record.heartbeat_at,
                    record.started_at,
                    record.completed_at,
                    record.created_at,
                    record.updated_at,
                ),
            )

    async def get(self, run_id: str) -> Optional[RunRecord]:
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute("SELECT * FROM lucid_runs WHERE run_id = %s", (run_id,))
                row = await cur.fetchone()
                return self._row_to_record(row) if row is not None else None

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        status: Optional[RunStatus] = None,
        limit: int = 50,
    ) -> list[RunRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = %s")
            params.append(session_id)
        if status is not None:
            clauses.append("status = %s")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        async with self._pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    f"SELECT * FROM lucid_runs {where_sql} ORDER BY created_at DESC LIMIT %s",
                    params,
                )
                rows = await cur.fetchall()
                return [self._row_to_record(r) for r in rows]

    async def get_latest_by_session(self, session_id: str) -> Optional[RunRecord]:
        rows = await self.list_runs(session_id=session_id, limit=1)
        return rows[0] if rows else None

    async def mark_stale_running_as_interrupted(self, reason: str) -> int:
        now = datetime.now(timezone.utc)
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE lucid_runs
                    SET status = %s,
                        error_message = %s,
                        progress_summary = %s,
                        updated_at = %s
                    WHERE status IN ('queued', 'running')
                    """,
                    (
                        RunStatus.PAUSED_INTERRUPTED.value,
                        reason,
                        "上次运行因服务重启中断，可点击从断点继续",
                        now,
                    ),
                )
                return cur.rowcount or 0

    async def delete_by_session(self, session_id: str) -> int:
        async with self._pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("DELETE FROM lucid_runs WHERE session_id = %s", (session_id,))
                return cur.rowcount or 0


class SqliteRunStore:
    """SQLite 持久化后台运行态仓储。"""

    def __init__(self, db: SQLiteDatabaseManager) -> None:
        self._db = db

    @staticmethod
    def _row_to_record(row: dict[str, Any]) -> RunRecord:
        raw_steers = json_loads(row.get("steer_notes_json"), [])
        steers = [SteerNote.model_validate(item) for item in (raw_steers or [])]
        raw_approvals = json_loads(row.get("pending_approvals_json"), [])
        return RunRecord(
            run_id=row["run_id"],
            session_id=row["session_id"],
            status=RunStatus(row["status"]),
            prompt=row["prompt"],
            execution_mode=row["execution_mode"],
            dag_run_id=row.get("dag_run_id"),
            progress_summary=row.get("progress_summary") or "",
            partial_reply=row.get("partial_reply") or "",
            final_reply=row.get("final_reply") or "",
            error_message=row.get("error_message"),
            steer_notes=steers,
            pending_approvals=list(raw_approvals or []),
            duration_ms=row.get("duration_ms"),
            heartbeat_at=iso_to_dt(row["heartbeat_at"]) or datetime.now(timezone.utc),
            started_at=iso_to_dt(row.get("started_at")),
            completed_at=iso_to_dt(row.get("completed_at")),
            created_at=iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
            updated_at=iso_to_dt(row["updated_at"]) or datetime.now(timezone.utc),
        )

    async def save(self, record: RunRecord) -> None:
        now = datetime.now(timezone.utc)
        record.updated_at = now
        steers_json = json_dumps([n.model_dump(mode="json") for n in record.steer_notes])
        approvals_json = json_dumps(record.pending_approvals)
        await self._db.execute_write(
            """
            INSERT INTO lucid_runs (
                run_id, session_id, status, prompt, execution_mode,
                dag_run_id, progress_summary, partial_reply, final_reply,
                error_message, steer_notes_json, pending_approvals_json,
                duration_ms, heartbeat_at, started_at, completed_at,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (run_id) DO UPDATE SET
                status = excluded.status,
                dag_run_id = excluded.dag_run_id,
                progress_summary = excluded.progress_summary,
                partial_reply = excluded.partial_reply,
                final_reply = excluded.final_reply,
                error_message = excluded.error_message,
                steer_notes_json = excluded.steer_notes_json,
                pending_approvals_json = excluded.pending_approvals_json,
                duration_ms = excluded.duration_ms,
                heartbeat_at = excluded.heartbeat_at,
                started_at = excluded.started_at,
                completed_at = excluded.completed_at,
                updated_at = excluded.updated_at
            """,
            (
                record.run_id,
                record.session_id,
                record.status.value,
                record.prompt,
                record.execution_mode,
                record.dag_run_id,
                record.progress_summary,
                record.partial_reply,
                record.final_reply,
                record.error_message,
                steers_json,
                approvals_json,
                record.duration_ms,
                dt_to_iso(record.heartbeat_at),
                dt_to_iso(record.started_at),
                dt_to_iso(record.completed_at),
                dt_to_iso(record.created_at),
                dt_to_iso(record.updated_at),
            ),
        )

    async def get(self, run_id: str) -> Optional[RunRecord]:
        row = await self._db.fetch_one("SELECT * FROM lucid_runs WHERE run_id = ?", (run_id,))
        return self._row_to_record(row) if row is not None else None

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        status: Optional[RunStatus] = None,
        limit: int = 50,
    ) -> list[RunRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = await self._db.fetch_all(
            f"SELECT * FROM lucid_runs {where_sql} ORDER BY created_at DESC LIMIT ?",
            params,
        )
        return [self._row_to_record(r) for r in rows]

    async def get_latest_by_session(self, session_id: str) -> Optional[RunRecord]:
        rows = await self.list_runs(session_id=session_id, limit=1)
        return rows[0] if rows else None

    async def mark_stale_running_as_interrupted(self, reason: str) -> int:
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        return await self._db.execute_write(
            """
            UPDATE lucid_runs
            SET status = ?,
                error_message = ?,
                progress_summary = ?,
                updated_at = ?
            WHERE status IN ('queued', 'running')
            """,
            (
                RunStatus.PAUSED_INTERRUPTED.value,
                reason,
                "上次运行因服务重启中断，可点击从断点继续",
                now_iso,
            ),
        )

    async def delete_by_session(self, session_id: str) -> int:
        return await self._db.execute_write("DELETE FROM lucid_runs WHERE session_id = ?", (session_id,))
