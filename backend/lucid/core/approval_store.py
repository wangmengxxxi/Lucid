"""HITL 风险审批显式状态机持久化仓储（PostgreSQL + InMemory 双实现，支持自动超期失效）。"""

from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, dt_to_iso, iso_to_dt, json_dumps, json_loads
from lucid.schemas import ApprovalItem, ApprovalStatus, RiskLevel


class ApprovalStore(Protocol):
    """审批记录仓储接口。"""

    async def create(self, item: ApprovalItem) -> ApprovalItem: ...

    async def get(self, approval_id: str) -> Optional[ApprovalItem]: ...

    async def list_approvals(
        self,
        *,
        status: Optional[ApprovalStatus] = None,
        session_id: Optional[str] = None,
        dag_run_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[ApprovalItem]: ...

    async def claim_pending(self, approval_id: str) -> Optional[ApprovalItem]: ...

    async def update_resolution(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        edited_args: Optional[dict[str, Any]] = None,
        decision_note: str = "",
        execution_status: Optional[str] = None,
        execution_result: str = "",
        resolved_at: Optional[datetime] = None,
    ) -> Optional[ApprovalItem]: ...

    async def expire_overdue(self, *, now: Optional[datetime] = None) -> int: ...

    async def delete_by_session(self, session_id: str) -> int: ...


class PostgresApprovalStore:
    """基于 PostgreSQL lucid_approvals 表的审批状态机仓储。"""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def create(self, item: ApprovalItem) -> ApprovalItem:
        sql = """
            INSERT INTO lucid_approvals (
                approval_id, session_id, run_id, parent_run_id, dag_run_id, node_id,
                tool_call_id, tool_name, source, server_name, risk_level, risk_reason,
                original_args, edited_args, conflict_warnings, status, decision_note,
                execution_status, execution_result, expires_at, created_at, resolved_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s
            )
            RETURNING *
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                sql,
                (
                    item.approval_id,
                    item.session_id,
                    item.run_id,
                    item.parent_run_id,
                    item.dag_run_id,
                    item.node_id,
                    item.tool_call_id,
                    item.tool_name,
                    item.source,
                    item.server_name,
                    item.risk_level.value,
                    item.risk_reason,
                    Jsonb(item.original_args),
                    Jsonb(item.edited_args) if item.edited_args is not None else None,
                    Jsonb(item.conflict_warnings),
                    item.status.value,
                    item.decision_note,
                    item.execution_status,
                    item.execution_result,
                    item.expires_at,
                    item.created_at,
                    item.resolved_at,
                ),
            )
            row = await cur.fetchone()
        return self._row_to_item(row)

    async def expire_overdue(self, *, now: Optional[datetime] = None) -> int:
        ref = now or datetime.now(timezone.utc)
        sql = """
            UPDATE lucid_approvals
            SET status = 'expired', resolved_at = COALESCE(resolved_at, %s)
            WHERE status = 'pending' AND expires_at <= %s
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (ref, ref))
            return cur.rowcount or 0

    async def get(self, approval_id: str) -> Optional[ApprovalItem]:
        await self.expire_overdue()
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM lucid_approvals WHERE approval_id = %s", (approval_id,))
            row = await cur.fetchone()
        return self._row_to_item(row) if row else None

    async def list_approvals(
        self,
        *,
        status: Optional[ApprovalStatus] = None,
        session_id: Optional[str] = None,
        dag_run_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[ApprovalItem]:
        await self.expire_overdue()
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = %s")
            params.append(status.value)
        if session_id:
            clauses.append("session_id = %s")
            params.append(session_id)
        if dag_run_id:
            clauses.append("dag_run_id = %s")
            params.append(dag_run_id)
        where_sql = " AND ".join(clauses) if clauses else "TRUE"
        params.append(max(1, min(limit, 500)))
        sql = f"SELECT * FROM lucid_approvals WHERE {where_sql} ORDER BY created_at DESC LIMIT %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, tuple(params))
            rows = await cur.fetchall()
        return [self._row_to_item(r) for r in rows]

    async def claim_pending(self, approval_id: str) -> Optional[ApprovalItem]:
        """H5: 原子抢占一条处于 pending 且未在执行中的审批单，防止并发双花重复触发外部副作用。"""
        await self.expire_overdue()
        sql = """
            UPDATE lucid_approvals
            SET execution_status = 'running'
            WHERE approval_id = %s
              AND status = 'pending'
              AND (execution_status IS NULL OR execution_status <> 'running')
            RETURNING *
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (approval_id,))
            row = await cur.fetchone()
        return self._row_to_item(row) if row else None

    async def update_resolution(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        edited_args: Optional[dict[str, Any]] = None,
        decision_note: str = "",
        execution_status: Optional[str] = None,
        execution_result: str = "",
        resolved_at: Optional[datetime] = None,
    ) -> Optional[ApprovalItem]:
        now = resolved_at or datetime.now(timezone.utc)
        sql = """
            UPDATE lucid_approvals
            SET status = %s,
                edited_args = COALESCE(%s, edited_args),
                decision_note = %s,
                execution_status = %s,
                execution_result = %s,
                resolved_at = %s
            WHERE approval_id = %s AND status = 'pending'
            RETURNING *
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                sql,
                (
                    status.value,
                    Jsonb(edited_args) if edited_args is not None else None,
                    decision_note,
                    execution_status,
                    execution_result,
                    now,
                    approval_id,
                ),
            )
            row = await cur.fetchone()
        return self._row_to_item(row) if row else None

    async def delete_by_session(self, session_id: str) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute("DELETE FROM lucid_approvals WHERE session_id = %s", (session_id,))
            return cur.rowcount or 0

    @staticmethod
    def _row_to_item(row: dict) -> ApprovalItem:
        return ApprovalItem(
            approval_id=row["approval_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            parent_run_id=row["parent_run_id"],
            dag_run_id=row["dag_run_id"],
            node_id=row["node_id"],
            tool_call_id=row["tool_call_id"] or "",
            tool_name=row["tool_name"],
            source=row["source"] or "mcp",
            server_name=row["server_name"],
            risk_level=RiskLevel(row["risk_level"]),
            risk_reason=row["risk_reason"] or "",
            original_args=dict(row["original_args"] or {}),
            edited_args=dict(row["edited_args"]) if row["edited_args"] is not None else None,
            conflict_warnings=list(row["conflict_warnings"] or []),
            status=ApprovalStatus(row["status"]),
            decision_note=row["decision_note"] or "",
            execution_status=row["execution_status"],
            execution_result=row["execution_result"] or "",
            expires_at=row["expires_at"],
            created_at=row["created_at"],
            resolved_at=row["resolved_at"],
        )


class InMemoryApprovalStore:
    """单元测试专用内存态审批状态机仓储。"""

    def __init__(self) -> None:
        self._items: dict[str, ApprovalItem] = {}

    async def create(self, item: ApprovalItem) -> ApprovalItem:
        copied = item.model_copy(deep=True)
        self._items[copied.approval_id] = copied
        return copied.model_copy(deep=True)

    async def expire_overdue(self, *, now: Optional[datetime] = None) -> int:
        ref = now or datetime.now(timezone.utc)
        count = 0
        for aid, item in list(self._items.items()):
            exp = item.expires_at
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            if item.status == ApprovalStatus.PENDING and exp <= ref:
                self._items[aid] = item.model_copy(
                    update={"status": ApprovalStatus.EXPIRED, "resolved_at": item.resolved_at or ref}
                )
                count += 1
        return count

    async def get(self, approval_id: str) -> Optional[ApprovalItem]:
        await self.expire_overdue()
        item = self._items.get(approval_id)
        return item.model_copy(deep=True) if item else None

    async def list_approvals(
        self,
        *,
        status: Optional[ApprovalStatus] = None,
        session_id: Optional[str] = None,
        dag_run_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[ApprovalItem]:
        await self.expire_overdue()
        out = [
            item.model_copy(deep=True)
            for item in self._items.values()
            if (status is None or item.status == status)
            and (session_id is None or item.session_id == session_id)
            and (dag_run_id is None or item.dag_run_id == dag_run_id)
        ]
        out.sort(key=lambda x: x.created_at, reverse=True)
        return out[: max(1, min(limit, 500))]

    async def claim_pending(self, approval_id: str) -> Optional[ApprovalItem]:
        await self.expire_overdue()
        item = self._items.get(approval_id)
        if item is None or item.status != ApprovalStatus.PENDING or item.execution_status == "running":
            return None
        claimed = item.model_copy(update={"execution_status": "running"})
        self._items[approval_id] = claimed
        return claimed.model_copy(deep=True)

    async def update_resolution(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        edited_args: Optional[dict[str, Any]] = None,
        decision_note: str = "",
        execution_status: Optional[str] = None,
        execution_result: str = "",
        resolved_at: Optional[datetime] = None,
    ) -> Optional[ApprovalItem]:
        item = self._items.get(approval_id)
        if item is None or item.status != ApprovalStatus.PENDING:
            return None
        now = resolved_at or datetime.now(timezone.utc)
        updated = item.model_copy(
            update={
                "status": status,
                "edited_args": dict(edited_args) if edited_args is not None else item.edited_args,
                "decision_note": decision_note,
                "execution_status": execution_status,
                "execution_result": execution_result,
                "resolved_at": now,
            }
        )
        self._items[approval_id] = updated
        return updated.model_copy(deep=True)

    async def delete_by_session(self, session_id: str) -> int:
        targets = [k for k, v in self._items.items() if v.session_id == session_id]
        for k in targets:
            del self._items[k]
        return len(targets)


class SqliteApprovalStore:
    """基于 SQLite lucid_approvals 表的审批状态机仓储（支持原子 claim_pending 防并发双花）。"""

    def __init__(self, db: SQLiteDatabaseManager) -> None:
        self._db = db

    async def create(self, item: ApprovalItem) -> ApprovalItem:
        row = await self._db.execute_write_returning_one(
            """
            INSERT INTO lucid_approvals (
                approval_id, session_id, run_id, parent_run_id, dag_run_id, node_id,
                tool_call_id, tool_name, source, server_name, risk_level, risk_reason,
                original_args, edited_args, conflict_warnings, status, decision_note,
                execution_status, execution_result, expires_at, created_at, resolved_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING *
            """,
            (
                item.approval_id,
                item.session_id,
                item.run_id,
                item.parent_run_id,
                item.dag_run_id,
                item.node_id,
                item.tool_call_id,
                item.tool_name,
                item.source,
                item.server_name,
                item.risk_level.value,
                item.risk_reason,
                json_dumps(item.original_args),
                json_dumps(item.edited_args) if item.edited_args is not None else None,
                json_dumps(item.conflict_warnings),
                item.status.value,
                item.decision_note,
                item.execution_status,
                item.execution_result,
                dt_to_iso(item.expires_at),
                dt_to_iso(item.created_at),
                dt_to_iso(item.resolved_at),
            ),
        )
        assert row is not None
        return self._row_to_item(row)

    async def expire_overdue(self, *, now: Optional[datetime] = None) -> int:
        ref_iso = dt_to_iso(now or datetime.now(timezone.utc))
        return await self._db.execute_write(
            """
            UPDATE lucid_approvals
            SET status = 'expired', resolved_at = COALESCE(resolved_at, ?)
            WHERE status = 'pending' AND expires_at <= ?
            """,
            (ref_iso, ref_iso),
        )

    async def get(self, approval_id: str) -> Optional[ApprovalItem]:
        await self.expire_overdue()
        row = await self._db.fetch_one(
            "SELECT * FROM lucid_approvals WHERE approval_id = ?", (approval_id,)
        )
        return self._row_to_item(row) if row else None

    async def list_approvals(
        self,
        *,
        status: Optional[ApprovalStatus] = None,
        session_id: Optional[str] = None,
        dag_run_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[ApprovalItem]:
        await self.expire_overdue()
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if dag_run_id:
            clauses.append("dag_run_id = ?")
            params.append(dag_run_id)
        where_sql = " AND ".join(clauses) if clauses else "1=1"
        params.append(max(1, min(limit, 500)))
        rows = await self._db.fetch_all(
            f"SELECT * FROM lucid_approvals WHERE {where_sql} ORDER BY created_at DESC LIMIT ?",
            params,
        )
        return [self._row_to_item(r) for r in rows]

    async def claim_pending(self, approval_id: str) -> Optional[ApprovalItem]:
        """原子抢占 pending 审批单，结合 write_lock + BEGIN IMMEDIATE 确保并发双击仅 1 次成功。"""
        ref_iso = dt_to_iso(datetime.now(timezone.utc))
        async with self._db.transaction() as conn:
            await conn.execute(
                """
                UPDATE lucid_approvals
                SET status = 'expired', resolved_at = COALESCE(resolved_at, ?)
                WHERE status = 'pending' AND expires_at <= ?
                """,
                (ref_iso, ref_iso),
            )
            cur = await conn.execute(
                """
                UPDATE lucid_approvals
                SET execution_status = 'running'
                WHERE approval_id = ?
                  AND status = 'pending'
                  AND (execution_status IS NULL OR execution_status <> 'running')
                RETURNING *
                """,
                (approval_id,),
            )
            row = await cur.fetchone()
        return self._row_to_item(dict(row)) if row else None

    async def update_resolution(
        self,
        approval_id: str,
        *,
        status: ApprovalStatus,
        edited_args: Optional[dict[str, Any]] = None,
        decision_note: str = "",
        execution_status: Optional[str] = None,
        execution_result: str = "",
        resolved_at: Optional[datetime] = None,
    ) -> Optional[ApprovalItem]:
        now_iso = dt_to_iso(resolved_at or datetime.now(timezone.utc))
        row = await self._db.execute_write_returning_one(
            """
            UPDATE lucid_approvals
            SET status = ?,
                edited_args = COALESCE(?, edited_args),
                decision_note = ?,
                execution_status = ?,
                execution_result = ?,
                resolved_at = ?
            WHERE approval_id = ? AND status = 'pending'
            RETURNING *
            """,
            (
                status.value,
                json_dumps(edited_args) if edited_args is not None else None,
                decision_note,
                execution_status,
                execution_result,
                now_iso,
                approval_id,
            ),
        )
        return self._row_to_item(row) if row else None

    async def delete_by_session(self, session_id: str) -> int:
        return await self._db.execute_write(
            "DELETE FROM lucid_approvals WHERE session_id = ?", (session_id,)
        )

    @staticmethod
    def _row_to_item(row: dict) -> ApprovalItem:
        edited = json_loads(row["edited_args"], None) if row["edited_args"] is not None else None
        return ApprovalItem(
            approval_id=row["approval_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            parent_run_id=row["parent_run_id"],
            dag_run_id=row["dag_run_id"],
            node_id=row["node_id"],
            tool_call_id=row["tool_call_id"] or "",
            tool_name=row["tool_name"],
            source=row["source"] or "mcp",
            server_name=row["server_name"],
            risk_level=RiskLevel(row["risk_level"]),
            risk_reason=row["risk_reason"] or "",
            original_args=dict(json_loads(row["original_args"], {}) or {}),
            edited_args=dict(edited) if isinstance(edited, dict) else None,
            conflict_warnings=list(json_loads(row["conflict_warnings"], []) or []),
            status=ApprovalStatus(row["status"]),
            decision_note=row["decision_note"] or "",
            execution_status=row["execution_status"],
            execution_result=row["execution_result"] or "",
            expires_at=iso_to_dt(row["expires_at"]) or datetime.now(timezone.utc),
            created_at=iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
            resolved_at=iso_to_dt(row["resolved_at"]),
        )
