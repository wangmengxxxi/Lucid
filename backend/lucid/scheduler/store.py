"""定时任务持久化仓储（PostgreSQL + InMemory 双实现）。"""

from datetime import datetime, timezone
from typing import Any, Optional, Protocol

from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, dt_to_iso, iso_to_dt
from lucid.schemas import MisfirePolicy, ScheduledTaskItem, TaskTriggerType


class TaskStore(Protocol):
    """定时任务仓储接口。"""

    async def create(self, item: ScheduledTaskItem) -> ScheduledTaskItem: ...

    async def get(self, task_id: str) -> Optional[ScheduledTaskItem]: ...

    async def list_all(self, *, enabled_only: bool = False, limit: int = 200) -> list[ScheduledTaskItem]: ...

    async def list_due(self, *, now: datetime, limit: int = 50) -> list[ScheduledTaskItem]: ...

    async def update(self, item: ScheduledTaskItem) -> ScheduledTaskItem: ...

    async def delete(self, task_id: str) -> bool: ...


class PostgresTaskStore:
    """基于 PostgreSQL lucid_scheduled_tasks 表的定时任务持久化仓储。"""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def create(self, item: ScheduledTaskItem) -> ScheduledTaskItem:
        sql = """
            INSERT INTO lucid_scheduled_tasks (
                task_id, name, description, prompt, trigger_type, cron_expr, interval_seconds, run_at,
                execution_mode, memory_scope, session_id, persona, misfire_policy, misfire_grace_seconds,
                enabled, next_run_at, last_run_at, last_status, last_summary, last_run_id, run_count,
                created_at, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s,
                %s, %s
            )
            RETURNING *
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                sql,
                (
                    item.task_id,
                    item.name,
                    item.description,
                    item.prompt,
                    item.trigger_type.value,
                    item.cron_expr,
                    item.interval_seconds,
                    item.run_at,
                    item.execution_mode,
                    item.memory_scope,
                    item.session_id,
                    item.persona,
                    item.misfire_policy.value,
                    item.misfire_grace_seconds,
                    item.enabled,
                    item.next_run_at,
                    item.last_run_at,
                    item.last_status,
                    item.last_summary,
                    item.last_run_id,
                    item.run_count,
                    item.created_at,
                    item.updated_at,
                ),
            )
            row = await cur.fetchone()
        return self._row_to_item(row)

    async def get(self, task_id: str) -> Optional[ScheduledTaskItem]:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM lucid_scheduled_tasks WHERE task_id = %s", (task_id,))
            row = await cur.fetchone()
        return self._row_to_item(row) if row else None

    async def list_all(self, *, enabled_only: bool = False, limit: int = 200) -> list[ScheduledTaskItem]:
        capped = max(1, min(limit, 500))
        async with self._pool.connection() as conn:
            if enabled_only:
                cur = await conn.execute(
                    """
                    SELECT * FROM lucid_scheduled_tasks
                    WHERE enabled = TRUE
                    ORDER BY COALESCE(next_run_at, created_at) ASC
                    LIMIT %s
                    """,
                    (capped,),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT * FROM lucid_scheduled_tasks
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (capped,),
                )
            rows = await cur.fetchall()
        return [self._row_to_item(r) for r in rows]

    async def list_due(self, *, now: datetime, limit: int = 50) -> list[ScheduledTaskItem]:
        sql = """
            SELECT * FROM lucid_scheduled_tasks
            WHERE enabled = TRUE AND next_run_at IS NOT NULL AND next_run_at <= %s
            ORDER BY next_run_at ASC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (now, max(1, min(limit, 200))))
            rows = await cur.fetchall()
        return [self._row_to_item(r) for r in rows]

    async def update(self, item: ScheduledTaskItem) -> ScheduledTaskItem:
        now = datetime.now(timezone.utc)
        sql = """
            UPDATE lucid_scheduled_tasks
            SET name = %s,
                description = %s,
                prompt = %s,
                trigger_type = %s,
                cron_expr = %s,
                interval_seconds = %s,
                run_at = %s,
                execution_mode = %s,
                memory_scope = %s,
                session_id = %s,
                persona = %s,
                misfire_policy = %s,
                misfire_grace_seconds = %s,
                enabled = %s,
                next_run_at = %s,
                last_run_at = %s,
                last_status = %s,
                last_summary = %s,
                last_run_id = %s,
                run_count = %s,
                updated_at = %s
            WHERE task_id = %s
            RETURNING *
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                sql,
                (
                    item.name,
                    item.description,
                    item.prompt,
                    item.trigger_type.value,
                    item.cron_expr,
                    item.interval_seconds,
                    item.run_at,
                    item.execution_mode,
                    item.memory_scope,
                    item.session_id,
                    item.persona,
                    item.misfire_policy.value,
                    item.misfire_grace_seconds,
                    item.enabled,
                    item.next_run_at,
                    item.last_run_at,
                    item.last_status,
                    item.last_summary,
                    item.last_run_id,
                    item.run_count,
                    now,
                    item.task_id,
                ),
            )
            row = await cur.fetchone()
        return self._row_to_item(row) if row else item

    async def delete(self, task_id: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute("DELETE FROM lucid_scheduled_tasks WHERE task_id = %s", (task_id,))
            return (cur.rowcount or 0) > 0

    @staticmethod
    def _row_to_item(row: dict[str, Any]) -> ScheduledTaskItem:
        return ScheduledTaskItem(
            task_id=row["task_id"],
            name=row["name"],
            description=row["description"] or "",
            prompt=row["prompt"],
            trigger_type=TaskTriggerType(row["trigger_type"]),
            cron_expr=row["cron_expr"],
            interval_seconds=row["interval_seconds"],
            run_at=row["run_at"],
            execution_mode=row["execution_mode"] or "auto",
            memory_scope=row["memory_scope"] or "global",
            session_id=row["session_id"],
            persona=row["persona"] or "default",
            misfire_policy=MisfirePolicy(row["misfire_policy"] or "skip"),
            misfire_grace_seconds=int(row["misfire_grace_seconds"] or 300),
            enabled=bool(row["enabled"]),
            next_run_at=row["next_run_at"],
            last_run_at=row["last_run_at"],
            last_status=row["last_status"],
            last_summary=row["last_summary"] or "",
            last_run_id=row["last_run_id"],
            run_count=int(row["run_count"] or 0),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class InMemoryTaskStore:
    """单元测试专用内存态定时任务仓储。"""

    def __init__(self) -> None:
        self._items: dict[str, ScheduledTaskItem] = {}

    async def create(self, item: ScheduledTaskItem) -> ScheduledTaskItem:
        copied = item.model_copy(deep=True)
        self._items[copied.task_id] = copied
        return copied.model_copy(deep=True)

    async def get(self, task_id: str) -> Optional[ScheduledTaskItem]:
        item = self._items.get(task_id)
        return item.model_copy(deep=True) if item else None

    async def list_all(self, *, enabled_only: bool = False, limit: int = 200) -> list[ScheduledTaskItem]:
        out = [
            i.model_copy(deep=True)
            for i in self._items.values()
            if (not enabled_only or i.enabled)
        ]
        out.sort(key=lambda x: x.created_at, reverse=True)
        return out[: max(1, min(limit, 500))]

    async def list_due(self, *, now: datetime, limit: int = 50) -> list[ScheduledTaskItem]:
        ref = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
        due: list[ScheduledTaskItem] = []
        for item in self._items.values():
            if not item.enabled or item.next_run_at is None:
                continue
            nxt = item.next_run_at if item.next_run_at.tzinfo else item.next_run_at.replace(tzinfo=timezone.utc)
            if nxt <= ref:
                due.append(item.model_copy(deep=True))
        due.sort(key=lambda x: x.next_run_at or ref)
        return due[: max(1, min(limit, 200))]

    async def update(self, item: ScheduledTaskItem) -> ScheduledTaskItem:
        updated = item.model_copy(deep=True, update={"updated_at": datetime.now(timezone.utc)})
        self._items[updated.task_id] = updated
        return updated.model_copy(deep=True)

    async def delete(self, task_id: str) -> bool:
        return self._items.pop(task_id, None) is not None


class SqliteTaskStore:
    """基于 SQLite lucid_scheduled_tasks 表的定时任务持久化仓储。"""

    def __init__(self, db: SQLiteDatabaseManager) -> None:
        self._db = db

    async def create(self, item: ScheduledTaskItem) -> ScheduledTaskItem:
        row = await self._db.execute_write_returning_one(
            """
            INSERT INTO lucid_scheduled_tasks (
                task_id, name, description, prompt, trigger_type, cron_expr, interval_seconds, run_at,
                execution_mode, memory_scope, session_id, persona, misfire_policy, misfire_grace_seconds,
                enabled, next_run_at, last_run_at, last_status, last_summary, last_run_id, run_count,
                created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING *
            """,
            (
                item.task_id,
                item.name,
                item.description,
                item.prompt,
                item.trigger_type.value,
                item.cron_expr,
                item.interval_seconds,
                dt_to_iso(item.run_at),
                item.execution_mode,
                item.memory_scope,
                item.session_id,
                item.persona,
                item.misfire_policy.value,
                item.misfire_grace_seconds,
                1 if item.enabled else 0,
                dt_to_iso(item.next_run_at),
                dt_to_iso(item.last_run_at),
                item.last_status,
                item.last_summary,
                item.last_run_id,
                item.run_count,
                dt_to_iso(item.created_at),
                dt_to_iso(item.updated_at),
            ),
        )
        assert row is not None
        return self._row_to_item(row)

    async def get(self, task_id: str) -> Optional[ScheduledTaskItem]:
        row = await self._db.fetch_one(
            "SELECT * FROM lucid_scheduled_tasks WHERE task_id = ?", (task_id,)
        )
        return self._row_to_item(row) if row else None

    async def list_all(self, *, enabled_only: bool = False, limit: int = 200) -> list[ScheduledTaskItem]:
        capped = max(1, min(limit, 500))
        if enabled_only:
            rows = await self._db.fetch_all(
                """
                SELECT * FROM lucid_scheduled_tasks
                WHERE enabled = 1
                ORDER BY COALESCE(next_run_at, created_at) ASC
                LIMIT ?
                """,
                (capped,),
            )
        else:
            rows = await self._db.fetch_all(
                "SELECT * FROM lucid_scheduled_tasks ORDER BY created_at DESC LIMIT ?",
                (capped,),
            )
        return [self._row_to_item(r) for r in rows]

    async def list_due(self, *, now: datetime, limit: int = 50) -> list[ScheduledTaskItem]:
        rows = await self._db.fetch_all(
            """
            SELECT * FROM lucid_scheduled_tasks
            WHERE enabled = 1 AND next_run_at IS NOT NULL AND next_run_at <= ?
            ORDER BY next_run_at ASC
            LIMIT ?
            """,
            (dt_to_iso(now), max(1, min(limit, 200))),
        )
        return [self._row_to_item(r) for r in rows]

    async def update(self, item: ScheduledTaskItem) -> ScheduledTaskItem:
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        row = await self._db.execute_write_returning_one(
            """
            UPDATE lucid_scheduled_tasks
            SET name = ?,
                description = ?,
                prompt = ?,
                trigger_type = ?,
                cron_expr = ?,
                interval_seconds = ?,
                run_at = ?,
                execution_mode = ?,
                memory_scope = ?,
                session_id = ?,
                persona = ?,
                misfire_policy = ?,
                misfire_grace_seconds = ?,
                enabled = ?,
                next_run_at = ?,
                last_run_at = ?,
                last_status = ?,
                last_summary = ?,
                last_run_id = ?,
                run_count = ?,
                updated_at = ?
            WHERE task_id = ?
            RETURNING *
            """,
            (
                item.name,
                item.description,
                item.prompt,
                item.trigger_type.value,
                item.cron_expr,
                item.interval_seconds,
                dt_to_iso(item.run_at),
                item.execution_mode,
                item.memory_scope,
                item.session_id,
                item.persona,
                item.misfire_policy.value,
                item.misfire_grace_seconds,
                1 if item.enabled else 0,
                dt_to_iso(item.next_run_at),
                dt_to_iso(item.last_run_at),
                item.last_status,
                item.last_summary,
                item.last_run_id,
                item.run_count,
                now_iso,
                item.task_id,
            ),
        )
        return self._row_to_item(row) if row else item

    async def delete(self, task_id: str) -> bool:
        count = await self._db.execute_write(
            "DELETE FROM lucid_scheduled_tasks WHERE task_id = ?", (task_id,)
        )
        return count > 0

    @staticmethod
    def _row_to_item(row: dict[str, Any]) -> ScheduledTaskItem:
        return ScheduledTaskItem(
            task_id=row["task_id"],
            name=row["name"],
            description=row["description"] or "",
            prompt=row["prompt"],
            trigger_type=TaskTriggerType(row["trigger_type"]),
            cron_expr=row["cron_expr"],
            interval_seconds=row["interval_seconds"],
            run_at=iso_to_dt(row["run_at"]),
            execution_mode=row["execution_mode"] or "auto",
            memory_scope=row["memory_scope"] or "global",
            session_id=row["session_id"],
            persona=row["persona"] or "default",
            misfire_policy=MisfirePolicy(row["misfire_policy"] or "skip"),
            misfire_grace_seconds=int(row["misfire_grace_seconds"] or 300),
            enabled=bool(row["enabled"]),
            next_run_at=iso_to_dt(row["next_run_at"]),
            last_run_at=iso_to_dt(row["last_run_at"]),
            last_status=row["last_status"],
            last_summary=row["last_summary"] or "",
            last_run_id=row["last_run_id"],
            run_count=int(row["run_count"] or 0),
            created_at=iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
            updated_at=iso_to_dt(row["updated_at"]) or datetime.now(timezone.utc),
        )
