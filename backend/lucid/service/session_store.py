"""会话元数据仓储（PostgreSQL 实现 + 测试用内存实现）。"""

from datetime import datetime, timezone
from typing import Literal, Optional, Protocol
from uuid import uuid4

from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, dt_to_iso, iso_to_dt
from lucid.schemas import SessionInfo, derive_workspace_memory_scope


class SessionStore(Protocol):
    """会话元数据仓储接口。"""

    async def create(
        self,
        *,
        title: str = "新对话",
        persona: str = "default",
        session_id: Optional[str] = None,
        session_type: Literal["chat", "task"] = "chat",
        task_id: Optional[str] = None,
        workspace_path: Optional[str] = None,
    ) -> SessionInfo: ...

    async def get(self, session_id: str) -> Optional[SessionInfo]: ...

    async def list_all(
        self,
        *,
        limit: int = 100,
        session_type: Optional[Literal["chat", "task"]] = None,
    ) -> list[SessionInfo]: ...

    async def touch(self, session_id: str, *, new_title: Optional[str] = None) -> Optional[SessionInfo]: ...

    async def set_workspace_path(
        self, session_id: str, workspace_path: Optional[str]
    ) -> Optional[SessionInfo]: ...

    async def delete(self, session_id: str) -> bool: ...


class PostgresSessionStore:
    """基于 PostgreSQL lucid_sessions 表的会话仓储。"""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def create(
        self,
        *,
        title: str = "新对话",
        persona: str = "default",
        session_id: Optional[str] = None,
        session_type: Literal["chat", "task"] = "chat",
        task_id: Optional[str] = None,
        workspace_path: Optional[str] = None,
    ) -> SessionInfo:
        sid = session_id or f"sess_{uuid4().hex[:12]}"
        now = datetime.now(timezone.utc)
        sql = """
            INSERT INTO lucid_sessions (
                session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                sql, (sid, title, persona, session_type, task_id, workspace_path, now, now)
            )
            row = await cur.fetchone()
        return self._row_to_session(row)

    async def get(self, session_id: str) -> Optional[SessionInfo]:
        sql = """
            SELECT session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            FROM lucid_sessions
            WHERE session_id = %s
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id,))
            row = await cur.fetchone()
        return self._row_to_session(row) if row else None

    async def list_all(
        self,
        *,
        limit: int = 100,
        session_type: Optional[Literal["chat", "task"]] = None,
    ) -> list[SessionInfo]:
        capped = max(1, min(limit, 500))
        async with self._pool.connection() as conn:
            if session_type is not None:
                cur = await conn.execute(
                    """
                    SELECT session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
                    FROM lucid_sessions
                    WHERE session_type = %s
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (session_type, capped),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
                    FROM lucid_sessions
                    ORDER BY updated_at DESC
                    LIMIT %s
                    """,
                    (capped,),
                )
            rows = await cur.fetchall()
        return [self._row_to_session(row) for row in rows]

    async def touch(self, session_id: str, *, new_title: Optional[str] = None) -> Optional[SessionInfo]:
        now = datetime.now(timezone.utc)
        if new_title is not None:
            sql = """
                UPDATE lucid_sessions
                SET updated_at = %s, title = %s
                WHERE session_id = %s
                RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            """
            params = (now, new_title, session_id)
        else:
            sql = """
                UPDATE lucid_sessions
                SET updated_at = %s
                WHERE session_id = %s
                RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            """
            params = (now, session_id)

        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            row = await cur.fetchone()
        return self._row_to_session(row) if row else None

    async def set_workspace_path(
        self, session_id: str, workspace_path: Optional[str]
    ) -> Optional[SessionInfo]:
        now = datetime.now(timezone.utc)
        sql = """
            UPDATE lucid_sessions
            SET workspace_path = %s, updated_at = %s
            WHERE session_id = %s
            RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (workspace_path, now, session_id))
            row = await cur.fetchone()
        return self._row_to_session(row) if row else None

    async def delete(self, session_id: str) -> bool:
        sql = "DELETE FROM lucid_sessions WHERE session_id = %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id,))
            return (cur.rowcount or 0) > 0

    @staticmethod
    def _row_to_session(row: dict) -> SessionInfo:
        return SessionInfo(
            session_id=row["session_id"],
            title=row["title"],
            persona=row["persona"],
            session_type=row.get("session_type") or "chat",
            task_id=row.get("task_id"),
            workspace_path=row.get("workspace_path"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class InMemorySessionStore:
    """单元测试专用内存会话仓储。"""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionInfo] = {}

    async def create(
        self,
        *,
        title: str = "新对话",
        persona: str = "default",
        session_id: Optional[str] = None,
        session_type: Literal["chat", "task"] = "chat",
        task_id: Optional[str] = None,
        workspace_path: Optional[str] = None,
    ) -> SessionInfo:
        sid = session_id or f"sess_{uuid4().hex[:12]}"
        now = datetime.now(timezone.utc)
        info = SessionInfo(
            session_id=sid,
            title=title,
            persona=persona,
            session_type=session_type,
            task_id=task_id,
            workspace_path=workspace_path,
            created_at=now,
            updated_at=now,
        )
        self._sessions[sid] = info
        return info

    async def get(self, session_id: str) -> Optional[SessionInfo]:
        return self._sessions.get(session_id)

    async def list_all(
        self,
        *,
        limit: int = 100,
        session_type: Optional[Literal["chat", "task"]] = None,
    ) -> list[SessionInfo]:
        items = [
            s
            for s in self._sessions.values()
            if session_type is None or s.session_type == session_type
        ]
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items[: max(1, min(limit, 500))]

    async def touch(self, session_id: str, *, new_title: Optional[str] = None) -> Optional[SessionInfo]:
        info = self._sessions.get(session_id)
        if info is None:
            return None
        updated = info.model_copy(
            update={
                "updated_at": datetime.now(timezone.utc),
                "title": new_title if new_title is not None else info.title,
            }
        )
        self._sessions[session_id] = updated
        return updated

    async def set_workspace_path(
        self, session_id: str, workspace_path: Optional[str]
    ) -> Optional[SessionInfo]:
        info = self._sessions.get(session_id)
        if info is None:
            return None
        updated = info.model_copy(
            update={
                "workspace_path": workspace_path,
                "memory_scope": derive_workspace_memory_scope(workspace_path),
                "updated_at": datetime.now(timezone.utc),
            }
        )
        self._sessions[session_id] = updated
        return updated

    async def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None


class SqliteSessionStore:
    """基于 SQLite lucid_sessions 表的会话仓储。"""

    def __init__(self, db: SQLiteDatabaseManager) -> None:
        self._db = db

    async def create(
        self,
        *,
        title: str = "新对话",
        persona: str = "default",
        session_id: Optional[str] = None,
        session_type: Literal["chat", "task"] = "chat",
        task_id: Optional[str] = None,
        workspace_path: Optional[str] = None,
    ) -> SessionInfo:
        sid = session_id or f"sess_{uuid4().hex[:12]}"
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        row = await self._db.execute_write_returning_one(
            """
            INSERT INTO lucid_sessions (
                session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            """,
            (sid, title, persona, session_type, task_id, workspace_path, now_iso, now_iso),
        )
        assert row is not None
        return self._row_to_session(row)

    async def get(self, session_id: str) -> Optional[SessionInfo]:
        row = await self._db.fetch_one(
            """
            SELECT session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            FROM lucid_sessions
            WHERE session_id = ?
            """,
            (session_id,),
        )
        return self._row_to_session(row) if row else None

    async def list_all(
        self,
        *,
        limit: int = 100,
        session_type: Optional[Literal["chat", "task"]] = None,
    ) -> list[SessionInfo]:
        capped = max(1, min(limit, 500))
        if session_type is not None:
            rows = await self._db.fetch_all(
                """
                SELECT session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
                FROM lucid_sessions
                WHERE session_type = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (session_type, capped),
            )
        else:
            rows = await self._db.fetch_all(
                """
                SELECT session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
                FROM lucid_sessions
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (capped,),
            )
        return [self._row_to_session(row) for row in rows]

    async def touch(self, session_id: str, *, new_title: Optional[str] = None) -> Optional[SessionInfo]:
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        if new_title is not None:
            row = await self._db.execute_write_returning_one(
                """
                UPDATE lucid_sessions
                SET updated_at = ?, title = ?
                WHERE session_id = ?
                RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
                """,
                (now_iso, new_title, session_id),
            )
        else:
            row = await self._db.execute_write_returning_one(
                """
                UPDATE lucid_sessions
                SET updated_at = ?
                WHERE session_id = ?
                RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
                """,
                (now_iso, session_id),
            )
        return self._row_to_session(row) if row else None

    async def set_workspace_path(
        self, session_id: str, workspace_path: Optional[str]
    ) -> Optional[SessionInfo]:
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        row = await self._db.execute_write_returning_one(
            """
            UPDATE lucid_sessions
            SET workspace_path = ?, updated_at = ?
            WHERE session_id = ?
            RETURNING session_id, title, persona, session_type, task_id, workspace_path, created_at, updated_at
            """,
            (workspace_path, now_iso, session_id),
        )
        return self._row_to_session(row) if row else None

    async def delete(self, session_id: str) -> bool:
        count = await self._db.execute_write("DELETE FROM lucid_sessions WHERE session_id = ?", (session_id,))
        return count > 0

    @staticmethod
    def _row_to_session(row: dict) -> SessionInfo:
        created = iso_to_dt(row["created_at"]) or datetime.now(timezone.utc)
        updated = iso_to_dt(row["updated_at"]) or created
        return SessionInfo(
            session_id=row["session_id"],
            title=row["title"],
            persona=row["persona"],
            session_type=row.get("session_type") or "chat",
            task_id=row.get("task_id"),
            workspace_path=row.get("workspace_path"),
            created_at=created,
            updated_at=updated,
        )
