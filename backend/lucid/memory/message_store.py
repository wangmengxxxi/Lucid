"""独立全量对话消息仓储（PG + InMemory），解耦前端历史回放与工作记忆窗口裁剪。"""

from datetime import datetime, timezone
from typing import Any, Optional, Protocol
from uuid import uuid4

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, dt_to_iso, json_dumps, json_loads
from lucid.schemas import ChatMessageDTO


class MessageStore(Protocol):
    """全量历史消息仓储接口。"""

    async def append_many(
        self,
        session_id: str,
        messages: list[ChatMessageDTO],
        *,
        run_id: Optional[str] = None,
    ) -> int: ...

    async def list_by_session(self, session_id: str, *, limit: int = 500) -> list[ChatMessageDTO]: ...

    async def count_human_turns(self, session_id: str) -> int: ...

    async def delete_by_session(self, session_id: str) -> int: ...


class PostgresMessageStore:
    """基于 PostgreSQL lucid_messages 表的全量对话持久化仓储。"""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def append_many(
        self,
        session_id: str,
        messages: list[ChatMessageDTO],
        *,
        run_id: Optional[str] = None,
    ) -> int:
        if not messages:
            return 0
        now = datetime.now(timezone.utc)
        sql = """
            INSERT INTO lucid_messages (
                message_id, session_id, run_id, role, content, name, tool_calls, artifact_id, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        async with self._pool.connection() as conn:
            for msg in messages:
                await conn.execute(
                    sql,
                    (
                        f"msg_{uuid4().hex[:14]}",
                        session_id,
                        msg.run_id or run_id,
                        msg.role,
                        msg.content,
                        msg.name,
                        Jsonb(msg.tool_calls or []),
                        msg.artifact_id,
                        now,
                    ),
                )
        return len(messages)

    async def list_by_session(self, session_id: str, *, limit: int = 500) -> list[ChatMessageDTO]:
        capped = max(1, min(limit, 2000))
        sql = """
            SELECT role, content, name, tool_calls, run_id, artifact_id
            FROM lucid_messages
            WHERE session_id = %s
            ORDER BY seq_no ASC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id, capped))
            rows = await cur.fetchall()
        return [
            ChatMessageDTO(
                role=row["role"],
                content=row["content"] or "",
                name=row["name"],
                tool_calls=list(row["tool_calls"] or []),
                run_id=row["run_id"],
                artifact_id=row["artifact_id"],
            )
            for row in rows
        ]

    async def count_human_turns(self, session_id: str) -> int:
        sql = "SELECT COUNT(*) AS cnt FROM lucid_messages WHERE session_id = %s AND role = 'human'"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id,))
            row = await cur.fetchone()
        return int(row["cnt"]) if row else 0

    async def delete_by_session(self, session_id: str) -> int:
        sql = "DELETE FROM lucid_messages WHERE session_id = %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id,))
            return cur.rowcount or 0


class InMemoryMessageStore:
    """单元测试专用内存全量消息仓储。"""

    def __init__(self) -> None:
        self._by_session: dict[str, list[ChatMessageDTO]] = {}

    async def append_many(
        self,
        session_id: str,
        messages: list[ChatMessageDTO],
        *,
        run_id: Optional[str] = None,
    ) -> int:
        if not messages:
            return 0
        bucket = self._by_session.setdefault(session_id, [])
        for msg in messages:
            bucket.append(
                msg.model_copy(update={"run_id": msg.run_id or run_id})
                if run_id and not msg.run_id
                else msg.model_copy()
            )
        return len(messages)

    async def list_by_session(self, session_id: str, *, limit: int = 500) -> list[ChatMessageDTO]:
        capped = max(1, min(limit, 2000))
        return list(self._by_session.get(session_id, [])[:capped])

    async def count_human_turns(self, session_id: str) -> int:
        return sum(1 for msg in self._by_session.get(session_id, []) if msg.role == "human")

    async def delete_by_session(self, session_id: str) -> int:
        removed = self._by_session.pop(session_id, [])
        return len(removed)


class SqliteMessageStore:
    """基于 SQLite lucid_messages 表的全量对话持久化仓储（seq_no 自增保证严格顺序）。"""

    def __init__(self, db: SQLiteDatabaseManager) -> None:
        self._db = db

    async def append_many(
        self,
        session_id: str,
        messages: list[ChatMessageDTO],
        *,
        run_id: Optional[str] = None,
    ) -> int:
        if not messages:
            return 0
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        async with self._db.transaction() as conn:
            for msg in messages:
                await conn.execute(
                    """
                    INSERT INTO lucid_messages (
                        message_id, session_id, run_id, role, content, name, tool_calls, artifact_id, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"msg_{uuid4().hex[:14]}",
                        session_id,
                        msg.run_id or run_id,
                        msg.role,
                        msg.content,
                        msg.name,
                        json_dumps(msg.tool_calls or []),
                        msg.artifact_id,
                        now_iso,
                    ),
                )
        return len(messages)

    async def list_by_session(self, session_id: str, *, limit: int = 500) -> list[ChatMessageDTO]:
        capped = max(1, min(limit, 2000))
        rows = await self._db.fetch_all(
            """
            SELECT role, content, name, tool_calls, run_id, artifact_id
            FROM lucid_messages
            WHERE session_id = ?
            ORDER BY seq_no ASC
            LIMIT ?
            """,
            (session_id, capped),
        )
        return [
            ChatMessageDTO(
                role=row["role"],
                content=row["content"] or "",
                name=row["name"],
                tool_calls=list(json_loads(row["tool_calls"], []) or []),
                run_id=row["run_id"],
                artifact_id=row["artifact_id"],
            )
            for row in rows
        ]

    async def count_human_turns(self, session_id: str) -> int:
        row = await self._db.fetch_one(
            "SELECT COUNT(*) AS cnt FROM lucid_messages WHERE session_id = ? AND role = 'human'",
            (session_id,),
        )
        return int(row["cnt"]) if row else 0

    async def delete_by_session(self, session_id: str) -> int:
        return await self._db.execute_write(
            "DELETE FROM lucid_messages WHERE session_id = ?", (session_id,)
        )
