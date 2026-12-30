"""PostgreSQL 16 异步连接池、自动建库与幂等建表管理（类比 Spring DataSource + Flyway 初始化）。"""

import asyncio
import logging
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from .settings import AppSettings

logger = logging.getLogger("lucid.database")

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS lucid_sessions (
        session_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        persona TEXT NOT NULL DEFAULT 'default',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_sessions_updated_at
        ON lucid_sessions (updated_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_audit_events (
        event_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        parent_run_id TEXT NULL,
        node_id TEXT NULL,
        step_index INTEGER NOT NULL DEFAULT 0,
        event_type TEXT NOT NULL,
        duration_ms INTEGER NULL,
        summary TEXT NOT NULL,
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_audit_events_session_created
        ON lucid_audit_events (session_id, created_at ASC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_audit_events_run_step
        ON lucid_audit_events (run_id, step_index ASC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_audit_events_type
        ON lucid_audit_events (event_type)
    """,
)


def _replace_db_name(database_url: str, new_db_name: str) -> tuple[str, str]:
    """解析目标库名并返回连接到维护库（如 postgres）的 DSN。"""
    parts = urlsplit(database_url)
    target_db = parts.path.lstrip("/")
    if not target_db:
        raise ValueError("database_url 必须包含目标数据库名（例如 .../lucid）")
    admin_url = urlunsplit((parts.scheme, parts.netloc, f"/{new_db_name}", parts.query, parts.fragment))
    return target_db, admin_url


def ensure_database_exists(database_url: str) -> bool:
    """检查目标数据库是否存在；若不存在则自动连接维护库 postgres 创建。

    返回 True 表示本次新建了数据库，False 表示数据库原本已存在。
    """
    target_db, admin_url = _replace_db_name(database_url, "postgres")
    with psycopg.connect(admin_url, autocommit=True, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,))
            exists = cur.fetchone() is not None
            if exists:
                return False
            cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db)))
            logger.info("Created PostgreSQL database '%s' automatically.", target_db)
            return True


class DatabaseManager:
    """统一管理 PostgreSQL 异步连接池、业务表 DDL 与 LangGraph Checkpointer。"""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self.pool: Optional[AsyncConnectionPool] = None
        self.checkpointer: Optional[AsyncPostgresSaver] = None

    async def startup(self) -> None:
        """应用启动时调用：自动建库 → 打开连接池 → 幂等建表 → 初始化 LangGraph Checkpointer。"""
        await asyncio.to_thread(ensure_database_exists, self._settings.database_url)

        self.pool = AsyncConnectionPool(
            conninfo=self._settings.database_url,
            min_size=self._settings.db_pool_min_size,
            max_size=self._settings.db_pool_max_size,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
            },
            open=False,
        )
        await self.pool.open(wait=True)

        async with self.pool.connection() as conn:
            for stmt in _SCHEMA_STATEMENTS:
                await conn.execute(stmt)

        self.checkpointer = AsyncPostgresSaver(self.pool)
        await self.checkpointer.setup()
        logger.info("PostgreSQL pool and schema ready: %s", self._settings.masked_database_url())

    async def ping(self) -> bool:
        """健康检查探针：返回数据库是否实时可用。"""
        if self.pool is None:
            return False
        try:
            async with self.pool.connection(timeout=3.0) as conn:
                cur = await conn.execute("SELECT 1 AS ok")
                row = await cur.fetchone()
                return bool(row and row.get("ok") == 1)
        except Exception:
            return False

    async def shutdown(self) -> None:
        """应用停机时优雅关闭连接池。"""
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
            self.checkpointer = None
            logger.info("PostgreSQL connection pool closed.")
