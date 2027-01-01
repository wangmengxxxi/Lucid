"""SQLite 嵌入式持久化管理（WAL + FTS5 + sqlite-vec + AsyncSqliteSaver）。

设计要点：
- 单机客户端零外部依赖开箱即用，默认落在 <workspace_dir>/lucid.db；
- 开启 WAL 日志模式 + busy_timeout=10000 + foreign_keys=ON，并配合 asyncio.Lock 序列化写事务，避免 database is locked；
- Checkpointer 使用独立连接指向同一 WAL 数据库文件（内存模式除外），彻底规避事务嵌套冲突；
- 原生支持 FTS5 全文检索（配合 2-gram 词串实现中英文 BM25）与 sqlite-vec vec0 近邻向量索引（缺失或维度变化时自动优雅降级）。
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import struct
from typing import Any, AsyncIterator, Optional, Sequence

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .settings import AppSettings

logger = logging.getLogger("lucid.sqlite")

try:
    import sqlite_vec  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - 可选扩展缺失时降级
    sqlite_vec = None


_SQLITE_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS lucid_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_sessions (
        session_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        persona TEXT NOT NULL DEFAULT 'default',
        session_type TEXT NOT NULL DEFAULT 'chat',
        task_id TEXT NULL,
        workspace_path TEXT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_sessions_updated_at
        ON lucid_sessions (updated_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_sessions_type_updated
        ON lucid_sessions (session_type, updated_at DESC)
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
        payload TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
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
    CREATE INDEX IF NOT EXISTS idx_lucid_audit_events_parent_run
        ON lucid_audit_events (parent_run_id, created_at ASC)
        WHERE parent_run_id IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_audit_events_type
        ON lucid_audit_events (event_type)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_messages (
        seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
        message_id TEXT NOT NULL UNIQUE,
        session_id TEXT NOT NULL,
        run_id TEXT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL DEFAULT '',
        name TEXT NULL,
        tool_calls TEXT NOT NULL DEFAULT '[]',
        artifact_id TEXT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_messages_session_seq
        ON lucid_messages (session_id, seq_no ASC)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_facts (
        fact_id TEXT PRIMARY KEY,
        scope TEXT NOT NULL DEFAULT 'global',
        category TEXT NOT NULL,
        entity TEXT NOT NULL,
        key TEXT NOT NULL,
        value TEXT NOT NULL,
        cardinality TEXT NOT NULL DEFAULT 'single',
        status TEXT NOT NULL DEFAULT 'active',
        source TEXT NOT NULL DEFAULT 'user_explicit',
        locked INTEGER NOT NULL DEFAULT 0,
        pinned INTEGER NOT NULL DEFAULT 0,
        confidence REAL NOT NULL DEFAULT 1.0,
        version INTEGER NOT NULL DEFAULT 1,
        superseded_by TEXT NULL,
        conflict_with TEXT NULL,
        valid_from TEXT NOT NULL,
        valid_to TEXT NULL,
        source_session_id TEXT NULL,
        source_run_id TEXT NULL,
        note TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_lucid_facts_active_single
        ON lucid_facts (scope, category, entity, key)
        WHERE status = 'active' AND cardinality = 'single'
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_facts_lookup
        ON lucid_facts (status, scope, category, entity)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_facts_conflict
        ON lucid_facts (status, conflict_with)
        WHERE status = 'pending_review'
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_episodes (
        episode_id TEXT PRIMARY KEY,
        scope TEXT NOT NULL DEFAULT 'global',
        title TEXT NOT NULL,
        summary TEXT NOT NULL,
        entities TEXT NOT NULL DEFAULT '[]',
        tags TEXT NOT NULL DEFAULT '[]',
        importance INTEGER NOT NULL DEFAULT 3,
        status TEXT NOT NULL DEFAULT 'active',
        source_type TEXT NOT NULL DEFAULT 'chat',
        source_session_id TEXT NULL,
        source_run_id TEXT NULL,
        supersedes_id TEXT NULL,
        event_time TEXT NOT NULL,
        search_tokens TEXT NOT NULL DEFAULT '',
        embedding_blob BLOB NULL,
        embedding_dim INTEGER NULL,
        access_count INTEGER NOT NULL DEFAULT 0,
        last_accessed_at TEXT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_episodes_status_time
        ON lucid_episodes (status, event_time DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_memory_revisions (
        revision_id TEXT PRIMARY KEY,
        memory_type TEXT NOT NULL,
        memory_id TEXT NOT NULL,
        action TEXT NOT NULL,
        before_snapshot TEXT NULL,
        after_snapshot TEXT NULL,
        actor TEXT NOT NULL DEFAULT 'system',
        reason TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_memory_revisions_target
        ON lucid_memory_revisions (memory_type, memory_id, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_artifacts (
        artifact_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        run_id TEXT NULL,
        source_tool TEXT NOT NULL DEFAULT 'unknown',
        title TEXT NOT NULL DEFAULT '',
        content_type TEXT NOT NULL DEFAULT 'text/plain',
        char_count INTEGER NOT NULL DEFAULT 0,
        line_count INTEGER NOT NULL DEFAULT 0,
        preview TEXT NOT NULL DEFAULT '',
        file_path TEXT NOT NULL,
        sha256 TEXT NOT NULL DEFAULT '',
        pinned INTEGER NOT NULL DEFAULT 0,
        expires_at TEXT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_artifacts_session
        ON lucid_artifacts (session_id, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_dag_runs (
        dag_run_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        goal TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'running',
        plan_json TEXT NOT NULL DEFAULT '{}',
        nodes_json TEXT NOT NULL DEFAULT '{}',
        blackboard_json TEXT NOT NULL DEFAULT '{}',
        final_summary TEXT NOT NULL DEFAULT '',
        replan_count INTEGER NOT NULL DEFAULT 0,
        duration_ms INTEGER NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_dag_runs_session_created
        ON lucid_dag_runs (session_id, created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_dag_runs_run_id
        ON lucid_dag_runs (run_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_approvals (
        approval_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        parent_run_id TEXT NULL,
        dag_run_id TEXT NULL,
        node_id TEXT NULL,
        tool_call_id TEXT NOT NULL DEFAULT '',
        tool_name TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'mcp',
        server_name TEXT NULL,
        risk_level TEXT NOT NULL DEFAULT 'external_side_effect',
        risk_reason TEXT NOT NULL DEFAULT '',
        original_args TEXT NOT NULL DEFAULT '{}',
        edited_args TEXT NULL,
        conflict_warnings TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL DEFAULT 'pending',
        decision_note TEXT NOT NULL DEFAULT '',
        execution_status TEXT NULL,
        execution_result TEXT NOT NULL DEFAULT '',
        expires_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        resolved_at TEXT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_approvals_status_created
        ON lucid_approvals (status, created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_approvals_session
        ON lucid_approvals (session_id, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_scheduled_tasks (
        task_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        prompt TEXT NOT NULL,
        trigger_type TEXT NOT NULL,
        cron_expr TEXT NULL,
        interval_seconds INTEGER NULL,
        run_at TEXT NULL,
        execution_mode TEXT NOT NULL DEFAULT 'auto',
        memory_scope TEXT NOT NULL DEFAULT 'global',
        session_id TEXT NOT NULL,
        persona TEXT NOT NULL DEFAULT 'default',
        misfire_policy TEXT NOT NULL DEFAULT 'skip',
        misfire_grace_seconds INTEGER NOT NULL DEFAULT 300,
        enabled INTEGER NOT NULL DEFAULT 1,
        next_run_at TEXT NULL,
        last_run_at TEXT NULL,
        last_status TEXT NULL,
        last_summary TEXT NOT NULL DEFAULT '',
        last_run_id TEXT NULL,
        run_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_tasks_due
        ON lucid_scheduled_tasks (enabled, next_run_at ASC)
    """,
    """
    CREATE TABLE IF NOT EXISTS lucid_runs (
        run_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        prompt TEXT NOT NULL,
        execution_mode TEXT NOT NULL DEFAULT 'auto',
        dag_run_id TEXT NULL,
        progress_summary TEXT NOT NULL DEFAULT '',
        partial_reply TEXT NOT NULL DEFAULT '',
        final_reply TEXT NOT NULL DEFAULT '',
        error_message TEXT NULL,
        steer_notes_json TEXT NOT NULL DEFAULT '[]',
        pending_approvals_json TEXT NOT NULL DEFAULT '[]',
        duration_ms INTEGER NULL,
        heartbeat_at TEXT NOT NULL,
        started_at TEXT NULL,
        completed_at TEXT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_runs_session_created
        ON lucid_runs (session_id, created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_runs_status_updated
        ON lucid_runs (status, updated_at DESC)
    """,
)


def dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    """将 datetime 统一序列化为固定宽度的 UTC ISO-8601 字符串，保证字典序比较精确一致。"""
    if dt is None:
        return None
    if dt.tzinfo is None:
        utc_dt = dt.replace(tzinfo=timezone.utc)
    else:
        utc_dt = dt.astimezone(timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def iso_to_dt(raw: Any) -> Optional[datetime]:
    """将 SQLite 中存储的 UTC ISO 字符串解析回 timezone-aware datetime。"""
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    text = str(raw).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def json_loads(raw: Any, default: Any = None) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    text = str(raw).strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def pack_embedding(embedding: Sequence[float]) -> bytes:
    """将浮点向量编码为紧凑的 IEEE-754 float32 小端字节串（sqlite-vec 原生格式）。"""
    return struct.pack(f"<{len(embedding)}f", *(float(x) for x in embedding))


def unpack_embedding(blob: Any) -> Optional[list[float]]:
    if not blob:
        return None
    raw = bytes(blob)
    if len(raw) % 4 != 0:
        return None
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


class SQLiteDatabaseManager:
    """统一管理 SQLite 连接、WAL 并发参数、FTS5/sqlite-vec 扩展、幂等建表与 LangGraph Checkpointer。"""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self.db_path: str = settings.resolved_sqlite_path()
        self.conn: Optional[aiosqlite.Connection] = None
        self._ckpt_conn: Optional[aiosqlite.Connection] = None
        self.checkpointer: Optional[AsyncSqliteSaver] = None
        self.write_lock: asyncio.Lock = asyncio.Lock()
        self.fts5_enabled: bool = False
        self.sqlite_vec_enabled: bool = False
        self.vec_dimension: Optional[int] = None
        # 兼容前端与上层既有字段命名
        self.pg_trgm_enabled: bool = False
        self.pgvector_enabled: bool = False

    async def startup(self) -> None:
        """应用启动时打开 SQLite 文件、配置 WAL、探测 FTS5/sqlite-vec、幂等建表并初始化 Checkpointer。"""
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self.conn = await aiosqlite.connect(self.db_path, isolation_level=None)
        self.conn.row_factory = aiosqlite.Row
        await self._configure_connection(self.conn)

        self.sqlite_vec_enabled = await self._try_load_sqlite_vec(self.conn)

        async with self.write_lock:
            for stmt in _SQLITE_SCHEMA_STATEMENTS:
                await self.conn.execute(stmt)
            self.fts5_enabled = await self._try_init_fts5(self.conn)
            self.vec_dimension = await self._load_vec_dimension(self.conn)
            if self.sqlite_vec_enabled and self.vec_dimension is not None:
                await self._ensure_vec_table_unlocked(self.conn, self.vec_dimension)

        if self.db_path == ":memory:":
            self.checkpointer = AsyncSqliteSaver(self.conn)
            self._ckpt_conn = None
        else:
            self._ckpt_conn = await aiosqlite.connect(self.db_path)
            await self._configure_connection(self._ckpt_conn)
            self.checkpointer = AsyncSqliteSaver(self._ckpt_conn)

        await self.checkpointer.setup()
        logger.info(
            "SQLite database ready: %s | fts5=%s | sqlite_vec=%s | vec_dim=%s",
            self._settings.masked_database_url(),
            self.fts5_enabled,
            self.sqlite_vec_enabled,
            self.vec_dimension,
        )

    @staticmethod
    async def _configure_connection(conn: aiosqlite.Connection) -> None:
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute("PRAGMA synchronous=NORMAL")
        await conn.execute("PRAGMA busy_timeout=10000")
        await conn.execute("PRAGMA foreign_keys=ON")

    @staticmethod
    async def _try_load_sqlite_vec(conn: aiosqlite.Connection) -> bool:
        if sqlite_vec is None:
            logger.warning("sqlite-vec package unavailable, degrading to BLOB cosine / lexical retrieval.")
            return False
        try:
            await conn.enable_load_extension(True)
            await conn._execute(sqlite_vec.load, conn._conn)
            await conn.enable_load_extension(False)
            cur = await conn.execute("SELECT vec_version()")
            row = await cur.fetchone()
            return bool(row and row[0])
        except Exception as exc:
            logger.warning("sqlite-vec extension failed to load, degrading gracefully: %s", exc)
            try:
                await conn.enable_load_extension(False)
            except Exception:
                pass
            return False

    @staticmethod
    async def _try_init_fts5(conn: aiosqlite.Connection) -> bool:
        try:
            await conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS lucid_episodes_fts
                USING fts5(episode_id UNINDEXED, search_text, tokenize='unicode61')
                """
            )
            return True
        except Exception as exc:
            logger.warning("SQLite FTS5 unavailable, degrading to 2-gram lexical scan: %s", exc)
            return False

    @staticmethod
    async def _load_vec_dimension(conn: aiosqlite.Connection) -> Optional[int]:
        cur = await conn.execute("SELECT value FROM lucid_meta WHERE key = 'vec_dim'")
        row = await cur.fetchone()
        if not row:
            return None
        try:
            dim = int(row[0])
            return dim if dim > 0 else None
        except (TypeError, ValueError):
            return None

    async def _ensure_vec_table_unlocked(self, conn: aiosqlite.Connection, dim: int) -> bool:
        """在已持有 write_lock 的前提下确保 vec0 虚表按首个写入维度创建；维度变化时不强删旧表。"""
        if not self.sqlite_vec_enabled or dim <= 0:
            return False
        if self.vec_dimension is not None and self.vec_dimension != dim:
            logger.warning(
                "sqlite-vec dimension mismatch (table=%d, incoming=%d); storing BLOB and using fallback cosine.",
                self.vec_dimension,
                dim,
            )
            return False
        await conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS lucid_episodes_vec
            USING vec0(
                episode_id TEXT PRIMARY KEY,
                embedding float[{int(dim)}] distance_metric=cosine
            )
            """
        )
        if self.vec_dimension is None:
            await conn.execute(
                "INSERT OR REPLACE INTO lucid_meta (key, value) VALUES ('vec_dim', ?)",
                (str(int(dim)),),
            )
            await conn.execute(
                "INSERT OR REPLACE INTO lucid_meta (key, value) VALUES ('vec_metric', 'cosine')",
            )
            self.vec_dimension = int(dim)
        return True

    async def ensure_vec_table(self, dim: int) -> bool:
        """供仓储在写入向量前确保 vec0 虚表就绪。"""
        if self.conn is None or not self.sqlite_vec_enabled or dim <= 0:
            return False
        if self.vec_dimension == dim:
            return True
        async with self.write_lock:
            return await self._ensure_vec_table_unlocked(self.conn, dim)

    async def fetch_one(self, sql: str, params: Sequence[Any] = ()) -> Optional[dict[str, Any]]:
        assert self.conn is not None, "SQLiteDatabaseManager 尚未初始化"
        async with self.write_lock:
            cur = await self.conn.execute(sql, tuple(params))
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    async def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        assert self.conn is not None, "SQLiteDatabaseManager 尚未初始化"
        async with self.write_lock:
            cur = await self.conn.execute(sql, tuple(params))
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def execute_write(self, sql: str, params: Sequence[Any] = ()) -> int:
        assert self.conn is not None, "SQLiteDatabaseManager 尚未初始化"
        async with self.write_lock:
            cur = await self.conn.execute(sql, tuple(params))
            return cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else 0

    async def execute_write_returning_one(self, sql: str, params: Sequence[Any] = ()) -> Optional[dict[str, Any]]:
        assert self.conn is not None, "SQLiteDatabaseManager 尚未初始化"
        async with self.write_lock:
            cur = await self.conn.execute(sql, tuple(params))
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """串行化显式写事务（isolation_level=None 下使用 BEGIN IMMEDIATE 防止读写升级死锁）。"""
        assert self.conn is not None, "SQLiteDatabaseManager 尚未初始化"
        async with self.write_lock:
            await self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                await self.conn.execute("COMMIT")
            except Exception:
                await self.conn.execute("ROLLBACK")
                raise

    async def ping(self) -> bool:
        """健康检查探针：返回 SQLite 连接是否实时可用。"""
        if self.conn is None:
            return False
        try:
            row = await self.fetch_one("SELECT 1 AS ok")
            return bool(row and row.get("ok") == 1)
        except Exception:
            return False

    async def shutdown(self) -> None:
        """优雅关闭 Checkpointer 与业务 SQLite 连接，确保测试临时目录与 Windows 文件句柄及时释放。"""
        if self._ckpt_conn is not None:
            await self._ckpt_conn.close()
            self._ckpt_conn = None
        if self.conn is not None:
            await self.conn.close()
            self.conn = None
        self.checkpointer = None
        logger.info("SQLite database connections closed.")
