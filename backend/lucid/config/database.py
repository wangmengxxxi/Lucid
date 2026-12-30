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
    CREATE INDEX IF NOT EXISTS idx_lucid_audit_events_parent_run
        ON lucid_audit_events (parent_run_id, created_at ASC)
        WHERE parent_run_id IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_audit_events_type
        ON lucid_audit_events (event_type)
    """,
    # Phase 3: 独立全量消息表（解耦前端历史回放与工作记忆窗口裁剪）
    """
    CREATE TABLE IF NOT EXISTS lucid_messages (
        message_id TEXT PRIMARY KEY,
        seq_no BIGSERIAL NOT NULL,
        session_id TEXT NOT NULL,
        run_id TEXT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL DEFAULT '',
        name TEXT NULL,
        tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
        artifact_id TEXT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_messages_session_seq
        ON lucid_messages (session_id, seq_no ASC)
    """,
    # Phase 3: L3 结构化精确事实表（支持单值唯一约束、权威分级、双时间轴与冲突挂起）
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
        locked BOOLEAN NOT NULL DEFAULT FALSE,
        pinned BOOLEAN NOT NULL DEFAULT FALSE,
        confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
        version INTEGER NOT NULL DEFAULT 1,
        superseded_by TEXT NULL,
        conflict_with TEXT NULL,
        valid_from TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        valid_to TIMESTAMPTZ NULL,
        source_session_id TEXT NULL,
        source_run_id TEXT NULL,
        note TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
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
    # Phase 3: L4 情景历史记忆表（支持事件时间、过时演进链、词法 2-gram / pg_trgm 与可选 pgvector）
    """
    CREATE TABLE IF NOT EXISTS lucid_episodes (
        episode_id TEXT PRIMARY KEY,
        scope TEXT NOT NULL DEFAULT 'global',
        title TEXT NOT NULL,
        summary TEXT NOT NULL,
        entities TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
        tags TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
        importance INTEGER NOT NULL DEFAULT 3,
        status TEXT NOT NULL DEFAULT 'active',
        source_type TEXT NOT NULL DEFAULT 'chat',
        source_session_id TEXT NULL,
        source_run_id TEXT NULL,
        supersedes_id TEXT NULL,
        event_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        search_tokens TEXT NOT NULL DEFAULT '',
        access_count INTEGER NOT NULL DEFAULT 0,
        last_accessed_at TIMESTAMPTZ NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_episodes_status_time
        ON lucid_episodes (status, event_time DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_episodes_entities
        ON lucid_episodes USING GIN (entities)
    """,
    # Phase 3: 记忆变更修订与审计回滚表
    """
    CREATE TABLE IF NOT EXISTS lucid_memory_revisions (
        revision_id TEXT PRIMARY KEY,
        memory_type TEXT NOT NULL,
        memory_id TEXT NOT NULL,
        action TEXT NOT NULL,
        before_snapshot JSONB NULL,
        after_snapshot JSONB NULL,
        actor TEXT NOT NULL DEFAULT 'system',
        reason TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_memory_revisions_target
        ON lucid_memory_revisions (memory_type, memory_id, created_at DESC)
    """,
    # Phase 3: 大信息引用（Artifact）元数据表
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
        pinned BOOLEAN NOT NULL DEFAULT FALSE,
        expires_at TIMESTAMPTZ NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_artifacts_session
        ON lucid_artifacts (session_id, created_at DESC)
    """,
    # Phase 4A: 动态 DAG 多 Agent 执行轨迹与黑板持久化表
    """
    CREATE TABLE IF NOT EXISTS lucid_dag_runs (
        dag_run_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        goal TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'running',
        plan_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        nodes_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        blackboard_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        final_summary TEXT NOT NULL DEFAULT '',
        replan_count INTEGER NOT NULL DEFAULT 0,
        duration_ms INTEGER NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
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
    # Phase 4B: 扩展会话表支持普通聊天与定时任务专属会话分区
    """
    ALTER TABLE lucid_sessions
        ADD COLUMN IF NOT EXISTS session_type TEXT NOT NULL DEFAULT 'chat'
    """,
    """
    ALTER TABLE lucid_sessions
        ADD COLUMN IF NOT EXISTS task_id TEXT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_sessions_type_updated
        ON lucid_sessions (session_type, updated_at DESC)
    """,
    # Phase 4B: HITL 风险分级审批显式状态机表（支持 approve / edit_and_approve / reject 与重启恢复）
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
        original_args JSONB NOT NULL DEFAULT '{}'::jsonb,
        edited_args JSONB NULL,
        conflict_warnings JSONB NOT NULL DEFAULT '[]'::jsonb,
        status TEXT NOT NULL DEFAULT 'pending',
        decision_note TEXT NOT NULL DEFAULT '',
        execution_status TEXT NULL,
        execution_result TEXT NOT NULL DEFAULT '',
        expires_at TIMESTAMPTZ NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        resolved_at TIMESTAMPTZ NULL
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
    # Phase 4B: 主动心跳与定时任务持久化表（支持 once / interval / cron 与 misfire_policy）
    """
    CREATE TABLE IF NOT EXISTS lucid_scheduled_tasks (
        task_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        prompt TEXT NOT NULL,
        trigger_type TEXT NOT NULL,
        cron_expr TEXT NULL,
        interval_seconds INTEGER NULL,
        run_at TIMESTAMPTZ NULL,
        execution_mode TEXT NOT NULL DEFAULT 'auto',
        memory_scope TEXT NOT NULL DEFAULT 'global',
        session_id TEXT NOT NULL,
        persona TEXT NOT NULL DEFAULT 'default',
        misfire_policy TEXT NOT NULL DEFAULT 'skip',
        misfire_grace_seconds INTEGER NOT NULL DEFAULT 300,
        enabled BOOLEAN NOT NULL DEFAULT TRUE,
        next_run_at TIMESTAMPTZ NULL,
        last_run_at TIMESTAMPTZ NULL,
        last_status TEXT NULL,
        last_summary TEXT NOT NULL DEFAULT '',
        last_run_id TEXT NULL,
        run_count INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_lucid_tasks_due
        ON lucid_scheduled_tasks (enabled, next_run_at ASC)
    """,
    # Phase 5B: 后台长任务运行态持久化表（解耦 WebSocket、支持断线重连、运行中插话纠偏与重启断点续跑）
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
        steer_notes_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        pending_approvals_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        duration_ms INTEGER NULL,
        heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        started_at TIMESTAMPTZ NULL,
        completed_at TIMESTAMPTZ NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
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
    # Phase 6: 扩展会话表支持绑定本地工作区目录（类 Codex / Antigravity 项目级对话）
    """
    ALTER TABLE lucid_sessions
        ADD COLUMN IF NOT EXISTS workspace_path TEXT NULL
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
        self.pg_trgm_enabled: bool = False
        self.pgvector_enabled: bool = False

    async def startup(self) -> None:
        """应用启动时调用：自动建库 → 打开连接池 → 探活扩展 → 幂等建表 → 初始化 LangGraph Checkpointer。"""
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
            self.pg_trgm_enabled = await self._try_enable_extension(conn, "pg_trgm")
            self.pgvector_enabled = await self._try_enable_extension(conn, "vector")

            for stmt in _SCHEMA_STATEMENTS:
                await conn.execute(stmt)

            if self.pg_trgm_enabled:
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_lucid_episodes_search_trgm
                        ON lucid_episodes USING GIN (search_tokens gin_trgm_ops)
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_lucid_facts_entity_trgm
                        ON lucid_facts USING GIN (entity gin_trgm_ops)
                    """
                )
            if self.pgvector_enabled:
                await conn.execute(
                    """
                    ALTER TABLE lucid_episodes
                        ADD COLUMN IF NOT EXISTS embedding vector NULL
                    """
                )

        self.checkpointer = AsyncPostgresSaver(self.pool)
        await self.checkpointer.setup()
        logger.info(
            "PostgreSQL pool and schema ready: %s | pg_trgm=%s | pgvector=%s",
            self._settings.masked_database_url(),
            self.pg_trgm_enabled,
            self.pgvector_enabled,
        )

    @staticmethod
    async def _try_enable_extension(conn: psycopg.AsyncConnection, ext_name: str) -> bool:
        try:
            await conn.execute(sql.SQL("CREATE EXTENSION IF NOT EXISTS {}").format(sql.Identifier(ext_name)))
            return True
        except Exception as exc:
            logger.warning("PostgreSQL extension '%s' unavailable, degrading gracefully: %s", ext_name, exc)
            return False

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
