"""Phase 3 PostgreSQL 16 真实数据库集成测试（验证建表、pg_trgm、pgvector、单活唯一约束与全量消息持久化）。"""

from pathlib import Path
from uuid import uuid4

import psycopg
import pytest

from lucid.config import AppSettings, DatabaseManager, WorkspacePaths
from lucid.memory import (
    PostgresArtifactStore,
    PostgresMemoryStore,
    PostgresMessageStore,
)
from lucid.schemas import (
    ChatMessageDTO,
    ConflictAction,
    EpisodeSourceType,
    FactCardinality,
    FactCategory,
    FactSource,
    FactStatus,
)


def _postgres_is_reachable(dsn: str) -> bool:
    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
    except Exception:
        return False


@pytest.mark.asyncio
async def test_postgres_phase3_schema_constraints_and_hybrid_search(tmp_path: Path) -> None:
    """直连本地 PostgreSQL 16，端到端验证 Phase 3 全部 5 张表、扩展、冲突裁决与向量混合检索，测试后自动清理。"""
    settings = AppSettings()
    if not _postgres_is_reachable(settings.database_url):
        pytest.skip("本地 PostgreSQL 服务不可达，跳过真实数据库集成测试")

    db = DatabaseManager(settings)
    await db.startup()
    assert db.pool is not None

    test_scope = f"itest_{uuid4().hex[:10]}"
    test_session = f"sess_itest_{uuid4().hex[:10]}"
    paths = WorkspacePaths(root=tmp_path / "pg_ws")
    paths.ensure_dirs()

    mem_store = PostgresMemoryStore(
        db.pool,
        pg_trgm_enabled=db.pg_trgm_enabled,
        pgvector_enabled=db.pgvector_enabled,
    )
    msg_store = PostgresMessageStore(db.pool)
    art_store = PostgresArtifactStore(db.pool, paths)

    try:
        # 1. 验证精确事实创建、防覆写挂起、事务性 supersede 与多值共存
        r1 = await mem_store.upsert_fact(
            scope=test_scope,
            category=FactCategory.CONTACT,
            entity="测试老王",
            key="email",
            value="old@pgtest.local",
            source=FactSource.USER_MANUAL,
        )
        assert r1.action == "created"
        assert r1.fact.locked is True

        # 后台提炼撞锁 → 挂起 pending_review
        r_conf = await mem_store.upsert_fact(
            scope=test_scope,
            category=FactCategory.CONTACT,
            entity="测试老王",
            key="email",
            value="new@pgtest.local",
            source=FactSource.AUTO_EXTRACTED,
        )
        assert r_conf.action == "conflict_pending"

        # 验证数据库部分唯一约束 uq_lucid_facts_active_single：强插同键 active 单值必须报错
        with pytest.raises(psycopg.errors.UniqueViolation):
            async with db.pool.connection() as conn:
                await conn.execute(
                    """
                    INSERT INTO lucid_facts (
                        fact_id, scope, category, entity, key, value, cardinality, status, source
                    )
                    VALUES (%s, %s, 'contact', '测试老王', 'email', 'dup@pgtest.local', 'single', 'active', 'user_manual')
                    """,
                    (f"fact_dup_{uuid4().hex[:8]}", test_scope),
                )

        # 裁决采纳新值（事务原子 supersede 旧值）
        accepted = await mem_store.resolve_conflict(r_conf.fact.fact_id, action=ConflictAction.ACCEPT_NEW)
        assert accepted is not None
        assert accepted.status == FactStatus.ACTIVE
        assert accepted.value == "new@pgtest.local"
        assert accepted.version == 2

        old_row = await mem_store.get_fact(r1.fact.fact_id)
        assert old_row is not None
        assert old_row.status == FactStatus.SUPERSEDED

        # 2. 验证情景记忆写入与混合检索（含 pgvector 向量写入）
        vec_codex = [0.95, 0.05, 0.05, 0.05] if db.pgvector_enabled else None
        vec_mail = [0.05, 0.95, 0.05, 0.05] if db.pgvector_enabled else None

        ep1 = await mem_store.create_episode(
            scope=test_scope,
            title="Codex 审查订单并发锁",
            summary="下午 3 点定时审查发现扣款方法缺少行锁保护，已记录高危缺陷。",
            entities=["订单服务"],
            tags=["codex", "review"],
            importance=5,
            source_type=EpisodeSourceType.SCHEDULED_TASK,
            embedding=vec_codex,
        )
        ep2 = await mem_store.create_episode(
            scope=test_scope,
            title="生日祝福邮件模板整理",
            summary="整理了给老王发 5 月 12 日生日祝福的轻松语气草稿模板。",
            entities=["测试老王"],
            tags=["email", "birthday"],
            importance=3,
            source_type=EpisodeSourceType.CHAT,
            embedding=vec_mail,
        )
        if db.pgvector_enabled:
            assert ep1.has_embedding is True
            assert ep2.has_embedding is True

        hits = await mem_store.search_episodes(
            query="代码审查发现什么并发问题",
            scope=test_scope,
            query_embedding=vec_codex,
            limit=5,
        )
        assert hits
        assert hits[0].episode.episode_id == ep1.episode_id
        if db.pgvector_enabled:
            assert hits[0].vector_score > 0.9

        # 3. 验证全量消息表追加与按序回放
        await msg_store.append_many(
            test_session,
            [
                ChatMessageDTO(role="human", content="第一句问题"),
                ChatMessageDTO(role="ai", content="第一句回答"),
                ChatMessageDTO(role="human", content="第二句问题"),
            ],
            run_id="run_itest_1",
        )
        listed_msgs = await msg_store.list_by_session(test_session)
        assert [m.content for m in listed_msgs] == ["第一句问题", "第一句回答", "第二句问题"]
        assert await msg_store.count_human_turns(test_session) == 2

        # 4. 验证 Artifact 元数据入 PG + 原文落盘 + 按行检索
        art = await art_store.save_text(
            session_id=test_session,
            content="\n".join(f"line {i}: hello lucid" for i in range(1, 51)),
            source_tool="codex_review_git_diff",
        )
        read_res = await art_store.read_lines(art.artifact_id, start_line=10, end_line=12)
        assert read_res is not None
        assert "line 10" in read_res.content
    finally:
        # 彻底清理集成测试产生的临时数据，不污染开发库
        async with db.pool.connection() as conn:
            await conn.execute("DELETE FROM lucid_memory_revisions WHERE memory_id IN (SELECT fact_id FROM lucid_facts WHERE scope = %s)", (test_scope,))
            await conn.execute("DELETE FROM lucid_memory_revisions WHERE memory_id IN (SELECT episode_id FROM lucid_episodes WHERE scope = %s)", (test_scope,))
            await conn.execute("DELETE FROM lucid_facts WHERE scope = %s", (test_scope,))
            await conn.execute("DELETE FROM lucid_episodes WHERE scope = %s", (test_scope,))
        await msg_store.delete_by_session(test_session)
        await art_store.delete_by_session(test_session)
        await db.shutdown()
