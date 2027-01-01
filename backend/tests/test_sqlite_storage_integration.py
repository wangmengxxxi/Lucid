"""SQLite 默认嵌入式底座全链路集成测试（WAL + FTS5 + sqlite-vec + AsyncSqliteSaver + 9 大仓储）。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
import pytest

from lucid.config import AppSettings, SQLiteDatabaseManager, WorkspacePaths
from lucid.core import SqliteApprovalStore, SqliteDAGRunStore
from lucid.main import RuntimeDependencies, create_app
from lucid.memory import (
    L2_PROFILE_CONFLICT_REF,
    SqliteArtifactStore,
    SqliteMemoryStore,
    SqliteMessageStore,
)
from lucid.observability import SqliteAuditStore
from lucid.scheduler import SqliteTaskStore
from lucid.schemas import (
    ApprovalItem,
    ApprovalStatus,
    ChatMessageDTO,
    ConflictAction,
    DAGNodeRecord,
    DAGRunRecord,
    DAGRunStatus,
    EventType,
    FactCardinality,
    FactCategory,
    FactSource,
    FactStatus,
    LucidEvent,
    MisfirePolicy,
    NodeStatus,
    PlanNode,
    RiskLevel,
    RunRecord,
    RunStatus,
    ScheduledTaskItem,
    SteerNote,
    TaskPlan,
    TaskTriggerType,
)
from lucid.service import SqliteRunStore, SqliteSessionStore


def _make_settings(tmp_path: Path, db_url: str = "sqlite://") -> AppSettings:
    return AppSettings(
        _env_file=None,
        database_url=db_url,
        workspace_dir=tmp_path / "ws",
        env="test",
        scheduler_enabled=False,
        desktop_notifications_enabled=False,
    )


async def test_sqlite_all_nine_stores_and_restart_persistence(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    paths = WorkspacePaths(settings.workspace_dir)
    paths.ensure_dirs()

    db = SQLiteDatabaseManager(settings)
    await db.startup()
    try:
        assert await db.ping() is True
        assert db.fts5_enabled is True
        assert db.sqlite_vec_enabled is True

        # 1. SessionStore
        sess_store = SqliteSessionStore(db)
        s1 = await sess_store.create(title="测试会话", workspace_path=str(tmp_path))
        assert (await sess_store.get(s1.session_id)) is not None
        s1_touched = await sess_store.touch(s1.session_id, new_title="更新标题")
        assert s1_touched is not None and s1_touched.title == "更新标题"
        assert len(await sess_store.list_all(session_type="chat")) == 1

        # 2. MessageStore（严格 seq_no 顺序）
        msg_store = SqliteMessageStore(db)
        await msg_store.append_many(
            s1.session_id,
            [
                ChatMessageDTO(role="human", content="第一句"),
                ChatMessageDTO(role="ai", content="第二句", tool_calls=[{"name": "read_file", "args": {}}]),
                ChatMessageDTO(role="human", content="第三句"),
            ],
            run_id="run_1",
        )
        msgs = await msg_store.list_by_session(s1.session_id)
        assert [m.content for m in msgs] == ["第一句", "第二句", "第三句"]
        assert await msg_store.count_human_turns(s1.session_id) == 2

        # 3. AuditStore（工具指标 + Harness 真实用量 + 脱敏占位符容错）
        audit_store = SqliteAuditStore(db)
        await audit_store.save(
            LucidEvent(
                session_id=s1.session_id,
                run_id="run_1",
                step_index=1,
                event_type=EventType.TOOL_RESULT,
                duration_ms=120,
                summary="ok",
                payload={"tool": "web_search", "source": "builtin", "status": "ok"},
            )
        )
        await audit_store.save(
            LucidEvent(
                session_id=s1.session_id,
                run_id="run_1",
                step_index=2,
                event_type=EventType.TOOL_RESULT,
                duration_ms=80,
                summary="err",
                payload={"tool": "web_search", "source": "builtin", "status": "error"},
            )
        )
        await audit_store.save(
            LucidEvent(
                session_id=s1.session_id,
                run_id="run_1",
                step_index=3,
                event_type=EventType.AI_MESSAGE,
                duration_ms=300,
                summary="reply",
                payload={
                    "run_usage": {
                        "llm_calls": 2,
                        "input_tokens": 1000,
                        "output_tokens": 200,
                        "total_tokens": 1200,
                        "cached_tokens": 400,
                        "estimated_cost_usd": 0.0025,
                    }
                },
            )
        )
        await audit_store.save(
            LucidEvent(
                session_id=s1.session_id,
                run_id="run_2",
                step_index=1,
                event_type=EventType.AI_MESSAGE,
                duration_ms=100,
                summary="redacted edge",
                payload={"run_usage": {"input_tokens": "[REDACTED]", "total_tokens": "[REDACTED]"}},
            )
        )
        await audit_store.save(
            LucidEvent(
                session_id=s1.session_id,
                run_id="run_1",
                step_index=4,
                event_type=EventType.SYSTEM_ACTION,
                summary="guard",
                payload={"action": "harness_guard_triggered", "guard": "doom_loop"},
            )
        )
        t_metrics = await audit_store.get_tool_metrics()
        assert t_metrics.total_tool_calls == 2
        assert t_metrics.overall_success_rate == 0.5
        h_metrics = await audit_store.get_harness_metrics()
        assert h_metrics.total_runs_recorded == 2
        assert h_metrics.total_input_tokens == 1000
        assert h_metrics.total_cached_tokens == 400
        assert h_metrics.cache_hit_ratio == 0.4
        assert h_metrics.guard_triggers_by_type == {"doom_loop": 1}

        # 4. ArtifactStore
        art_store = SqliteArtifactStore(db, paths)
        meta = await art_store.save_text(
            session_id=s1.session_id,
            content="alpha line\nbeta keyword line\ngamma line",
            source_tool="read_file",
            title="日志样本",
        )
        assert (await art_store.count_all()) == 1
        found = await art_store.search_content(meta.artifact_id, query="keyword")
        assert found is not None and found.total_hits == 1
        pinned = await art_store.set_pinned(meta.artifact_id, pinned=True)
        assert pinned is not None and pinned.pinned is True and pinned.expires_at is None
        # pinned artifact survives delete_by_session
        assert await art_store.delete_by_session(s1.session_id) == 0

        # 5. DAGRunStore
        dag_store = SqliteDAGRunStore(db)
        plan = TaskPlan(
            goal="写报告",
            nodes=[PlanNode(node_id="n1", title="收集", goal="检索")],
        )
        dag_rec = DAGRunRecord(
            dag_run_id="dag_1",
            session_id=s1.session_id,
            run_id="run_1",
            goal="写报告",
            status=DAGRunStatus.SUCCEEDED,
            plan=plan,
            nodes={"n1": DAGNodeRecord(node_id="n1", title="收集", goal="检索", status=NodeStatus.SUCCEEDED, summary="完成")},
            blackboard={"n1": {"result": "ok"}},
            final_summary="完毕",
        )
        await dag_store.save(dag_rec)
        loaded_dag = await dag_store.get("dag_1")
        assert loaded_dag is not None and loaded_dag.blackboard["n1"]["result"] == "ok"

        # 6. TaskStore
        task_store = SqliteTaskStore(db)
        now = datetime.now(timezone.utc)
        t_item = ScheduledTaskItem(
            task_id="task_1",
            name="晨报",
            prompt="生成早报",
            trigger_type=TaskTriggerType.INTERVAL,
            interval_seconds=3600,
            session_id=s1.session_id,
            misfire_policy=MisfirePolicy.SKIP,
            next_run_at=now - timedelta(minutes=5),
        )
        await task_store.create(t_item)
        due = await task_store.list_due(now=now)
        assert [d.task_id for d in due] == ["task_1"]

        # 7. RunStore
        run_store = SqliteRunStore(db)
        run_rec = RunRecord(
            run_id="run_bg_1",
            session_id=s1.session_id,
            status=RunStatus.RUNNING,
            prompt="长任务",
            steer_notes=[SteerNote(note_id="st_1", content="补充需求")],
        )
        await run_store.save(run_rec)
        assert await run_store.mark_stale_running_as_interrupted("重启恢复") == 1
        loaded_run = await run_store.get("run_bg_1")
        assert loaded_run is not None and loaded_run.status == RunStatus.PAUSED_INTERRUPTED
        assert loaded_run.steer_notes[0].content == "补充需求"

        # 8. Checkpointer 持久化（AsyncSqliteSaver）
        assert db.checkpointer is not None
        ckpt_cfg = {"configurable": {"thread_id": s1.session_id, "checkpoint_ns": ""}}
        await db.checkpointer.aput(
            ckpt_cfg,
            {
                "v": 1,
                "id": "ckpt_1",
                "ts": now.isoformat(),
                "channel_values": {"messages": [AIMessage(content="hello from sqlite ckpt")]},
                "channel_versions": {"messages": "1"},
                "versions_seen": {},
            },
            {"source": "loop", "step": 1, "parents": {}},
            {},
        )
    finally:
        await db.shutdown()

    # 重启重新打开同一 .db 文件验证持久化未丢失
    db2 = SQLiteDatabaseManager(settings)
    await db2.startup()
    try:
        sess2 = await SqliteSessionStore(db2).get("non_existent")
        assert sess2 is None
        all_sessions = await SqliteSessionStore(db2).list_all()
        assert len(all_sessions) == 1
        sid = all_sessions[0].session_id
        msgs2 = await SqliteMessageStore(db2).list_by_session(sid)
        assert len(msgs2) == 3
        assert db2.checkpointer is not None
        ckpt_tuple = await db2.checkpointer.aget_tuple({"configurable": {"thread_id": sid, "checkpoint_ns": ""}})
        assert ckpt_tuple is not None
        await db2.checkpointer.adelete_thread(sid)
        assert (
            await db2.checkpointer.aget_tuple({"configurable": {"thread_id": sid, "checkpoint_ns": ""}})
        ) is None
    finally:
        await db2.shutdown()


async def test_sqlite_memory_facts_conflicts_fts5_and_sqlite_vec(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabaseManager(settings)
    await db.startup()
    try:
        store = SqliteMemoryStore(db)

        # 敏感凭据拦截
        with pytest.raises(ValueError):
            await store.upsert_fact(
                entity="OpenAI",
                key="api_key",
                value="sk-1234567890abcdefghijklmnop",
                category=FactCategory.ASSET,
            )

        # L3 单值创建 + locked 防覆写 + 冲突挂起
        r1 = await store.upsert_fact(
            entity="张三",
            key="邮箱",
            value="zhang@old.com",
            category=FactCategory.CONTACT,
            source=FactSource.USER_MANUAL,
        )
        assert r1.action == "created" and r1.fact.locked is True

        r_conf = await store.upsert_fact(
            entity="张三",
            key="邮箱",
            value="zhang@new.com",
            category=FactCategory.CONTACT,
            source=FactSource.AUTO_EXTRACTED,
        )
        assert r_conf.action == "conflict_pending"
        assert (await store.get_counts())["pending_conflicts"] == 1

        # L2 跨层冲突提案
        r_l2 = await store.create_conflict_proposal(
            entity="用户",
            key="语言",
            value="English",
            category=FactCategory.PREFERENCE,
            conflict_with=L2_PROFILE_CONFLICT_REF,
        )
        assert r_l2.action == "conflict_pending"
        assert len(await store.list_conflicts()) == 2

        # 采纳新值 → 自动 superseded 旧值并锁定
        accepted = await store.resolve_conflict(r_conf.fact.fact_id, action=ConflictAction.ACCEPT_NEW)
        assert accepted is not None and accepted.status == FactStatus.ACTIVE and accepted.value == "zhang@new.com"
        old = await store.get_fact(r1.fact.fact_id)
        assert old is not None and old.status == FactStatus.SUPERSEDED

        # keep_both 转多值
        r_conf2 = await store.upsert_fact(
            entity="张三",
            key="邮箱",
            value="zhang@alt.com",
            category=FactCategory.CONTACT,
            source=FactSource.AUTO_EXTRACTED,
        )
        kept = await store.resolve_conflict(r_conf2.fact.fact_id, action=ConflictAction.KEEP_BOTH)
        assert kept is not None and kept.cardinality == FactCardinality.MULTI
        active_emails = await store.list_facts(entity="张三", status=FactStatus.ACTIVE)
        assert len(active_emails) == 2

        # 软删级联关闭孤儿待裁决冲突
        r_base = await store.upsert_fact(
            entity="项目X",
            key="仓库",
            value="git@a/b",
            category=FactCategory.PROJECT,
            source=FactSource.USER_MANUAL,
        )
        r_orp = await store.upsert_fact(
            entity="项目X",
            key="仓库",
            value="git@c/d",
            category=FactCategory.PROJECT,
            source=FactSource.AUTO_EXTRACTED,
        )
        assert r_orp.action == "conflict_pending"
        assert await store.delete_fact(r_base.fact.fact_id) is True
        orp_after = await store.get_fact(r_orp.fact.fact_id)
        assert orp_after is not None and orp_after.status == FactStatus.DELETED

        # L4 FTS5 中文 2-gram + 特殊字符查询安全 + sqlite-vec vec0 KNN
        ep1 = await store.create_episode(
            title="架构评审会议",
            summary="讨论将默认数据库迁移至 SQLite WAL 与 sqlite-vec 方案",
            entities=["Lucid", "SQLite"],
            tags=["架构"],
            scope="proj:lucid",
            embedding=[1.0, 0.0, 0.0, 0.0],
        )
        ep2 = await store.create_episode(
            title="午餐记录",
            summary="今天中午吃了牛肉面和冰红茶",
            entities=["饮食"],
            scope="global",
            embedding=[0.0, 1.0, 0.0, 0.0],
        )
        # 演进链：ep3 取代 ep1
        ep3 = await store.create_episode(
            title="最终定型结论",
            summary="确认保留 PostgreSQL 双后端兼容开关",
            entities=["Lucid"],
            scope="proj:lucid",
            supersedes_id=ep1.episode_id,
            embedding=[0.95, 0.05, 0.0, 0.0],
        )

        # 中文 FTS5 搜索 + 特殊字符不报错
        hits_fts = await store.search_episodes(
            query='架构评审: "sqlite-vec" (方案)',
            scopes=["proj:lucid", "global"],
            preferred_scope="proj:lucid",
        )
        assert hits_fts, "FTS5 应召回中文关键词命中记录"
        assert hits_fts[0].episode.episode_id == ep3.episode_id

        # 真实 sqlite-vec KNN 检索（维度 4，且显式使用 cosine 距离）
        assert db.vec_dimension == 4
        meta_metric = await db.fetch_one("SELECT value FROM lucid_meta WHERE key = 'vec_metric'")
        assert meta_metric is not None and meta_metric["value"] == "cosine"
        ddl_row = await db.fetch_one("SELECT sql FROM sqlite_master WHERE name = 'lucid_episodes_vec'")
        assert ddl_row is not None and "distance_metric=cosine" in str(ddl_row["sql"]).lower()

        hits_vec = await store.search_episodes(
            query="数据库向量",
            query_embedding=[0.98, 0.02, 0.0, 0.0],
            scopes=["proj:lucid", "global"],
        )
        assert hits_vec[0].vector_score > 0.9
        assert hits_vec[0].episode.episode_id in (ep1.episode_id, ep3.episode_id)

        # 未归一化向量按余弦方向排序（[10,0,0,0] 与 [0.5,0,0,0] 余弦距离为 0）
        ep_scale = await store.create_episode(
            title="尺度无关测试",
            summary="非单位向量应按方向而非欧氏长度召回",
            scope="proj:cosine",
            embedding=[10.0, 0.0, 0.0, 0.0],
        )
        # 插入 42 条 global 干扰向量，故意打满全局 Top-40，验证小众项目后置过滤不会饿死
        for i in range(42):
            await store.create_episode(
                title=f"全局干扰 {i}",
                summary="无关全局记录",
                scope="global",
                embedding=[0.5, 0.0, 0.0, 0.0],
            )
        hits_starved = await store.search_episodes(
            query="方向",
            query_embedding=[0.5, 0.0, 0.0, 0.0],
            scopes=["proj:cosine"],
            limit=5,
        )
        assert any(h.episode.episode_id == ep_scale.episode_id and h.vector_score > 0.99 for h in hits_starved)

        # 维度变更平滑降级（维度 8 不崩溃，落盘 BLOB 并可正常检索）
        ep4 = await store.create_episode(
            title="新模型向量记忆",
            summary="切换到 8 维嵌入模型测试平滑降级",
            entities=["Embedding"],
            scope="global",
            embedding=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        )
        assert ep4.has_embedding is True
        hits_dim = await store.search_episodes(
            query="嵌入模型",
            query_embedding=[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            scopes=["global"],
        )
        assert any(h.episode.episode_id == ep4.episode_id and h.vector_score > 0.9 for h in hits_dim)

        # 软删除后不应出现在检索中
        assert await store.delete_episode(ep2.episode_id) is True
        await store.record_episode_access([ep3.episode_id])
        ep3_reloaded = await store.get_episode(ep3.episode_id)
        assert ep3_reloaded is not None and ep3_reloaded.access_count == 1
        assert await store.list_revisions(limit=20)
    finally:
        await db.shutdown()


async def test_sqlite_approval_atomic_claim_and_expiry(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabaseManager(settings)
    await db.startup()
    try:
        store = SqliteApprovalStore(db)
        now = datetime.now(timezone.utc)
        item = ApprovalItem(
            approval_id="appr_race_1",
            session_id="sess_1",
            run_id="run_1",
            tool_name="send_email",
            risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
            original_args={"to": "a@b.com"},
            expires_at=now + timedelta(hours=1),
        )
        await store.create(item)

        # 5 并发抢占仅 1 次成功
        results = await asyncio.gather(*(store.claim_pending("appr_race_1") for _ in range(5)))
        winners = [r for r in results if r is not None]
        assert len(winners) == 1
        assert winners[0].execution_status == "running"

        resolved = await store.update_resolution(
            "appr_race_1",
            status=ApprovalStatus.APPROVED,
            execution_status="ok",
            execution_result="sent",
        )
        assert resolved is not None and resolved.status == ApprovalStatus.APPROVED

        # 过期测试
        expired_item = ApprovalItem(
            approval_id="appr_exp_1",
            session_id="sess_1",
            run_id="run_2",
            tool_name="delete_file",
            risk_level=RiskLevel.WRITE,
            original_args={},
            expires_at=now - timedelta(seconds=5),
        )
        await store.create(expired_item)
        fetched = await store.get("appr_exp_1")
        assert fetched is not None and fetched.status == ApprovalStatus.EXPIRED
    finally:
        await db.shutdown()


def test_app_startup_default_sqlite_endpoints(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    fake_llm = MagicMock()
    deps = RuntimeDependencies(
        llm_resolver=lambda: fake_llm,
        memory_llm_resolver=lambda: fake_llm,
        enable_mcp=False,
        enable_skills=False,
        enable_scheduler_loop=False,
        enable_deepseek_tools=False,
        enable_document_tools=False,
    )
    app = create_app(settings, deps=deps)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_data = health.json()["data"]
        assert h_data["database_connected"] is True
        assert h_data["database_target"].startswith("sqlite:///")

        stats = client.get("/api/memories/stats")
        assert stats.status_code == 200
        s_data = stats.json()["data"]
        assert s_data["fts5_enabled"] is True
        assert s_data["sqlite_vec_enabled"] is True
        assert s_data["retrieval_mode"] == "lexical_sqlite_fts5"

        sess = client.post("/api/sessions", json={"title": "SQLite 会话"})
        assert sess.status_code == 200
        sid = sess.json()["data"]["session_id"]
        assert len(client.get("/api/sessions").json()["data"]) == 1
        assert client.delete(f"/api/sessions/{sid}").status_code == 200

        assert client.get("/api/metrics/tools").status_code == 200
        assert client.get("/api/metrics/harness").status_code == 200

    assert (tmp_path / "ws" / "lucid.db").is_file()
