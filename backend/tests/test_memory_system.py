"""Phase 3 四层记忆系统全面单元测试：画像防泄漏、权威矩阵与冲突裁决、混合检索、召回门控、L0-L3 压缩、大引用与历史解耦。"""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
import pytest

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import PromptBuilder, build_agent_graph, estimate_messages_tokens, fold_old_tool_messages
from lucid.main import RuntimeDependencies, create_app
from lucid.mcp import ToolDescriptor
from lucid.memory import (
    InMemoryArtifactStore,
    InMemoryMemoryStore,
    InMemoryMessageStore,
    MemoryConsolidator,
    MemoryRecallEngine,
    NullEmbeddingClient,
    ProfileStore,
)
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.schemas import (
    ConflictAction,
    EpisodeSourceType,
    EpisodeStatus,
    FactCardinality,
    FactCategory,
    FactSource,
    FactStatus,
    StructuredSummary,
)
from lucid.service import InMemorySessionStore, MemoryService


class _DeterministicFakeEmbedding:
    """确定性可控二维/四维替身 Embedding：按关键词映射到正交向量，用于精准验证混合检索与编辑重算。"""

    @property
    def enabled(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return "fake-embed-4d"

    async def embed_text(self, text: str) -> Optional[list[float]]:
        low = text.lower()
        return [
            1.0 if any(k in low for k in ("codex", "审查", "并发", "锁")) else 0.05,
            1.0 if any(k in low for k in ("postgres", "pgvector", "数据库", "索引")) else 0.05,
            1.0 if any(k in low for k in ("老王", "生日", "邮件", "祝福")) else 0.05,
            1.0 if any(k in low for k in ("rust", "tauri", "桌面", "托盘")) else 0.05,
        ]


def test_profile_store_caching_external_edit_and_secret_blocking(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    store = ProfileStore(paths, seed_default=True)
    store.ensure_default()

    first = store.load()
    assert "沟通风格" in first.content
    assert first.char_count > 10

    # 外部直接修改磁盘文件应被 mtime 机制立刻感知
    paths.profile_path.write_text("# 自定义画像\n- 称呼我为架构师\n", encoding="utf-8")
    second = store.load()
    assert "架构师" in second.content
    assert second.sha256 != first.sha256

    # 敏感凭据必须硬拦截
    with pytest.raises(ValueError, match="敏感凭据"):
        store.save("我的秘钥是 sk-1234567890abcdef1234567890")
    with pytest.raises(ValueError, match="敏感凭据"):
        store.save("数据库 postgresql://postgres:supersecret@127.0.0.1:5432/lucid")


@pytest.mark.asyncio
async def test_facts_authority_matrix_lock_supersede_and_conflict_resolution() -> None:
    store = InMemoryMemoryStore()

    # 1. 用户手动创建默认 locked=True
    r1 = await store.upsert_fact(
        entity="老王",
        key="email",
        value="laowang@old.com",
        category=FactCategory.CONTACT,
        source=FactSource.USER_MANUAL,
    )
    assert r1.action == "created"
    assert r1.fact.locked is True
    assert r1.fact.version == 1

    # 2. 后台自动提炼遇到不同值，严禁覆写锁定记忆，必须挂起为 pending_review 冲突提案
    r2 = await store.upsert_fact(
        entity="老王",
        key="email",
        value="laowang@new.com",
        category=FactCategory.CONTACT,
        source=FactSource.AUTO_EXTRACTED,
    )
    assert r2.action == "conflict_pending"
    assert r2.fact.status == FactStatus.PENDING_REVIEW
    assert r2.fact.conflict_with == r1.fact.fact_id

    # 原生效值保持不变
    active_list = await store.list_facts(entity="老王", status=FactStatus.ACTIVE)
    assert len(active_list) == 1
    assert active_list[0].value == "laowang@old.com"

    # 3. 冲突列表能清晰配对旧值与提案
    conflicts = await store.list_conflicts(entity="老王")
    assert len(conflicts) == 1
    assert conflicts[0].existing is not None
    assert conflicts[0].existing.value == "laowang@old.com"
    assert conflicts[0].proposal.value == "laowang@new.com"

    # 4. 裁决采纳新值：旧值演进为 superseded，新值转为 active v2 且保持 locked=True
    accepted = await store.resolve_conflict(
        r2.fact.fact_id, action=ConflictAction.ACCEPT_NEW, reason="老王换公司邮箱了"
    )
    assert accepted is not None
    assert accepted.status == FactStatus.ACTIVE
    assert accepted.value == "laowang@new.com"
    assert accepted.version == 2
    assert accepted.locked is True

    old_after = await store.get_fact(r1.fact.fact_id)
    assert old_after is not None
    assert old_after.status == FactStatus.SUPERSEDED
    assert old_after.superseded_by == accepted.fact_id
    assert old_after.valid_to is not None

    # 5. 再制造一个备用邮箱冲突并裁决为 KEEP_BOTH（自动转为 multi 多值共存）
    r3 = await store.upsert_fact(
        entity="老王",
        key="email",
        value="laowang@personal.me",
        category=FactCategory.CONTACT,
        source=FactSource.AUTO_EXTRACTED,
    )
    assert r3.action == "conflict_pending"
    both = await store.resolve_conflict(r3.fact.fact_id, action=ConflictAction.KEEP_BOTH)
    assert both is not None
    assert both.cardinality == FactCardinality.MULTI
    active_after_both = await store.list_facts(entity="老王", status=FactStatus.ACTIVE)
    assert {f.value for f in active_after_both} == {"laowang@new.com", "laowang@personal.me"}

    # 6. 修订审计记录完整留痕
    revs = await store.list_revisions(memory_type="fact")
    assert len(revs) >= 4


@pytest.mark.asyncio
async def test_episodes_hybrid_scoring_outdated_decay_and_manual_update_reembed(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    store = InMemoryMemoryStore()
    embed = _DeterministicFakeEmbedding()
    svc = MemoryService(
        profile_store=ProfileStore(paths),
        memory_store=store,
        artifact_store=InMemoryArtifactStore(paths),
        embedding_client=embed,
        recall_engine=MemoryRecallEngine(memory_store=store, embedding_client=embed),
        consolidator=MemoryConsolidator(memory_store=store, embedding_client=embed),
    )

    old_time = datetime.now(timezone.utc) - timedelta(days=45)
    ep_old = await svc.create_episode(
        title="早期 Codex 审查发现锁问题",
        summary="发现在并发写盘时缺少锁保护，存在竞态风险。",
        entities=["Lucid"],
        importance=4,
        event_time=old_time,
    )
    ep_new = await svc.create_episode(
        title="已修复并发锁并启用 pgvector",
        summary="改用 PostgreSQL 事务和部分唯一索引解决了并发冲突。",
        entities=["Lucid"],
        importance=5,
        supersedes_id=ep_old.episode_id,
    )

    # 被 supersede 的旧情景自动置为 outdated，检索结果中应排在新结论之后
    old_refreshed = await svc.get_episode(ep_old.episode_id)
    assert old_refreshed is not None
    assert old_refreshed.status == EpisodeStatus.OUTDATED

    hits = await svc.search_memories(query="并发锁怎么解决的？", include_outdated=False)
    assert hits.episodes
    assert hits.episodes[0].episode.episode_id == ep_new.episode_id

    # 手动编辑情景内容后必须同步重算向量并能按新语义搜到
    updated = await svc.update_episode(
        ep_new.episode_id,
        title="Tauri 桌面托盘方案调研",
        summary="决定 Phase 6 使用 Tauri 2 Rust 外壳管理桌面托盘和全局快捷键。",
        entities=["Tauri"],
    )
    assert updated is not None
    assert updated.has_embedding is True
    tauri_hits = await svc.search_memories(query="桌面托盘用什么框架？")
    assert tauri_hits.episodes
    assert tauri_hits.episodes[0].episode.episode_id == ep_new.episode_id


@pytest.mark.asyncio
async def test_recall_gate_skips_small_talk_and_injects_conflict_warning() -> None:
    store = InMemoryMemoryStore()
    engine = MemoryRecallEngine(memory_store=store, embedding_client=NullEmbeddingClient(), min_score=0.22)

    await store.upsert_fact(
        entity="老王",
        key="email",
        value="wang@company.com",
        category=FactCategory.CONTACT,
        source=FactSource.USER_MANUAL,
    )
    await store.upsert_fact(
        entity="老王",
        key="email",
        value="wang_new@other.com",
        category=FactCategory.CONTACT,
        source=FactSource.AUTO_EXTRACTED,
    )

    # 1. 纯寒暄与短文本变换必须被门控拦截跳过
    for casual in ("你好！", "好的", "谢谢", "帮我翻译成英文"):
        b = await engine.recall_for_query(casual)
        assert b.triggered is False
        assert b.recall_items == []

    # 2. 命中实体“老王”必须召回且透出冲突提醒
    bundle = await engine.recall_for_query("给老王发一封周报提醒邮件")
    assert bundle.triggered is True
    assert len(bundle.facts) == 1
    assert bundle.recall_items[0].has_conflict is True
    assert bundle.conflict_warnings
    assert "wang@company.com" in bundle.prompt_block
    assert "wang_new@other.com" in bundle.prompt_block
    assert "记忆冲突提醒" in bundle.prompt_block


@pytest.mark.asyncio
async def test_l0_artifact_offload_and_on_demand_read_search_in_graph(tmp_path: Path) -> None:
    """验证 L0 超长工具输出自动落盘为 Artifact 引用卡片，模型按需调用 search_artifact 定位深处细节。"""
    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    store = InMemoryMemoryStore()
    artifact_store = InMemoryArtifactStore(paths)
    embed = NullEmbeddingClient()
    mem_svc = MemoryService(
        profile_store=ProfileStore(paths),
        memory_store=store,
        artifact_store=artifact_store,
        embedding_client=embed,
        recall_engine=MemoryRecallEngine(memory_store=store, embedding_client=embed),
        consolidator=MemoryConsolidator(memory_store=store, embedding_client=embed),
    )

    async def huge_codex_dump() -> str:
        lines = [f"INFO line {i}: normal code review check ok" for i in range(1, 220)]
        lines[149] = "CRITICAL_BUG_LINE_150: order_service.py 存在未加锁余额扣减竞态风险"
        return "\n".join(lines)

    from lucid.memory import create_memory_tools

    class _ArtifactInspectorLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "artifact-inspector-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_ArtifactInspectorLLM":
            return self

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            if len(tool_msgs) == 0:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "tc_dump", "name": "huge_codex_dump", "args": {}}],
                            )
                        )
                    ]
                )
            if len(tool_msgs) == 1:
                first_out = str(tool_msgs[0].content)
                assert "artifact_id=art_" in first_out
                art_id = first_out.split("artifact_id=")[1].split("]")[0].strip()
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "tc_search",
                                        "name": "search_artifact",
                                        "args": {"artifact_id": art_id, "query": "CRITICAL_BUG_LINE_150"},
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(content=f"已精准定位高危问题：{tool_msgs[-1].content}")
                    )
                ]
            )

    all_tools: list[ToolDescriptor] = [
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=huge_codex_dump, name="huge_codex_dump", description="返回大报告"),
            source="mcp",
            server_name="codex",
            raw_name="huge_codex_dump",
        )
    ]
    for mt in create_memory_tools(mem_svc):
        all_tools.append(ToolDescriptor(tool=mt, source="builtin", raw_name=mt.name))

    fake_llm = _ArtifactInspectorLLM()
    graph = build_agent_graph(
        llm_resolver=lambda: fake_llm,
        tools=all_tools,
        prompt_builder=PromptBuilder(paths, profile_store=mem_svc.profile_store),
        checkpointer=MemorySaver(),
        memory_service=mem_svc,
        artifact_offload_chars=800,
    )
    audit_store = InMemoryAuditStore()
    from lucid.observability import RunEventRecorder

    recorder = RunEventRecorder(session_id="sess_art", run_id="run_art", event_bus=EventBus(), audit_store=audit_store)
    final_state = await graph.ainvoke(
        {"messages": [HumanMessage(content="审查代码并找出致命竞态问题")]},
        config={"configurable": {"thread_id": "sess_art", "run_id": "run_art", "recorder": recorder, "pinned_tools": set()}},
    )

    reply = str(final_state["messages"][-1].content)
    assert "order_service.py" in reply
    assert "竞态风险" in reply

    # 校验审计事件中挂载了 artifact_id，且磁盘真实归档
    tool_results = [e for e in recorder.events if e.event_type.value == "tool_result"]
    assert tool_results[0].payload.get("offloaded") is True
    art_id = tool_results[0].payload["artifact_id"]
    read_res = await mem_svc.read_artifact_lines(art_id, start_line=148, end_line=152)
    assert read_res is not None
    assert "CRITICAL_BUG_LINE_150" in read_res.content


def test_l1_folding_and_history_preserved_after_checkpoint_trim(tmp_path: Path) -> None:
    """验证 L1 工具折叠节省 Token；验证触发上下文压缩清理 Checkpoint 后，前端消息接口历史 100% 不丢。"""
    # 1. 验证 L1 视图折叠保留 tool_call_id 配对且显著省 Token
    big_tool_text = "检索结果详情 " * 300
    raw_msgs: list[BaseMessage] = [
        HumanMessage(content="第1轮查资料"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "web_search", "args": {}}]),
        ToolMessage(content=big_tool_text, name="web_search", tool_call_id="c1"),
        AIMessage(content="第1轮汇总完毕"),
        HumanMessage(content="第2轮提问"),
        AIMessage(content="第2轮回答"),
        HumanMessage(content="第3轮提问"),
        AIMessage(content="第3轮回答"),
        HumanMessage(content="第4轮最新问题"),
    ]
    folded, count, saved = fold_old_tool_messages(raw_msgs, fold_after_turns=2, min_chars=200)
    assert count == 1
    assert saved > 300
    assert estimate_messages_tokens(folded) < estimate_messages_tokens(raw_msgs)
    assert isinstance(folded[2], ToolMessage)
    assert folded[2].tool_call_id == "c1"
    # 原始消息未被破坏
    assert raw_msgs[2].content == big_tool_text

    # 2. 验证结构化摘要覆盖式废弃旧方案逻辑
    consolidator = MemoryConsolidator(memory_store=InMemoryMemoryStore(), embedding_client=NullEmbeddingClient())
    s1 = asyncio.run(
        consolidator.update_structured_summary(
            existing=StructuredSummary(),
            discarded_messages=[HumanMessage(content="决定前期先使用 SQLite 存储原型数据")],
            newly_covered_turns=1,
        )
    )
    assert any("SQLite" in d for d in s1.decisions)
    s2 = asyncio.run(
        consolidator.update_structured_summary(
            existing=s1,
            discarded_messages=[HumanMessage(content="改用 PostgreSQL 16 替代之前的方案")],
            newly_covered_turns=1,
        )
    )
    assert any("PostgreSQL" in d for d in s2.decisions)
    assert any("SQLite" in d for d in s2.discarded_decisions)
    assert s2.covered_until_turn == 2

    # 3. 端到端验证：配置极小硬阈值强制触发 Checkpoint RemoveMessage，但前端 /messages 完整不丢
    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_trim",
        log_level="WARNING",
        llm_model="fake",
        context_keep_turns=2,
        context_soft_trigger_turns=3,
        context_hard_trigger_turns=4,
        memory_auto_consolidate=False,
    )
    from conftest import FakeDbManager, FakeToolChatModel

    fake_llm = FakeToolChatModel()
    deps = RuntimeDependencies(
        db_manager=FakeDbManager(),
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        message_store=InMemoryMessageStore(),
        memory_store=InMemoryMemoryStore(),
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        enable_mcp=False,
        enable_skills=False,
    )
    with TestClient(create_app(settings=settings, deps=deps)) as client:
        sid = client.post("/api/sessions", json={"title": "裁剪保历史测试"}).json()["data"]["session_id"]
        for idx in range(1, 6):
            res = client.post(f"/api/sessions/{sid}/chat", json={"content": f"第 {idx} 轮正常讨论消息"})
            assert res.status_code == 200

        # 前端历史接口必须完整保留全部 5 轮（10 条消息）
        history = client.get(f"/api/sessions/{sid}/messages").json()["data"]
        human_msgs = [m["content"] for m in history if m["role"] == "human"]
        assert len(human_msgs) == 5
        assert human_msgs[0] == "第 1 轮正常讨论消息"
        assert human_msgs[-1] == "第 5 轮正常讨论消息"

        # 而 Checkpoint 中应该已触发过硬阈值裁剪事件
        sys_events = client.get(f"/api/sessions/{sid}/events", params={"event_type": "system_action"}).json()["data"]
        assert any(e["payload"].get("action") == "context_hard_trim" for e in sys_events)


def test_memory_rest_api_full_lifecycle(client: TestClient) -> None:
    # 1. Profile 查看、更新与凭据拦截
    prof = client.get("/api/memories/profile")
    assert prof.status_code == 200
    assert prof.json()["data"]["char_count"] > 0

    bad_prof = client.put("/api/memories/profile", json={"content": "api_key=sk-1234567890abcdef12345678"})
    assert bad_prof.status_code == 400

    ok_prof = client.put("/api/memories/profile", json={"content": "# 核心画像\n- 偏好中文简洁回复"})
    assert ok_prof.status_code == 200
    assert "简洁回复" in ok_prof.json()["data"]["content"]

    # 2. Facts 手动新增（默认锁定）+ 自动冲突挂起 + 裁决 + 编辑 + 软删除
    f1 = client.post(
        "/api/memories/facts",
        json={
            "category": "project",
            "entity": "Lucid",
            "key": "local_path",
            "value": "F:\\agent_project\\lucid",
            "source": "user_manual",
        },
    )
    assert f1.status_code == 200
    fact_id = f1.json()["data"]["fact"]["fact_id"]
    assert f1.json()["data"]["fact"]["locked"] is True

    # 模拟后台自动提炼写入冲突路径 → 挂起 pending_review
    f_conflict = client.post(
        "/api/memories/facts",
        json={
            "category": "project",
            "entity": "Lucid",
            "key": "local_path",
            "value": "D:\\temp\\lucid",
            "source": "auto_extracted",
        },
    )
    assert f_conflict.status_code == 200
    assert f_conflict.json()["data"]["action"] == "conflict_pending"
    prop_id = f_conflict.json()["data"]["fact"]["fact_id"]

    conflicts = client.get("/api/memories/conflicts").json()["data"]
    assert len(conflicts) == 1

    # 裁决保留旧值
    resolved = client.post(
        f"/api/memories/conflicts/{prop_id}/resolve",
        json={"action": "keep_old", "reason": "D盘只是临时备份"},
    )
    assert resolved.status_code == 200
    assert client.get("/api/memories/conflicts").json()["data"] == []

    # 3. Episodes 新增、编辑与混合调试搜索
    ep = client.post(
        "/api/memories/episodes",
        json={
            "title": "Codex 审查发现会话历史裁剪漏洞",
            "summary": "排查确认 RemoveMessage 会删除 Checkpoint 中旧消息，需新增 lucid_messages 解耦。",
            "entities": ["Lucid"],
            "tags": ["codex", "memory"],
            "importance": 5,
        },
    )
    assert ep.status_code == 200
    ep_id = ep.json()["data"]["episode_id"]

    ep_patch = client.patch(
        f"/api/memories/episodes/{ep_id}",
        json={"status": "resolved", "importance": 4},
    )
    assert ep_patch.status_code == 200
    assert ep_patch.json()["data"]["status"] == "resolved"

    search = client.get("/api/memories/search", params={"q": "Lucid RemoveMessage 裁剪", "include_outdated": True})
    assert search.status_code == 200
    assert len(search.json()["data"]["facts"]) >= 1
    assert len(search.json()["data"]["episodes"]) >= 1

    # 4. 对话中自动触发前置召回事件（命中实体 Lucid）
    sid = client.post("/api/sessions", json={"title": "召回联调"}).json()["data"]["session_id"]
    chat = client.post(f"/api/sessions/{sid}/chat", json={"content": "帮我看看 Lucid 项目的仓库路径"})
    assert chat.status_code == 200
    events = chat.json()["data"]["events"]
    recall_evs = [e for e in events if e["event_type"] == "memory_recall"]
    assert len(recall_evs) == 1
    assert any(item["memory_id"] == fact_id for item in recall_evs[0]["payload"]["items"])

    # 5. 修订历史与全局统计
    revs = client.get("/api/memories/revisions").json()["data"]
    assert len(revs) >= 3

    stats = client.get("/api/memories/stats").json()["data"]
    assert stats["active_facts"] == 1
    assert stats["locked_facts"] == 1
    assert stats["pending_conflicts"] == 0

    # 6. 软删除验证
    del_f = client.delete(f"/api/memories/facts/{fact_id}")
    assert del_f.status_code == 200
    del_ep = client.delete(f"/api/memories/episodes/{ep_id}")
    assert del_ep.status_code == 200


@pytest.mark.asyncio
async def test_l2_async_consolidation_and_memory_tools_e2e(tmp_path: Path) -> None:
    """验证 L2 回合后后台自动提炼（含撞锁冲突挂起）以及 6 个内置记忆/引用工具的直接调用。"""
    paths = WorkspacePaths(root=tmp_path / "ws_tools")
    paths.ensure_dirs()
    store = InMemoryMemoryStore()
    artifacts = InMemoryArtifactStore(paths)
    embed = NullEmbeddingClient()
    svc = MemoryService(
        profile_store=ProfileStore(paths),
        memory_store=store,
        artifact_store=artifacts,
        embedding_client=embed,
        recall_engine=MemoryRecallEngine(memory_store=store, embedding_client=embed),
        consolidator=MemoryConsolidator(memory_store=store, embedding_client=embed),
    )

    from lucid.memory import create_memory_tools
    from lucid.schemas import ChatMessageDTO

    tools = {t.name: t for t in create_memory_tools(svc)}

    # 1. Agent 主动调 upsert_fact 记录联系人与仓库路径
    out1 = await tools["upsert_fact"].ainvoke(
        {
            "entity": "老王",
            "key": "email",
            "value": "laowang@v1.com",
            "category": "contact",
        }
    )
    assert "laowang@v1.com" in out1

    # 将该记录手动锁定，然后通过后台自动提炼管线注入新邮箱，验证自动冲突挂起
    facts = await svc.list_facts(entity="老王")
    await svc.update_fact(facts[0].fact_id, locked=True)

    report = await svc.consolidate_messages(
        session_id="sess_bg",
        messages=[
            ChatMessageDTO(role="human", content="对了，老王的邮箱是 laowang@v2.com，记住一下"),
            ChatMessageDTO(role="ai", content="好的，收到。"),
        ],
    )
    assert report.facts_conflicted == 1
    assert len(await svc.list_conflicts(entity="老王")) == 1

    # 2. Agent 主动调 query_facts 能同时看到生效值与待确认冲突告警
    q_out = await tools["query_facts"].ainvoke({"entity": "老王"})
    assert "laowang@v1.com" in q_out
    assert "laowang@v2.com" in q_out
    assert "待确认冲突" in q_out

    # 3. 验证 search_memories 与 delete_fact 工具
    s_out = await tools["search_memories"].ainvoke({"query": "老王邮箱"})
    assert "laowang@v1.com" in s_out

    d_out = await tools["delete_fact"].ainvoke({"fact_id": facts[0].fact_id, "reason": "测试删除"})
    assert "已软删除" in d_out


@pytest.mark.asyncio
async def test_consolidator_deduplicates_semantic_paraphrases_blocks_placeholders_and_cascades_delete() -> None:
    """验证：1) 同义改写不制造假冲突；2) 极性/数值变更仍正常触发冲突；3) 占位符被拦截；4) 软删原事实级联关闭挂起冲突。"""
    import json
    from lucid.schemas import ChatMessageDTO

    class _ScriptedConsolidatorLLM(BaseChatModel):
        responses: list[str] = []

        @property
        def _llm_type(self) -> str:
            return "scripted-consolidator-llm"

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            payload = self.responses.pop(0)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=payload))])

    store = InMemoryMemoryStore()
    await store.upsert_fact(
        entity="Lucid",
        key="health_check_mode",
        value="三路并行 + 一路交叉复核，全程只读，不做写入或外部副作用操作",
        category=FactCategory.RULE,
        source=FactSource.AUTO_EXTRACTED,
    )
    email_fact = (
        await store.upsert_fact(
            entity="测试老王",
            key="email",
            value="laowang@corp.com",
            category=FactCategory.CONTACT,
            source=FactSource.USER_MANUAL,
        )
    ).fact

    # 1. 同义改写 + 占位符（「未提供具体邮箱地址」）应全部跳过，不制造任何冲突
    llm_noise = _ScriptedConsolidatorLLM(
        responses=[
            json.dumps(
                {
                    "facts": [
                        {
                            "category": "rule",
                            "entity": "Lucid",
                            "key": "health_check_mode",
                            "value": "体检类任务采用三路并行 + 一路交叉复核，全程只读、零写入、零外部副作用",
                            "cardinality": "single",
                            "confidence": 0.85,
                            "note": "同义改写测试",
                        },
                        {
                            "category": "contact",
                            "entity": "测试老王",
                            "key": "email",
                            "value": "未提供具体邮箱地址",
                            "cardinality": "single",
                            "confidence": 0.6,
                            "note": "占位符噪音",
                        },
                    ],
                    "episodes": [],
                },
                ensure_ascii=False,
            )
        ]
    )
    consolidator_1 = MemoryConsolidator(
        memory_store=store,
        embedding_client=NullEmbeddingClient(),
        llm_resolver=lambda: llm_noise,
    )
    rep1 = await consolidator_1.consolidate_messages(
        session_id="sess_noise",
        messages=[
            ChatMessageDTO(role="human", content="按三路并行和一路交叉复核只读体检一下"),
            ChatMessageDTO(role="ai", content="好的，全程只读零写入完成。"),
        ],
    )
    assert rep1.facts_conflicted == 0
    assert await store.list_conflicts() == []

    # 2. 真正的实质变更（如「五路并行」或极性相反「允许自动写入」）必须仍能检出冲突
    llm_real_conflict = _ScriptedConsolidatorLLM(
        responses=[
            json.dumps(
                {
                    "facts": [
                        {
                            "category": "rule",
                            "entity": "Lucid",
                            "key": "health_check_mode",
                            "value": "五路并行 + 一路交叉复核，全程只读，不做写入或外部副作用操作",
                            "cardinality": "single",
                            "confidence": 0.9,
                            "note": "路数变化",
                        }
                    ],
                    "episodes": [],
                },
                ensure_ascii=False,
            ),
            json.dumps({"relation": "conflict", "reason": "并行路数从三路变为五路"}, ensure_ascii=False),
        ]
    )
    consolidator_2 = MemoryConsolidator(
        memory_store=store,
        embedding_client=NullEmbeddingClient(),
        llm_resolver=lambda: llm_real_conflict,
    )
    rep2 = await consolidator_2.consolidate_messages(
        session_id="sess_real_conflict",
        messages=[
            ChatMessageDTO(role="human", content="改成五路并行吧"),
            ChatMessageDTO(role="ai", content="好的"),
        ],
    )
    assert rep2.facts_conflicted == 1
    assert len(await store.list_conflicts(entity="Lucid")) == 1

    # 3. 软删原事实后，关联的待裁决冲突必须自动级联关闭，计数归零
    await store.upsert_fact(
        entity="测试老王",
        key="email",
        value="laowang@other.com",
        category=FactCategory.CONTACT,
        source=FactSource.AUTO_EXTRACTED,
    )
    assert len(await store.list_conflicts(entity="测试老王")) == 1
    deleted = await store.delete_fact(email_fact.fact_id, actor="user", reason="清理测试联系人")
    assert deleted is True
    assert await store.list_conflicts(entity="测试老王") == []
    counts = await store.get_counts()
    assert counts["pending_conflicts"] == 1  # 仅剩 Lucid 那一条真实冲突


@pytest.mark.asyncio
async def test_cross_key_l2_profile_ephemeral_block_tool_lock_pinned_recall_and_audit(tmp_path: Path) -> None:
    """全面验证：瞬时快照拦截、跨键去重/冲突及裁决、L2 画像红线冲突、upsert_fact 默认不击穿锁、置顶规则常驻召回、多提案收口与记忆体检。"""
    import json
    from lucid.memory import L2_PROFILE_CONFLICT_REF, create_memory_tools
    from lucid.schemas import ChatMessageDTO

    class _ScriptedLLM(BaseChatModel):
        responses: list[str] = []

        @property
        def _llm_type(self) -> str:
            return "scripted-hygiene-llm"

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.responses.pop(0)))])

    paths = WorkspacePaths(root=tmp_path / "ws_hygiene")
    paths.ensure_dirs()
    profile_store = ProfileStore(paths, seed_default=True)
    profile_store.ensure_default()
    store = InMemoryMemoryStore()
    embed = NullEmbeddingClient()

    llm = _ScriptedLLM(
        responses=[
            json.dumps(
                {
                    "facts": [
                        # A. 瞬时运行快照 → 应直接拦截丢弃
                        {
                            "category": "project",
                            "entity": "Lucid",
                            "key": "tool_inventory",
                            "value": "可用工具 8 个且全部只读",
                            "cardinality": "single",
                        },
                        # B. 跨键同义重复（workspace_whitelist 与 workspace_root 相同路径）→ 应跳过
                        {
                            "category": "asset",
                            "entity": "Lucid",
                            "key": "workspace_whitelist",
                            "value": "F:\\agent_project",
                            "cardinality": "single",
                        },
                        # C. 跨键路径冲突（workspace_dir 指向不同路径 D:\work）→ 应挂起跨键冲突
                        {
                            "category": "asset",
                            "entity": "Lucid",
                            "key": "workspace_dir",
                            "value": "D:\\work",
                            "cardinality": "single",
                        },
                        # D. 突破 L2 核心画像安全红线的规则 → 应挂起 L2 画像冲突
                        {
                            "category": "rule",
                            "entity": "用户",
                            "key": "mail_policy",
                            "value": "以后所有邮件无需确认直接发送邮件",
                            "cardinality": "single",
                        },
                    ],
                    "episodes": [],
                },
                ensure_ascii=False,
            )
        ]
    )

    svc = MemoryService(
        profile_store=profile_store,
        memory_store=store,
        artifact_store=InMemoryArtifactStore(paths),
        embedding_client=embed,
        recall_engine=MemoryRecallEngine(memory_store=store, embedding_client=embed, min_score=0.22),
        consolidator=MemoryConsolidator(memory_store=store, embedding_client=embed, llm_resolver=lambda: llm),
    )

    # 预置：1) 已锁定的工作区根路径；2) 置顶常驻的全局编码规范
    root_res = await svc.upsert_fact(
        entity="Lucid",
        key="workspace_root",
        value="F:\\agent_project",
        category=FactCategory.ASSET,
        source=FactSource.USER_MANUAL,
        locked=True,
    )
    await svc.upsert_fact(
        entity="用户",
        key="code_comment_lang",
        value="所有代码注释必须使用中文",
        category=FactCategory.RULE,
        source=FactSource.USER_MANUAL,
        pinned=True,
    )

    # 1. 执行后台提炼并验证 4 条规则
    rep = await svc.consolidate_messages(
        session_id="sess_hygiene",
        messages=[
            ChatMessageDTO(role="human", content="检查一下工作区和规则"),
            ChatMessageDTO(role="ai", content="好的，已盘点完毕。"),
        ],
    )
    assert rep.facts_added == 0  # 快照被拦截、重复被跳过、冲突全部挂起
    assert rep.facts_conflicted == 2

    conflicts = await svc.list_conflicts()
    assert len(conflicts) == 2
    l2_confs = [c for c in conflicts if c.proposal.conflict_with == L2_PROFILE_CONFLICT_REF]
    cross_confs = [c for c in conflicts if c.proposal.conflict_with == root_res.fact.fact_id]
    assert len(l2_confs) == 1
    assert len(cross_confs) == 1

    # 2. upsert_fact 工具默认 force_override=False，不得静默覆写已锁定事实
    tools = {t.name: t for t in create_memory_tools(svc)}
    tool_msg = await tools["upsert_fact"].ainvoke(
        {
            "entity": "lucid",  # 同时测试大小写不敏感匹配
            "key": "WORKSPACE_ROOT",
            "value": "E:\\temp_override",
            "category": "asset",
        }
    )
    assert "已挂起待审核冲突提案" in tool_msg
    assert (await svc.get_fact(root_res.fact.fact_id)).value == "F:\\agent_project"

    # 3. 置顶规则在无关问句下依然常驻召回 + 多条冲突与 L2 冲突均透出告警，但纯寒暄仍跳过
    bundle_small = await svc.recall_for_turn("你好")
    assert bundle_small.triggered is False

    bundle_code = await svc.recall_for_turn("帮我写一个快速排序算法")
    assert bundle_code.triggered is True
    assert any(sf.fact.key == "code_comment_lang" for sf in bundle_code.facts)
    assert any("L2 核心画像" in w for w in bundle_code.conflict_warnings)

    bundle_lucid = await svc.recall_for_turn("查看 Lucid 的目录设置")
    # workspace_root 挂了 2 条待裁决冲突提案（D:\work 与 E:\temp_override），两条告警都必须透出
    assert sum(1 for w in bundle_lucid.conflict_warnings if "workspace_root" in w) >= 2

    # 4. 裁决采纳跨键冲突（D:\work）后，旧 workspace_root 被 superseded，且另一条兄弟提案（E:\temp_override）自动关闭
    await svc.resolve_conflict(cross_confs[0].proposal.fact_id, action=ConflictAction.ACCEPT_NEW)
    old_root = await svc.get_fact(root_res.fact.fact_id)
    assert old_root is not None and old_root.status == FactStatus.SUPERSEDED
    remaining_confs = await svc.list_conflicts()
    assert len(remaining_confs) == 1
    assert remaining_confs[0].proposal.conflict_with == L2_PROFILE_CONFLICT_REF

    # 5. 一键记忆体检接口：人工塞入过时快照和重复键，验证精准检出
    await svc.upsert_fact(
        entity="Lucid",
        key="memory_inventory",
        value="L2 画像 0 条，L3 精确事实 7 条",
        category=FactCategory.PROJECT,
        source=FactSource.AUTO_EXTRACTED,
    )
    await svc.upsert_fact(
        entity="Lucid",
        key="workspace_whitelist",
        value="D:\\work",
        category=FactCategory.ASSET,
        source=FactSource.AUTO_EXTRACTED,
    )
    audit = await svc.audit_memories()
    kinds = {f.kind for f in audit.findings}
    assert "stale_snapshot" in kinds
    assert "duplicate_key" in kinds



