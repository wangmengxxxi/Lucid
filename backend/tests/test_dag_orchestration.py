"""Phase 4A 动态 DAG 多 Agent 编排全面单元测试：无环校验、最小权限隔离、并发提速、条件跳过、局部 Replan 与 API 回放。"""

import asyncio
import json
from pathlib import Path
import time
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
import pytest

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import (
    DAGOrchestrator,
    DAGPlanner,
    InMemoryDAGRunStore,
    PlanValidationError,
    SubagentRunner,
    assemble_scoped_tools,
    build_capability_catalog,
    evaluate_skip_condition,
    validate_task_plan,
)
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
from lucid.observability import EventBus, InMemoryAuditStore, RunEventRecorder
from lucid.schemas import (
    DAGRunStatus,
    EventType,
    FailurePolicy,
    NodeStatus,
    PlanNode,
    RiskLevel,
    TaskPlan,
)
from lucid.service import InMemorySessionStore, MemoryService
from lucid.skills import SkillRegistry


def _make_mock_descriptors() -> list[ToolDescriptor]:
    async def _stub(**kwargs: Any) -> str:
        return f"ok:{kwargs}"

    items = [
        ("builtin", None, "get_current_time", "get_current_time", RiskLevel.READ_ONLY),
        ("builtin", None, "query_facts", "query_facts", RiskLevel.READ_ONLY),
        ("builtin", None, "upsert_fact", "upsert_fact", RiskLevel.READ_ONLY),
        ("builtin", None, "delete_fact", "delete_fact", RiskLevel.READ_ONLY),
        ("builtin", None, "delegate_dag_plan", "delegate_dag_plan", RiskLevel.READ_ONLY),
        ("builtin", None, "read_artifact", "read_artifact", RiskLevel.READ_ONLY),
        ("skill", None, "load_skill", "load_skill", RiskLevel.READ_ONLY),
        ("mcp", "codex", "codex_review_git_diff", "mcp__codex__codex_review_git_diff", RiskLevel.READ_ONLY),
        ("mcp", "web_search", "web_search", "mcp__web_search__web_search", RiskLevel.READ_ONLY),
        ("mcp", "email", "create_email_draft", "mcp__email__create_email_draft", RiskLevel.READ_ONLY),
        ("mcp", "email", "send_email", "mcp__email__send_email", RiskLevel.EXTERNAL_SIDE_EFFECT),
    ]
    out: list[ToolDescriptor] = []
    for source, server, raw_name, name, risk in items:
        out.append(
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_stub, name=name, description=f"mock {name}"),
                source=source,  # type: ignore[arg-type]
                server_name=server,
                raw_name=raw_name,
                risk_level=risk,
            )
        )
    return out


def test_planner_static_validation_blocks_cycles_depth_and_invalid_deps() -> None:
    # 1. 合法菱形 DAG：n1, n2 并行 → n3 汇总（深度 = 2）
    diamond = TaskPlan(
        goal="并行审查与调研后汇总",
        nodes=[
            PlanNode(node_id="n1", title="代码审查", goal="审查代码", depends_on=[]),
            PlanNode(node_id="n2", title="联网调研", goal="搜资料", depends_on=[]),
            PlanNode(node_id="n3", title="综合汇总", goal="汇总报告", depends_on=["n1", "n2"]),
        ],
    )
    topo, depth = validate_task_plan(diamond, max_nodes=8, max_depth=4)
    assert len(topo) == 3
    assert topo[-1] == "n3"
    assert depth == 2

    # 2. 循环依赖必须拦截
    cyclic = TaskPlan(
        goal="环测试",
        nodes=[
            PlanNode(node_id="a", title="A", goal="A", depends_on=["b"]),
            PlanNode(node_id="b", title="B", goal="B", depends_on=["c"]),
            PlanNode(node_id="c", title="C", goal="C", depends_on=["a"]),
        ],
    )
    with pytest.raises(PlanValidationError, match="循环依赖"):
        validate_task_plan(cyclic)

    # 3. 超过最大拓扑深度必须拦截
    deep = TaskPlan(
        goal="过深链条",
        nodes=[
            PlanNode(node_id="n1", title="1", goal="1", depends_on=[]),
            PlanNode(node_id="n2", title="2", goal="2", depends_on=["n1"]),
            PlanNode(node_id="n3", title="3", goal="3", depends_on=["n2"]),
            PlanNode(node_id="n4", title="4", goal="4", depends_on=["n3"]),
        ],
    )
    with pytest.raises(PlanValidationError, match="深度"):
        validate_task_plan(deep, max_depth=3)

    # 4. 引用不存在的前置节点必须拦截
    bad_dep = TaskPlan(
        goal="非法依赖",
        nodes=[PlanNode(node_id="n1", title="1", goal="1", depends_on=["ghost"])],
    )
    with pytest.raises(PlanValidationError, match="不存在的前置依赖"):
        validate_task_plan(bad_dep)


def test_subagent_scoped_tools_enforces_least_privilege_and_readonly_memory(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    skill_reg = SkillRegistry(paths, seed_defaults=True)
    skill_reg.startup()
    all_descs = _make_mock_descriptors()

    # 1. 规划期能力目录只包含极简摘要，严禁暴露写记忆与递归工具
    catalog, avail_skills, avail_scopes = build_capability_catalog(all_descs, skill_registry=skill_reg)
    assert "daily-code-review" in avail_skills
    assert "codex" in avail_scopes
    assert "upsert_fact" not in catalog
    assert "delegate_dag_plan" not in catalog

    # 2. 审查节点显式指定 tool_scopes=["codex"]，即使 daily-code-review 推荐了 email，也绝不能拿到 email 与写记忆工具
    review_node = PlanNode(
        node_id="n1_review",
        title="只读代码审查",
        goal="审查本地改动",
        skills=["daily-code-review"],
        tool_scopes=["codex"],
    )
    scoped_review = assemble_scoped_tools(review_node, all_descs, skill_registry=skill_reg)
    names_review = {d.name for d in scoped_review}
    assert "mcp__codex__codex_review_git_diff" in names_review
    assert "query_facts" in names_review
    assert "read_artifact" in names_review
    assert "mcp__email__send_email" not in names_review
    assert "mcp__email__create_email_draft" not in names_review
    assert "upsert_fact" not in names_review
    assert "delete_fact" not in names_review
    assert "delegate_dag_plan" not in names_review
    # 已显式预装 Skill，不再给 load_skill
    assert "load_skill" not in names_review

    # 3. 仅指定 skills=["web-research"] 且 tool_scopes 为空时，自动回退继承 web_search
    research_node = PlanNode(
        node_id="n2_research",
        title="联网调研",
        goal="查文档",
        skills=["web-research"],
        tool_scopes=[],
    )
    names_research = {d.name for d in assemble_scoped_tools(research_node, all_descs, skill_registry=skill_reg)}
    assert "mcp__web_search__web_search" in names_research
    assert "mcp__codex__codex_review_git_diff" not in names_research
    assert "mcp__email__send_email" not in names_research

    # 4. 未预装任何 Skill 时，保留 load_skill 按需懒加载且不开放任何 MCP
    free_node = PlanNode(node_id="n3_synth", title="汇总", goal="汇总结果", skills=[], tool_scopes=[])
    names_free = {d.name for d in assemble_scoped_tools(free_node, all_descs, skill_registry=skill_reg)}
    assert "load_skill" in names_free
    assert not any(n.startswith("mcp__") for n in names_free)


@pytest.mark.asyncio
async def test_dag_concurrent_execution_multi_skill_preloading_and_artifact_passing(tmp_path: Path) -> None:
    """验证菱形 DAG 真正并发执行（耗时 < 串行之和）、多 Skill 预装事件、大产出 Artifact 传递与全链路追踪。"""
    paths = WorkspacePaths(root=tmp_path / "ws_dag")
    paths.ensure_dirs()
    skill_reg = SkillRegistry(paths, seed_defaults=True)
    skill_reg.startup()

    store = InMemoryMemoryStore()
    art_store = InMemoryArtifactStore(paths)
    embed = NullEmbeddingClient()
    mem_svc = MemoryService(
        profile_store=ProfileStore(paths),
        memory_store=store,
        artifact_store=art_store,
        embedding_client=embed,
        recall_engine=MemoryRecallEngine(memory_store=store, embedding_client=embed),
        consolidator=MemoryConsolidator(memory_store=store, embedding_client=embed),
    )

    async def slow_codex() -> str:
        await asyncio.sleep(0.16)
        return "CODEX_FINDING: " + ("正常代码检查通过\n" * 60) + "发现 1 处并发锁风险"

    async def slow_search() -> str:
        await asyncio.sleep(0.16)
        return "SEARCH_FINDING: FastAPI 0.115 移除了旧依赖行为"

    descriptors = [
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=slow_codex, name="mcp__codex__review", description="审查"),
            source="mcp",
            server_name="codex",
            raw_name="review",
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=slow_search, name="mcp__web_search__search", description="搜索"),
            source="mcp",
            server_name="web_search",
            raw_name="search",
        ),
    ]

    class _RoleAwareSubagentLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "role-aware-dag-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_RoleAwareSubagentLLM":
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
            sys_text = str(messages[0].content)
            user_text = str(messages[1].content)
            if isinstance(messages[-1], ToolMessage):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=f"节点完成摘要：{str(messages[-1].content)[:220]} <!-- FLAGS: {{\"high_risk_count\": 1}} -->"
                            )
                        )
                    ]
                )
            if "`n1_review`" in sys_text:
                assert "每日代码审查 SOP" in sys_text  # 验证 Skill 已显式预装
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "c_rev", "name": "mcp__codex__review", "args": {}}],
                            )
                        )
                    ]
                )
            if "`n2_search`" in sys_text:
                assert "联网深度调研 SOP" in sys_text
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "c_sea", "name": "mcp__web_search__search", "args": {}}],
                            )
                        )
                    ]
                )
            # 汇总节点 n3：应接收到 n1 与 n2 的上游黑板输出
            assert "n1_review" in user_text and "n2_search" in user_text
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="最终综合报告：已合并审查与调研结果。"))])

    audit_store = InMemoryAuditStore()
    event_bus = EventBus()
    dag_store = InMemoryDAGRunStore()
    fake_llm = _RoleAwareSubagentLLM()

    planner = DAGPlanner(llm_resolver=lambda: fake_llm)
    runner = SubagentRunner(
        llm_resolver=lambda: fake_llm,
        tools_provider=lambda: descriptors,
        event_bus=event_bus,
        audit_store=audit_store,
        skill_registry=skill_reg,
        memory_service=mem_svc,
        model_name="fake-dag",
        artifact_offload_chars=300,
    )
    orch = DAGOrchestrator(
        planner=planner,
        subagent_runner=runner,
        dag_store=dag_store,
        tools_provider=lambda: descriptors,
        skill_registry=skill_reg,
        max_concurrency=3,
    )

    plan = TaskPlan(
        goal="并行代码审查与文档调研并汇总",
        rationale="两个只读重活并行，完成后统一汇总",
        nodes=[
            PlanNode(
                node_id="n1_review",
                title="代码审查",
                goal="审查改动",
                skills=["daily-code-review"],
                tool_scopes=["codex"],
            ),
            PlanNode(
                node_id="n2_search",
                title="文档调研",
                goal="调研版本更新",
                skills=["web-research"],
                tool_scopes=["web_search"],
            ),
            PlanNode(
                node_id="n3_synth",
                title="综合汇总",
                goal="汇总全部发现",
                depends_on=["n1_review", "n2_search"],
            ),
        ],
    )

    recorder = RunEventRecorder(session_id="s_dag", run_id="run_root", event_bus=event_bus, audit_store=audit_store)
    t0 = time.perf_counter()
    rec = await orch.plan_and_execute(
        goal=plan.goal,
        session_id="s_dag",
        run_id="run_root",
        recorder=recorder,
        predefined_plan=plan,
    )
    elapsed = time.perf_counter() - t0

    assert rec.status == DAGRunStatus.SUCCEEDED
    # n1 与 n2 各 0.16s，并行执行总耗时应显著低于串行 0.32s
    assert elapsed < 0.29
    assert rec.nodes["n1_review"].flags.get("high_risk_count") == 1
    assert "最终综合报告" in rec.nodes["n3_synth"].summary

    # 验证透明事件链路：存在 parent_run_id == run_root 且带 node_id 的子节点事件
    all_events = await audit_store.list_by_session("s_dag")
    skill_evs = [e for e in all_events if e.event_type == EventType.SKILL_LOADED]
    assert {e.node_id for e in skill_evs} == {"n1_review", "n2_search"}
    assert all(e.parent_run_id == "run_root" for e in skill_evs)

    # 验证超长工具输出在子节点内同样触发了 L0 Artifact 归档
    tool_res_evs = [e for e in all_events if e.event_type == EventType.TOOL_RESULT and e.node_id == "n1_review"]
    assert tool_res_evs and tool_res_evs[0].payload.get("offloaded") is True


@pytest.mark.asyncio
async def test_dag_conditional_skip_and_bounded_local_replan() -> None:
    """验证条件跳过表达式安全求值，以及节点失败后仅重排未执行分支、绝不重跑已成功节点。"""
    # 1. 条件表达式测试
    bb = {"n1": {"flags": {"high_risk_count": 0, "skip_notify": True}}}
    assert evaluate_skip_condition("n1.high_risk_count==0", bb) is True
    assert evaluate_skip_condition("n1.high_risk_count>0", bb) is False
    assert evaluate_skip_condition("n1.skip_notify==true", bb) is True
    assert evaluate_skip_condition("__import__('os').system('x')", bb) is False

    # 2. 条件跳过端到端测试：n1 输出 high_risk_count=0 → n2 自动跳过
    execution_log: list[str] = []

    class _SkipAndReplanLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "skip-replan-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_SkipAndReplanLLM":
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
            sys_text = str(messages[0].content)
            if "Local Replanner" in sys_text:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=json.dumps(
                                    {
                                        "rationale": "n1_fail 不可用，改用兜底节点 n1_backup 继续完成汇总",
                                        "nodes": [
                                            {
                                                "node_id": "n1_backup",
                                                "title": "兜底分析节点",
                                                "goal": "基于 n0 已固化结果继续分析",
                                                "depends_on": ["n0_ok"],
                                            }
                                        ],
                                    },
                                    ensure_ascii=False,
                                )
                            )
                        )
                    ]
                )

            if "`n_clean`" in sys_text:
                execution_log.append("n_clean")
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content='本次未发现高危缺陷。 <!-- FLAGS: {"high_risk_count": 0} -->'
                            )
                        )
                    ]
                )
            if "`n_alert`" in sys_text:
                execution_log.append("n_alert")
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="发送告警"))])
            if "`n0_ok`" in sys_text:
                execution_log.append("n0_ok")
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="n0 基础数据采集完成"))])
            if "`n1_fail`" in sys_text:
                execution_log.append("n1_fail")
                raise RuntimeError("模拟外部服务临时不可用")
            if "`n1_backup`" in sys_text:
                execution_log.append("n1_backup")
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="兜底节点执行成功"))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    fake_llm = _SkipAndReplanLLM()
    audit_store = InMemoryAuditStore()
    event_bus = EventBus()
    dag_store = InMemoryDAGRunStore()
    orch = DAGOrchestrator(
        planner=DAGPlanner(llm_resolver=lambda: fake_llm),
        subagent_runner=SubagentRunner(
            llm_resolver=lambda: fake_llm,
            tools_provider=lambda: [],
            event_bus=event_bus,
            audit_store=audit_store,
        ),
        dag_store=dag_store,
        tools_provider=lambda: [],
        max_replans=2,
    )

    # 验证条件跳过
    skip_plan = TaskPlan(
        goal="无高危则跳过告警",
        nodes=[
            PlanNode(node_id="n_clean", title="检查", goal="检查风险"),
            PlanNode(
                node_id="n_alert",
                title="发告警邮件",
                goal="发邮件",
                depends_on=["n_clean"],
                skip_if_upstream_flag="n_clean.high_risk_count==0",
            ),
        ],
    )
    r_skip = await orch.plan_and_execute(goal=skip_plan.goal, session_id="s1", run_id="r1", predefined_plan=skip_plan)
    assert r_skip.status == DAGRunStatus.SUCCEEDED
    assert r_skip.nodes["n_alert"].status == NodeStatus.SKIPPED
    assert "n_alert" not in execution_log

    # 验证故障后局部 Replan（n0_ok 绝不重跑，n1_fail 替换为 n1_backup 成功执行）
    replan_plan = TaskPlan(
        goal="局部 Replan 验证",
        nodes=[
            PlanNode(node_id="n0_ok", title="采集", goal="基础采集"),
            PlanNode(
                node_id="n1_fail",
                title="脆弱节点",
                goal="故意失败",
                depends_on=["n0_ok"],
                on_failure=FailurePolicy.REPLAN,
                max_retries=0,
            ),
            PlanNode(node_id="n2_old", title="旧汇总", goal="将被替换", depends_on=["n1_fail"]),
        ],
    )
    rec = RunEventRecorder(session_id="s2", run_id="r2", event_bus=event_bus, audit_store=audit_store)
    r_rep = await orch.plan_and_execute(
        goal=replan_plan.goal,
        session_id="s2",
        run_id="r2",
        recorder=rec,
        predefined_plan=replan_plan,
    )
    assert r_rep.replan_count == 1
    assert execution_log.count("n0_ok") == 1  # 已成功节点绝对不重跑
    assert r_rep.nodes["n1_backup"].status == NodeStatus.SUCCEEDED
    assert r_rep.nodes["n2_old"].status == NodeStatus.SKIPPED
    assert any(e.event_type == EventType.DAG_REPLANNED for e in rec.events)


def test_supervisor_self_escalation_explicit_dag_and_rest_api(tmp_path: Path) -> None:
    """端到端 API 验证：execution_mode='dag' 直通、auto 主管家自升维、direct 隐藏编排工具及 /api/dags 回放接口。"""
    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_api",
        log_level="WARNING",
        llm_model="fake-p4a",
        memory_auto_consolidate=False,
    )

    seen_tools_in_direct: list[str] = []

    class _SupervisorAndDagLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "sup-dag-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_SupervisorAndDagLLM":
            self._last_bound = [getattr(t, "name", str(t)) for t in tools]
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
            sys_text = str(messages[0].content)
            last_text = str(messages[-1].content)
            if "动态任务规划器" in sys_text:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=json.dumps(
                                    {
                                        "rationale": "拆分为两个并行子节点并汇总",
                                        "nodes": [
                                            {"node_id": "n1_a", "title": "分支A", "goal": "执行A", "depends_on": []},
                                            {"node_id": "n2_b", "title": "分支B", "goal": "执行B", "depends_on": []},
                                            {
                                                "node_id": "n3_agg",
                                                "title": "汇总",
                                                "goal": "合并AB",
                                                "depends_on": ["n1_a", "n2_b"],
                                            },
                                        ],
                                    },
                                    ensure_ascii=False,
                                )
                            )
                        )
                    ]
                )
            if "专职子 Agent" in sys_text:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="子任务执行完毕"))])
            if isinstance(messages[-1], ToolMessage):
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=f"主管家整合 DAG 结论完成：{last_text[:80]}"))]
                )
            if "直连测试" in last_text:
                seen_tools_in_direct.extend(getattr(self, "_last_bound", []))
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="已走单 Agent 快速路径"))])
            if "请自升维编排" in last_text:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "call_dag_1",
                                        "name": "delegate_dag_plan",
                                        "args": {"goal": "并行处理 A 和 B 再汇总"},
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="主管家已完成最终汇总回复。"))])

    from conftest import FakeDbManager

    fake_llm = _SupervisorAndDagLLM()
    deps = RuntimeDependencies(
        db_manager=FakeDbManager(),
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        message_store=InMemoryMessageStore(),
        memory_store=InMemoryMemoryStore(),
        dag_store=InMemoryDAGRunStore(),
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        planner_llm_resolver=lambda: fake_llm,
        enable_mcp=False,
        enable_skills=True,
        enable_dag=True,
    )

    with TestClient(create_app(settings=settings, deps=deps)) as client:
        # 1. Planner 预览接口（不执行只校验）
        prev = client.post("/api/dags/plan-preview", json={"goal": "并行分析并汇总"})
        assert prev.status_code == 200
        prev_data = prev.json()["data"]
        assert prev_data["topo_order"][-1] == "n3_agg"
        assert prev_data["max_depth"] == 2

        sid = client.post("/api/sessions", json={"title": "DAG API 联调"}).json()["data"]["session_id"]

        # 2. execution_mode="direct" 必须隐藏 delegate_dag_plan
        r_direct = client.post(
            f"/api/sessions/{sid}/chat",
            json={"content": "直连测试：快速回答", "execution_mode": "direct"},
        )
        assert r_direct.status_code == 200
        assert r_direct.json()["data"]["dag_run_id"] is None
        assert "delegate_dag_plan" not in seen_tools_in_direct

        # 3. execution_mode="dag" 直通动态 DAG 并落盘轨迹
        r_dag = client.post(
            f"/api/sessions/{sid}/chat",
            json={"content": "请同时审查并调研后给我总结", "execution_mode": "dag"},
        )
        assert r_dag.status_code == 200
        dag_body = r_dag.json()["data"]
        dag_id_1 = dag_body["dag_run_id"]
        assert dag_id_1 is not None and dag_id_1.startswith("dag_")
        ev_types = [e["event_type"] for e in dag_body["events"]]
        assert "dag_plan_created" in ev_types
        assert ev_types.count("dag_node_started") == 3
        assert ev_types.count("dag_node_completed") == 3

        # 4. execution_mode="auto" 主管家自升维触发 DAG
        r_auto = client.post(
            f"/api/sessions/{sid}/chat",
            json={"content": "请自升维编排一个多阶段任务", "execution_mode": "auto"},
        )
        assert r_auto.status_code == 200
        auto_body = r_auto.json()["data"]
        dag_id_2 = auto_body["dag_run_id"]
        assert dag_id_2 is not None and dag_id_2 != dag_id_1
        assert "主管家整合 DAG 结论完成" in auto_body["reply"]

        # 5. GET /api/dags 与 GET /api/dags/{dag_run_id} 轨迹回放
        listed = client.get("/api/dags", params={"session_id": sid}).json()["data"]
        assert len(listed) == 2
        detail = client.get(f"/api/dags/{dag_id_1}").json()["data"]
        assert detail["status"] == "succeeded"
        assert detail["nodes"]["n3_agg"]["status"] == "succeeded"
