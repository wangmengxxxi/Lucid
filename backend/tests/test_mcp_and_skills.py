"""Phase 2 单元测试与真实 stdio MCP 集成测试：安全隔离、熔断、Skill 懒加载、ToolRouter、并发执行与指标报表。"""

import asyncio
from pathlib import Path
import time
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
import pytest

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import PromptBuilder, ToolRouter, build_agent_graph
from lucid.main import RuntimeDependencies, create_app
from lucid.mcp import MCPManager, ToolDescriptor, build_scrubbed_env
from lucid.observability import EventBus, InMemoryAuditStore, RunEventRecorder
from lucid.schemas import MCPServerConfig, MCPTransport, RiskLevel
from lucid.service import InMemorySessionStore
from lucid.skills import SkillRegistry


def test_env_scrubbing_never_leaks_host_secrets(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    cfg = MCPServerConfig(
        name="email",
        transport=MCPTransport.STDIO,
        command="${PYTHON}",
        args=["dummy.py"],
        env={"SMTP_USER": "${LUCID_SMTP_USER}"},
    )
    fake_host_env = {
        "PATH": "/usr/bin",
        "LUCID_LLM_API_KEY": "sk-top-secret-must-not-leak",
        "LUCID_DATABASE_URL": "postgresql://postgres:secret@db.example.local:5432/lucid",
        "LUCID_SMTP_USER": "me@example.com",
    }

    scrubbed, declared_keys = build_scrubbed_env(cfg, paths=paths, host_env=fake_host_env)

    assert declared_keys == ["SMTP_USER"]
    assert scrubbed["SMTP_USER"] == "me@example.com"
    assert "LUCID_LLM_API_KEY" not in scrubbed
    assert "LUCID_DATABASE_URL" not in scrubbed


def test_tool_router_pins_skill_tools_and_respects_budget() -> None:
    async def _noop(x: str = "") -> str:
        return x

    descriptors: list[ToolDescriptor] = [
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=_noop, name="get_current_time", description="获取时间"),
            source="builtin",
            raw_name="get_current_time",
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=_noop, name="load_skill", description="加载技能"),
            source="skill",
            raw_name="load_skill",
        ),
    ]
    for i in range(18):
        name = f"mcp__svc{i}__tool_{i}"
        desc = "无关工具"
        server = f"svc{i}"
        if i == 7:
            name = "mcp__codex__codex_review_git_diff"
            desc = "对代码仓库执行只读代码审查"
            server = "codex"
        elif i == 12:
            name = "mcp__email__create_email_draft"
            desc = "创建个人邮件草稿"
            server = "email"
        descriptors.append(
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name=name, description=desc),
                source="mcp",
                server_name=server,
                raw_name=name.split("__")[-1],
                tags=[server, desc],
            )
        )

    router = ToolRouter(max_tools=8)
    decision = router.route(
        descriptors,
        query="请帮我审查代码并看看 diff 问题",
        pinned_hints=["email"],
    )

    assert decision.strategy == "top_k_routed"
    assert decision.total_available == 20
    assert len(decision.selected) == 8
    assert "get_current_time" in decision.selected_names
    assert "load_skill" in decision.selected_names
    assert "mcp__email__create_email_draft" in decision.selected_names
    assert "mcp__codex__codex_review_git_diff" in decision.selected_names


@pytest.mark.asyncio
async def test_parallel_tool_calls_execute_concurrently(tmp_path: Path) -> None:
    """验证单轮多个 tool_calls 使用 asyncio.gather 并发执行，总耗时明显小于串行之和。"""

    async def slow_tool_a() -> str:
        await asyncio.sleep(0.15)
        return "result_a"

    async def slow_tool_b() -> str:
        await asyncio.sleep(0.15)
        return "result_b"

    class _ParallelFakeLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "parallel-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_ParallelFakeLLM":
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
            if isinstance(messages[-1], ToolMessage):
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="并行汇总完成"))])
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {"id": "c1", "name": "slow_a", "args": {}},
                                {"id": "c2", "name": "slow_b", "args": {}},
                            ],
                        )
                    )
                ]
            )

    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    tools = [
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=slow_tool_a, name="slow_a", description="A"),
            source="mcp",
            server_name="demo",
            raw_name="slow_a",
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=slow_tool_b, name="slow_b", description="B"),
            source="mcp",
            server_name="demo",
            raw_name="slow_b",
        ),
    ]
    fake = _ParallelFakeLLM()
    graph = build_agent_graph(
        llm_resolver=lambda: fake,
        tools=tools,
        prompt_builder=PromptBuilder(paths),
        checkpointer=MemorySaver(),
        model_name="fake",
    )
    audit_store = InMemoryAuditStore()
    recorder = RunEventRecorder(
        session_id="s1",
        run_id="r1",
        event_bus=EventBus(),
        audit_store=audit_store,
    )

    t0 = time.perf_counter()
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="同时跑 A 和 B")]},
        config={"configurable": {"thread_id": "s1", "recorder": recorder, "pinned_tools": set()}},
    )
    elapsed = time.perf_counter() - t0

    assert "并行汇总完成" in str(res["messages"][-1].content)
    # 两个各 0.15s 的任务并发应在 0.27s 内完成（串行会 >= 0.30s）
    assert elapsed < 0.28

    metrics = await audit_store.get_tool_metrics()
    assert metrics.total_tool_calls == 2
    assert metrics.overall_success_rate == 1.0


def test_real_mcp_servers_fault_isolation_skills_and_metrics_api(tmp_path: Path) -> None:
    """真实拉起 email + antigravity 两个本地 FastMCP 子进程 + 一个故意失败的坏服务，验证故障隔离、工具调用与 API 管理。"""
    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "workspace",
        log_level="WARNING",
        llm_model="fake-phase2",
    )
    paths = WorkspacePaths(root=settings.workspace_dir)
    paths.ensure_dirs()

    # 预先写入 2 个真实本地 FastMCP + 1 个故意不存在命令的坏服务验证故障隔离
    from lucid.mcp import MCPConfigLoader

    MCPConfigLoader(paths).save_configs(
        [
            MCPServerConfig(
                name="email",
                enabled=True,
                description="个人邮件草稿服务",
                transport=MCPTransport.STDIO,
                command="${PYTHON}",
                args=["${BACKEND_DIR}/mcp_servers/email_mcp.py"],
                env={"EMAIL_DRAFTS_DIR": "${WORKSPACE_DIR}/drafts"},
                risk_default=RiskLevel.READ_ONLY,
                tool_risks={"send_email": RiskLevel.EXTERNAL_SIDE_EFFECT},
            ),
            MCPServerConfig(
                name="antigravity",
                enabled=True,
                description="Antigravity IDE 联动服务",
                transport=MCPTransport.STDIO,
                command="${PYTHON}",
                args=["${BACKEND_DIR}/mcp_servers/antigravity_mcp.py"],
                env={"ATG_ALLOWED_ROOTS": "${WORKSPACE_DIR}"},
            ),
            MCPServerConfig(
                name="claude_code",
                enabled=True,
                description="Claude Code CLI 只读分析服务",
                transport=MCPTransport.STDIO,
                command="${PYTHON}",
                args=["${BACKEND_DIR}/mcp_servers/claude_code_mcp.py"],
                env={"CLAUDE_ALLOWED_ROOTS": "${WORKSPACE_DIR}"},
            ),
            MCPServerConfig(
                name="broken_server",
                enabled=True,
                description="故障隔离测试服务",
                transport=MCPTransport.STDIO,
                command="definitely_nonexistent_binary_xyz_123",
                args=[],
                timeout_sec=5,
            ),
        ]
    )

    class _SkillAndMcpLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "skill-mcp-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_SkillAndMcpLLM":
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
                                tool_calls=[
                                    {"id": "t1", "name": "load_skill", "args": {"skill_name": "daily-code-review"}}
                                ],
                            )
                        )
                    ]
                )
            if len(tool_msgs) == 1:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "t2",
                                        "name": "mcp__email__create_email_draft",
                                        "args": {
                                            "to": "wang@example.com",
                                            "subject": "代码审查报告",
                                            "body": "发现 0 处高危问题。",
                                        },
                                    },
                                    {
                                        "id": "t3",
                                        "name": "mcp__antigravity__atg_status",
                                        "args": {},
                                    },
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="已按审查 SOP 起草邮件并确认 ATG 状态。"))]
            )

    fake_llm = _SkillAndMcpLLM()
    deps = RuntimeDependencies(
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        mcp_manager=MCPManager(paths, seed_defaults=False),
        skill_registry=SkillRegistry(paths, seed_defaults=True),
        enable_mcp=True,
        enable_skills=True,
    )

    with TestClient(create_app(settings=settings, deps=deps)) as client:
        # 1. 验证故障隔离：email 与 antigravity 均 connected，broken_server 独立 failed
        servers = client.get("/api/mcp/servers").json()["data"]
        by_name = {s["name"]: s for s in servers}
        assert by_name["email"]["status"] == "connected"
        assert by_name["email"]["env_keys_passed"] == ["EMAIL_DRAFTS_DIR"]
        assert by_name["antigravity"]["status"] == "connected"
        assert by_name["claude_code"]["status"] == "connected"
        assert by_name["broken_server"]["status"] == "failed"

        # 2. 验证 Skill 列表与详情 API
        skills = client.get("/api/skills").json()["data"]
        assert any(s["name"] == "daily-code-review" for s in skills)
        detail = client.get("/api/skills/daily-code-review").json()["data"]
        assert "三段式" in detail["content"]

        # 3. 发起对话：触发 load_skill → 并发调用真实 email MCP + antigravity MCP
        sid = client.post("/api/sessions", json={"title": "Phase 2 集成测试"}).json()["data"]["session_id"]
        chat_res = client.post(f"/api/sessions/{sid}/chat", json={"content": "请按规范审查并生成邮件草稿"}).json()["data"]
        assert "起草邮件" in chat_res["reply"]

        ev_types = [e["event_type"] for e in chat_res["events"]]
        assert "tool_routed" in ev_types
        assert "skill_loaded" in ev_types
        assert ev_types.count("tool_result") == 3

        # 校验本地草稿确实落盘
        assert list(paths.drafts_dir.glob("draft_*.json"))

        # 4. 校验工具成功率观测指标 API
        metrics = client.get("/api/metrics/tools").json()["data"]
        assert metrics["total_tool_calls"] == 3
        assert metrics["overall_success_rate"] == 1.0

        # 5. 验证热停用单个 MCP 服务
        toggled = client.patch("/api/mcp/servers/email/toggle", json={"enabled": False}).json()["data"]
        assert toggled["status"] == "disabled"
        assert toggled["tool_count"] == 0
