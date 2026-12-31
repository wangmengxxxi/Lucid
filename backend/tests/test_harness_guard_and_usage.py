"""Agent Harness 有界主循环护栏（max_steps / doom_loop / consecutive_errors / token_budget）与真实 Token 指标单元测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel
import pytest

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import (
    AgentLoopGuard,
    PromptBuilder,
    SubagentRunner,
    build_agent_graph,
    estimate_cost_usd,
    extract_llm_usage,
)
from lucid.main import RuntimeDependencies, create_app
from lucid.mcp import ToolDescriptor
from lucid.observability import EventBus, InMemoryAuditStore, RunEventRecorder
from lucid.schemas import PlanNode, RiskLevel, SubagentTask
from lucid.service import InMemorySessionStore


def test_extract_llm_usage_supports_langchain_and_deepseek_native_fields() -> None:
    msg_lc = AIMessage(
        content="hi",
        usage_metadata={
            "input_tokens": 1200,
            "output_tokens": 300,
            "total_tokens": 1500,
            "input_token_details": {"cache_read": 800},
        },
    )
    u1 = extract_llm_usage(msg_lc, model_name="deepseek-chat", duration_ms=420)
    assert (u1.input_tokens, u1.output_tokens, u1.total_tokens, u1.cached_tokens) == (1200, 300, 1500, 800)
    assert u1.is_estimated is False
    assert u1.estimated_cost_usd is not None and u1.estimated_cost_usd > 0

    msg_ds = AIMessage(
        content="ok",
        response_metadata={
            "token_usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "total_tokens": 1200,
                "prompt_cache_hit_tokens": 600,
            }
        },
    )
    u2 = extract_llm_usage(msg_ds, model_name="deepseek-chat", duration_ms=250)
    assert (u2.input_tokens, u2.output_tokens, u2.total_tokens, u2.cached_tokens) == (1000, 200, 1200, 600)
    assert u2.is_estimated is False

    # 无上游 usage 时自动回退到估算值并标记 is_estimated=True
    u3 = extract_llm_usage(
        AIMessage(content="fallback"),
        model_name="unknown-local-model",
        fallback_input_tokens=100,
        fallback_output_tokens=20,
    )
    assert u3.total_tokens == 120
    assert u3.is_estimated is True
    assert u3.estimated_cost_usd is None
    assert estimate_cost_usd("unknown-model", input_tokens=500, output_tokens=100) is None


class _QueryArg(BaseModel):
    q: str = ""


@pytest.mark.asyncio
async def test_graph_max_steps_graceful_convergence(tmp_path: Path) -> None:
    """当模型持续调用不同参数工具超过 max_steps 时，主循环不崩溃，自动剥离工具进入优雅收敛。"""
    call_counter = {"n": 0}
    seen_bound_tools: list[int] = []

    async def _step_tool(q: str = "") -> str:
        return f"step_data:{q}"

    class _EndlessStepLLM(BaseChatModel):
        bound_count: int = 0

        @property
        def _llm_type(self) -> str:
            return "endless-step-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_EndlessStepLLM":
            return _EndlessStepLLM(bound_count=len(tools or []))

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            seen_bound_tools.append(self.bound_count)
            call_counter["n"] += 1
            if self.bound_count == 0:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="已达到最大步数上限，基于前 3 步证据总结完毕。",
                                usage_metadata={"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
                            )
                        )
                    ]
                )
            idx = call_counter["n"]
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[{"id": f"tc_{idx}", "name": "step_tool", "args": {"q": f"p{idx}"}}],
                            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                        )
                    )
                ]
            )

    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    audit_store = InMemoryAuditStore()
    recorder = RunEventRecorder(session_id="s_step", run_id="r_step", event_bus=EventBus(), audit_store=audit_store)
    desc = ToolDescriptor(
        tool=StructuredTool.from_function(coroutine=_step_tool, name="step_tool", description="单步查询", args_schema=_QueryArg),
        source="builtin",
        raw_name="step_tool",
        risk_level=RiskLevel.READ_ONLY,
    )
    graph = build_agent_graph(
        llm_resolver=lambda: _EndlessStepLLM(),
        tools=[desc],
        prompt_builder=PromptBuilder(paths),
        checkpointer=MemorySaver(),
        model_name="deepseek-chat",
        max_steps=3,
    )
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="持续探索")]},
        config={"configurable": {"thread_id": "s_step", "run_id": "r_step", "recorder": recorder}, "recursion_limit": 20},
    )
    final_msg = res["messages"][-1]
    assert "总结完毕" in str(final_msg.content)
    assert seen_bound_tools == [1, 1, 1, 0]  # 第 4 步自动剥离全部工具

    guards = [e for e in recorder.events if e.payload.get("action") == "harness_guard_triggered"]
    assert len(guards) == 1
    assert guards[0].payload["guard"] == "max_steps"

    metrics = await audit_store.get_harness_metrics()
    assert metrics.total_llm_calls == 4
    assert metrics.total_tokens == 120 * 3 + 140
    assert metrics.guard_triggers_by_type.get("max_steps") == 1


@pytest.mark.asyncio
async def test_graph_doom_loop_recovery_and_escalation(tmp_path: Path) -> None:
    """验证同参死循环首次拦截后模型可纠偏恢复，以及顽固重试时二次升级强制收敛。"""
    tool_exec_count = {"n": 0}

    async def _probe_tool(q: str = "") -> str:
        tool_exec_count["n"] += 1
        return f"probe:{q}"

    class _StubbornLoopLLM(BaseChatModel):
        bound_count: int = 0

        @property
        def _llm_type(self) -> str:
            return "stubborn-loop-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_StubbornLoopLLM":
            return _StubbornLoopLLM(bound_count=len(tools or []))

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            if self.bound_count == 0:
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content="触发死循环熔断，现直接汇总回答。"))]
                )
            # 顽固重复调用完全相同的参数
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[{"id": f"tc_{len(messages)}", "name": "probe_tool", "args": {"q": "same"}}],
                        )
                    )
                ]
            )

    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    audit_store = InMemoryAuditStore()
    recorder = RunEventRecorder(session_id="s_loop", run_id="r_loop", event_bus=EventBus(), audit_store=audit_store)
    desc = ToolDescriptor(
        tool=StructuredTool.from_function(coroutine=_probe_tool, name="probe_tool", description="探查", args_schema=_QueryArg),
        source="builtin",
        raw_name="probe_tool",
        risk_level=RiskLevel.READ_ONLY,
    )
    graph = build_agent_graph(
        llm_resolver=lambda: _StubbornLoopLLM(),
        tools=[desc],
        prompt_builder=PromptBuilder(paths),
        checkpointer=MemorySaver(),
        model_name="deepseek-chat",
        max_steps=12,
        max_repeat_tool_calls=3,
    )
    res = await graph.ainvoke(
        {"messages": [HumanMessage(content="测试死循环")]},
        config={"configurable": {"thread_id": "s_loop", "run_id": "r_loop", "recorder": recorder}, "recursion_limit": 30},
    )
    assert "死循环熔断" in str(res["messages"][-1].content)
    # 真正执行只放行了前 2 次，第 3、4 次均被 Doom-Loop 拦截未打到真实工具！
    assert tool_exec_count["n"] == 2
    guard_events = [e for e in recorder.events if e.payload.get("guard") == "doom_loop"]
    assert len(guard_events) >= 2


@pytest.mark.asyncio
async def test_graph_consecutive_errors_and_token_budget_guards(tmp_path: Path) -> None:
    """验证连续工具失败熔断与单轮真实 Token 预算上限熔断。"""

    async def _always_fail(q: str = "") -> str:
        raise RuntimeError(f"upstream down: {q}")

    class _RetryFailLLM(BaseChatModel):
        bound_count: int = 0
        seq: int = 0

        @property
        def _llm_type(self) -> str:
            return "retry-fail-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_RetryFailLLM":
            return _RetryFailLLM(bound_count=len(tools or []))

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            if self.bound_count == 0:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="服务连续报错，已停止重试并汇报。"))])
            idx = len(messages)
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[{"id": f"e_{idx}", "name": "flaky_tool", "args": {"q": f"try_{idx}"}}],
                            usage_metadata={"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
                        )
                    )
                ]
            )

    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    desc = ToolDescriptor(
        tool=StructuredTool.from_function(coroutine=_always_fail, name="flaky_tool", description="易错工具", args_schema=_QueryArg),
        source="builtin",
        raw_name="flaky_tool",
        risk_level=RiskLevel.READ_ONLY,
    )

    # 场景 A：连续 3 次报错熔断
    audit_err = InMemoryAuditStore()
    rec_err = RunEventRecorder(session_id="s_err", run_id="r_err", event_bus=EventBus(), audit_store=audit_err)
    graph_err = build_agent_graph(
        llm_resolver=lambda: _RetryFailLLM(),
        tools=[desc],
        prompt_builder=PromptBuilder(paths),
        checkpointer=MemorySaver(),
        model_name="deepseek-chat",
        max_steps=10,
        max_consecutive_tool_errors=3,
        max_run_tokens=100_000,
    )
    res_err = await graph_err.ainvoke(
        {"messages": [HumanMessage(content="测试连续报错")]},
        config={"configurable": {"thread_id": "s_err", "run_id": "r_err", "recorder": rec_err}},
    )
    assert "已停止重试" in str(res_err["messages"][-1].content)
    assert any(e.payload.get("guard") == "consecutive_errors" for e in rec_err.events)

    # 场景 B：累计 Token 超过 1000 自动预算熔断（2 步即达 1200 tok）
    audit_tok = InMemoryAuditStore()
    rec_tok = RunEventRecorder(session_id="s_tok", run_id="r_tok", event_bus=EventBus(), audit_store=audit_tok)
    graph_tok = build_agent_graph(
        llm_resolver=lambda: _RetryFailLLM(),
        tools=[desc],
        prompt_builder=PromptBuilder(paths),
        checkpointer=MemorySaver(),
        model_name="deepseek-chat",
        max_steps=10,
        max_consecutive_tool_errors=10,
        max_run_tokens=1000,
    )
    await graph_tok.ainvoke(
        {"messages": [HumanMessage(content="测试预算熔断")]},
        config={"configurable": {"thread_id": "s_tok", "run_id": "r_tok", "recorder": rec_tok}},
    )
    assert any(e.payload.get("guard") == "token_budget" for e in rec_tok.events)


def test_harness_metrics_api_aggregates_real_usage_and_guards(tmp_path: Path) -> None:
    """端到端校验 /api/metrics/harness 准确聚合真实 Token、Cache Hit、估算成本与护栏次数。"""

    class _UsageFakeLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "usage-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_UsageFakeLLM":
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
            if not any(isinstance(m, ToolMessage) for m in messages):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "c_calc", "name": "calculator", "args": {"expression": "12 * 12"}}],
                                usage_metadata={
                                    "input_tokens": 900,
                                    "output_tokens": 60,
                                    "total_tokens": 960,
                                    "input_token_details": {"cache_read": 450},
                                },
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="12 乘以 12 等于 144。",
                            usage_metadata={
                                "input_tokens": 1100,
                                "output_tokens": 40,
                                "total_tokens": 1140,
                                "input_token_details": {"cache_read": 900},
                            },
                        )
                    )
                ]
            )

    app = create_app(
        settings=AppSettings(
            _env_file=None,
            env="test",
            workspace_dir=tmp_path / "ws_metrics",
            llm_model="deepseek-chat",
            memory_auto_consolidate=False,
        ),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            llm_resolver=lambda: _UsageFakeLLM(),
            enable_mcp=False,
            enable_skills=False,
            enable_dag=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"title": "指标测试"}).json()["data"]["session_id"]
        chat = client.post(f"/api/sessions/{sid}/chat", json={"content": "算一下 12*12"}).json()["data"]
        assert "144" in chat["reply"]

        ai_ev = [e for e in chat["events"] if e["event_type"] == "ai_message"][-1]
        assert ai_ev["payload"]["run_usage"]["llm_calls"] == 2
        assert ai_ev["payload"]["run_usage"]["total_tokens"] == 2100
        assert ai_ev["payload"]["run_usage"]["cached_tokens"] == 1350

        hm = client.get("/api/metrics/harness").json()["data"]
        assert hm["total_runs_recorded"] == 1
        assert hm["total_llm_calls"] == 2
        assert hm["total_input_tokens"] == 2000
        assert hm["total_output_tokens"] == 100
        assert hm["total_tokens"] == 2100
        assert hm["total_cached_tokens"] == 1350
        assert hm["cache_hit_ratio"] == 0.675
        assert hm["estimated_cost_usd"] > 0
        assert hm["guard_triggers_total"] == 0


@pytest.mark.asyncio
async def test_subagent_runner_applies_doom_loop_guard_and_usage() -> None:
    """验证 DAG 子 Agent 同样具备 Doom-Loop 死循环防护并记录真实 Token 用量。"""
    exec_cnt = {"n": 0}

    async def _sub_tool(q: str = "") -> str:
        exec_cnt["n"] += 1
        return f"res:{q}"

    class _LoopSubLLM(BaseChatModel):
        bound: bool = False

        @property
        def _llm_type(self) -> str:
            return "sub-loop"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_LoopSubLLM":
            return _LoopSubLLM(bound=bool(tools))

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            if not self.bound:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="子节点收敛总结完成。",
                                usage_metadata={"input_tokens": 200, "output_tokens": 50, "total_tokens": 250},
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[{"id": f"st_{len(messages)}", "name": "sub_tool", "args": {"q": "dup"}}],
                            usage_metadata={"input_tokens": 150, "output_tokens": 30, "total_tokens": 180},
                        )
                    )
                ]
            )

    audit = InMemoryAuditStore()
    desc = ToolDescriptor(
        tool=StructuredTool.from_function(coroutine=_sub_tool, name="sub_tool", description="子工具", args_schema=_QueryArg),
        source="builtin",
        raw_name="sub_tool",
        risk_level=RiskLevel.READ_ONLY,
    )
    runner = SubagentRunner(
        llm_resolver=lambda: _LoopSubLLM(),
        tools_provider=lambda: [desc],
        event_bus=EventBus(),
        audit_store=audit,
        model_name="deepseek-chat",
        max_steps=8,
        max_repeat_tool_calls=2,
    )
    res = await runner.run(
        SubagentTask(
            dag_run_id="dag_sub_guard",
            parent_run_id="run_p",
            session_id="sess_sub",
            node=PlanNode(node_id="n1", title="子测试", goal="反复调用"),
            overall_goal="验证子 Agent 护栏",
        )
    )
    assert "收敛总结" in res.output
    assert exec_cnt["n"] == 1  # max_repeat_tool_calls=2 → 第 1 次执行，第 2、3 次拦截并强制收敛
    hm = await audit.get_harness_metrics()
    assert hm.guard_triggers_by_type.get("doom_loop", 0) >= 2
    assert hm.total_tokens > 0
