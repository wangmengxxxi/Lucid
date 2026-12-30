"""Lucid 核心 LangGraph 主管家状态图（支持动态 MCP 聚合、工具路由与单轮多工具并发执行）。"""

import asyncio
import time
from typing import Any, Callable, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from lucid.mcp import ToolDescriptor
from lucid.observability import RunEventRecorder
from lucid.schemas import EventType, RiskLevel

from .prompt_builder import PromptBuilder
from .state import AgentState, estimate_messages_tokens, trim_context_messages
from .tool_router import ToolRouter


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and "text" in item:
                chunks.append(str(item["text"]))
        return "".join(chunks)
    return str(content) if content is not None else ""


def _route_after_agent(state: AgentState) -> str:
    messages = state.get("messages", [])
    if not messages:
        return END
    last = messages[-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return END


def _latest_human_text(messages: Sequence[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _extract_text(msg.content)
    return ""


def _normalize_descriptors(items: Sequence[ToolDescriptor | BaseTool]) -> list[ToolDescriptor]:
    normalized: list[ToolDescriptor] = []
    for item in items:
        if isinstance(item, ToolDescriptor):
            normalized.append(item)
        else:
            normalized.append(
                ToolDescriptor(
                    tool=item,
                    source="skill" if item.name == "load_skill" else "builtin",
                    raw_name=item.name,
                    risk_level=RiskLevel.READ_ONLY,
                )
            )
    return normalized


def build_agent_graph(
    *,
    llm_resolver: Callable[[], BaseChatModel],
    tools: Optional[Sequence[ToolDescriptor | BaseTool]] = None,
    tools_provider: Optional[Callable[[], Sequence[ToolDescriptor | BaseTool]]] = None,
    skill_index_provider: Optional[Callable[[], str]] = None,
    prompt_builder: PromptBuilder,
    tool_router: Optional[ToolRouter] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    model_name: str = "unknown",
    trigger_turns: int = 20,
    keep_turns: int = 8,
    max_tokens: int = 12000,
    max_parallel_tools: int = 5,
):
    """组装 Lucid 主管家 LangGraph 状态图（START → agent → [tools(并发) → agent]* → END）。

    通过 tools_provider / skill_index_provider 动态读取最新工具与技能索引，
    实现 MCP 与 Skill 热重载后下一轮立即生效，无需重启服务。
    """
    static_tools = _normalize_descriptors(tools or [])
    router = tool_router or ToolRouter(max_tools=15)
    tool_semaphore = asyncio.Semaphore(max(1, max_parallel_tools))

    def _current_descriptors() -> list[ToolDescriptor]:
        items = _normalize_descriptors(tools_provider()) if tools_provider is not None else list(static_tools)
        seen: set[str] = set()
        deduped: list[ToolDescriptor] = []
        for desc in items:
            if desc.name in seen:
                continue
            seen.add(desc.name)
            deduped.append(desc)
        return deduped

    async def agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        configurable = config.get("configurable", {})
        recorder: Optional[RunEventRecorder] = configurable.get("recorder")
        persona_name: str = configurable.get("persona", "default")
        pinned_tools: set[str] = configurable.get("pinned_tools") or set()

        raw_messages = state.get("messages", [])
        current_summary = state.get("summary", "")

        kept_msgs, discarded_msgs = trim_context_messages(
            raw_messages,
            trigger_turns=trigger_turns,
            keep_turns=keep_turns,
            max_tokens=max_tokens,
        )

        state_updates: dict[str, Any] = {}
        active_summary = current_summary
        if discarded_msgs:
            discarded_preview = " | ".join(
                f"{m.type}: {_extract_text(m.content)[:120]}"
                for m in discarded_msgs
                if _extract_text(m.content).strip()
            )
            merged = f"{current_summary}\n{discarded_preview}".strip() if current_summary else discarded_preview
            active_summary = merged[-800:]
            state_updates["summary"] = active_summary
            remove_cmds = [RemoveMessage(id=m.id) for m in discarded_msgs if getattr(m, "id", None)]
            if remove_cmds:
                state_updates["messages"] = remove_cmds
            if recorder is not None:
                await recorder.emit(
                    event_type=EventType.SYSTEM_ACTION,
                    summary=f"上下文触发双阈值裁剪，归档了 {len(discarded_msgs)} 条旧消息",
                    payload={
                        "action": "context_trim",
                        "discarded_count": len(discarded_msgs),
                        "kept_count": len(kept_msgs),
                    },
                )

        all_descriptors = _current_descriptors()
        route_started = time.perf_counter()
        decision = router.route(
            all_descriptors,
            query=_latest_human_text(kept_msgs),
            pinned_hints=pinned_tools,
        )
        route_ms = int((time.perf_counter() - route_started) * 1000)

        has_mcp_tools = any(d.source == "mcp" for d in all_descriptors)
        if recorder is not None and (has_mcp_tools or decision.strategy == "top_k_routed"):
            await recorder.emit(
                event_type=EventType.TOOL_ROUTED,
                summary=(
                    f"工具路由完成：从 {decision.total_available} 个工具中选定 {len(decision.selected)} 个"
                    f"（策略：{decision.strategy}）"
                ),
                duration_ms=route_ms,
                payload={
                    "strategy": decision.strategy,
                    "total_available": decision.total_available,
                    "selected_count": len(decision.selected),
                    "selected_tools": decision.selected_names,
                    "pinned_tools": decision.pinned_names,
                },
            )

        skill_index = skill_index_provider() if skill_index_provider is not None else ""
        sys_prompt = prompt_builder.build_system_prompt(
            persona_name=persona_name,
            summary=active_summary,
            skill_index=skill_index,
        )
        msgs_for_llm: list[BaseMessage] = [SystemMessage(content=sys_prompt)] + [
            m for m in kept_msgs if not isinstance(m, SystemMessage)
        ]

        selected_tools = [d.tool for d in decision.selected]
        llm = llm_resolver()
        bound_llm = llm.bind_tools(selected_tools) if selected_tools else llm

        if recorder is not None:
            await recorder.emit(
                event_type=EventType.LLM_INPUT,
                summary=f"调用模型 {model_name}（上下文 {len(msgs_for_llm)} 条，约 {estimate_messages_tokens(msgs_for_llm)} tokens）",
                payload={
                    "model": model_name,
                    "message_count": len(msgs_for_llm),
                    "estimated_tokens": estimate_messages_tokens(msgs_for_llm),
                    "available_tools": decision.selected_names,
                },
            )

        started = time.perf_counter()
        response = await bound_llm.ainvoke(msgs_for_llm, config=config)
        duration_ms = int((time.perf_counter() - started) * 1000)

        if not isinstance(response, AIMessage):
            response = AIMessage(content=_extract_text(response))

        if recorder is not None and not getattr(response, "tool_calls", None):
            reply_text = _extract_text(response.content)
            await recorder.emit(
                event_type=EventType.AI_MESSAGE,
                summary=f"生成回复（{len(reply_text)} 字）",
                duration_ms=duration_ms,
                payload={"content": reply_text},
            )

        if "messages" not in state_updates:
            state_updates["messages"] = []
        state_updates["messages"].append(response)
        return state_updates

    async def tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        configurable = config.get("configurable", {})
        recorder: Optional[RunEventRecorder] = configurable.get("recorder")

        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        descriptor_map = {d.name: d for d in _current_descriptors()}

        async def _execute_one(tc: dict[str, Any]) -> ToolMessage:
            tool_name = str(tc.get("name", "unknown"))
            tool_args = tc.get("args") or {}
            tool_call_id = str(tc.get("id") or f"call_{tool_name}")
            desc = descriptor_map.get(tool_name)
            source = desc.source if desc is not None else "unknown"
            server_name = desc.server_name if desc is not None else None
            risk_level = desc.risk_level.value if desc is not None else RiskLevel.READ_ONLY.value

            if recorder is not None:
                source_label = f"MCP({server_name})" if source == "mcp" and server_name else (
                    "技能元工具" if source == "skill" else "内置工具"
                )
                await recorder.emit(
                    event_type=EventType.TOOL_CALL,
                    summary=f"调用{source_label} `{tool_name}`",
                    payload={
                        "tool": tool_name,
                        "source": source,
                        "server_name": server_name,
                        "risk_level": risk_level,
                        "args": tool_args,
                    },
                )

            started = time.perf_counter()
            async with tool_semaphore:
                if desc is None:
                    status = "error"
                    output_text = f"工具调用失败：未找到名为 `{tool_name}` 的已注册工具。"
                else:
                    try:
                        raw_out = await asyncio.wait_for(
                            desc.tool.ainvoke(tool_args, config=config),
                            timeout=desc.timeout_sec,
                        )
                        output_text = _extract_text(raw_out)
                        status = "error" if output_text.startswith("[MCP Tool Error]") else "ok"
                    except asyncio.TimeoutError:
                        status = "error"
                        output_text = f"工具 `{tool_name}` 执行超时（超过 {desc.timeout_sec} 秒）。"
                    except Exception as exc:
                        status = "error"
                        output_text = f"工具 `{tool_name}` 执行异常：{exc}"
            duration_ms = int((time.perf_counter() - started) * 1000)

            if recorder is not None:
                await recorder.emit(
                    event_type=EventType.TOOL_RESULT,
                    summary=f"工具 `{tool_name}` {'执行成功' if status == 'ok' else '执行失败'}（{duration_ms}ms）",
                    duration_ms=duration_ms,
                    payload={
                        "tool": tool_name,
                        "source": source,
                        "server_name": server_name,
                        "status": status,
                        "result": output_text,
                    },
                )

            return ToolMessage(
                content=output_text,
                name=tool_name,
                tool_call_id=tool_call_id,
            )

        # 单轮多 tool_calls 自动并发执行（受信号量保护）
        if len(tool_calls) > 1:
            results = list(await asyncio.gather(*(_execute_one(tc) for tc in tool_calls)))
        else:
            results = [await _execute_one(tc) for tc in tool_calls]

        return {"messages": results}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_node)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", _route_after_agent, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)
