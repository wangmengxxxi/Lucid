"""Lucid 核心 LangGraph 主管家状态图（支持四层记忆自动召回、L0 Artifact 归档、L1 折叠、L3 兜底压缩、MCP 聚合与并发工具执行）。"""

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
from lucid.schemas import EventType, RiskLevel, StructuredSummary

from .prompt_builder import PromptBuilder
from .state import (
    AgentState,
    estimate_messages_tokens,
    fold_old_tool_messages,
    sanitize_dangling_tool_calls,
    split_into_turns,
    trim_context_messages,
)
from .tool_router import ToolRouter

# 防止按需读取 Artifact、工作区按行读文件或 DAG 汇总报告自身被再次归档导致死循环/二次跳转
_NO_OFFLOAD_TOOLS = frozenset({"read_artifact", "search_artifact", "read_workspace_file", "delegate_dag_plan"})
_WORKSPACE_TOOL_NAMES = frozenset(
    {"list_workspace_files", "read_workspace_file", "search_workspace_text", "write_workspace_file"}
)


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


def _load_structured_summary(state: AgentState) -> StructuredSummary:
    raw_struct = state.get("summary_struct")
    if isinstance(raw_struct, dict) and raw_struct:
        try:
            return StructuredSummary.model_validate(raw_struct)
        except Exception:
            pass
    legacy_text = str(state.get("summary") or "").strip()
    if legacy_text:
        return StructuredSummary(goal=legacy_text[:200])
    return StructuredSummary()


def build_agent_graph(
    *,
    llm_resolver: Callable[[], BaseChatModel],
    tools: Optional[Sequence[ToolDescriptor | BaseTool]] = None,
    tools_provider: Optional[Callable[[], Sequence[ToolDescriptor | BaseTool]]] = None,
    skill_index_provider: Optional[Callable[[], str]] = None,
    prompt_builder: PromptBuilder,
    tool_router: Optional[ToolRouter] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    memory_service: Optional[Any] = None,
    consolidator: Optional[Any] = None,
    approval_guard: Optional[Any] = None,
    model_name: str | Callable[[], str] = "unknown",
    trigger_turns: int = 20,
    keep_turns: int = 8,
    max_tokens: int = 14400,
    artifact_offload_chars: int = 3000,
    tool_fold_after_turns: int = 2,
    tool_fold_min_chars: int = 500,
    max_parallel_tools: int = 5,
):
    """组装 Lucid 主管家 LangGraph 状态图（START → agent → [tools(并发) → agent]* → END）。"""
    static_tools = _normalize_descriptors(tools or [])
    router = tool_router or ToolRouter(max_tools=20)
    tool_semaphore = asyncio.Semaphore(max(1, max_parallel_tools))
    active_consolidator = consolidator or (getattr(memory_service, "consolidator", None) if memory_service else None)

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
        memory_scope: Optional[str] = configurable.get("memory_scope")
        workspace_path: Optional[str] = configurable.get("workspace_path")

        raw_messages = list(state.get("messages", []))
        current_struct = _load_structured_summary(state)
        current_summary_text = current_struct.render_prompt() or str(state.get("summary") or "")
        recent_recall_ids = list(state.get("recent_recall_ids") or [])
        state_updates: dict[str, Any] = {}

        # ---------- 1. 通道 A：前置轻量自动记忆召回（仅在每轮 ReAct 第 1 步执行，工具循环不重复查） ----------
        is_first_step = bool(raw_messages) and isinstance(raw_messages[-1], HumanMessage)
        turn_context: Optional[dict[str, Any]] = configurable.get("turn_context")
        recalled_prompt_block: str = str(
            (turn_context or {}).get("memory_block") or configurable.get("_turn_memory_block") or ""
        )
        if is_first_step and memory_service is not None:
            latest_q = _latest_human_text(raw_messages)
            t_recall = time.perf_counter()
            bundle = await memory_service.recall_for_turn(
                latest_q,
                scope=memory_scope,
                recent_recall_ids=recent_recall_ids,
            )
            recall_ms = int((time.perf_counter() - t_recall) * 1000)
            recalled_prompt_block = bundle.prompt_block
            if isinstance(turn_context, dict):
                turn_context["memory_block"] = recalled_prompt_block
            configurable["_turn_memory_block"] = recalled_prompt_block

            if bundle.recall_items or bundle.conflict_warnings:
                new_ids = [item.memory_id for item in bundle.recall_items]
                merged_recent = list(dict.fromkeys([*recent_recall_ids, *new_ids]))[-15:]
                state_updates["recent_recall_ids"] = merged_recent
                if recorder is not None:
                    conflict_suffix = (
                        f"（含 {len(bundle.conflict_warnings)} 条冲突提醒）"
                        if bundle.conflict_warnings
                        else ""
                    )
                    await recorder.emit(
                        event_type=EventType.MEMORY_RECALL,
                        summary=f"召回 {len(bundle.recall_items)} 条长期记忆{conflict_suffix}",
                        duration_ms=recall_ms,
                        payload={
                            "retrieval_mode": bundle.retrieval_mode,
                            "count": len(bundle.recall_items),
                            "items": [item.model_dump(mode="json") for item in bundle.recall_items],
                            "conflict_warnings": bundle.conflict_warnings,
                        },
                    )

        # ---------- 2. L1 窗口微压缩（视图折叠较早 ToolMessage）与 L3 硬阈值兜底 ----------
        folded_view, folded_count, saved_tokens = fold_old_tool_messages(
            raw_messages,
            fold_after_turns=tool_fold_after_turns,
            min_chars=tool_fold_min_chars,
        )

        # 若普通折叠后仍超过硬 Token 预算，先尝试更激进的非本轮工具折叠，尽量保留正常对话
        if estimate_messages_tokens(folded_view) > max_tokens:
            folded_view, folded_count, saved_tokens = fold_old_tool_messages(
                raw_messages,
                fold_after_turns=1,
                min_chars=250,
                fold_all_except_last_turn=True,
            )

        total_turns = len(split_into_turns(raw_messages))
        need_hard_trim = total_turns >= trigger_turns or estimate_messages_tokens(folded_view) > max_tokens

        active_summary = current_summary_text
        if need_hard_trim and is_first_step:
            # 仅在回合起点执行硬裁剪与 RemoveMessage，绝不在 ReAct 工具调用中途裁断本轮工具链
            kept_raw, discarded_raw = trim_context_messages(
                raw_messages,
                trigger_turns=trigger_turns,
                keep_turns=keep_turns,
                max_tokens=max_tokens,
            )
            if discarded_raw:
                discarded_turns_count = len(split_into_turns(discarded_raw))
                if active_consolidator is not None:
                    updated_struct = await active_consolidator.update_structured_summary(
                        existing=current_struct,
                        discarded_messages=discarded_raw,
                        newly_covered_turns=discarded_turns_count,
                    )
                    active_summary = updated_struct.render_prompt()
                    state_updates["summary_struct"] = updated_struct.model_dump(mode="json")
                    state_updates["summary"] = active_summary
                else:
                    discarded_preview = " | ".join(
                        f"{m.type}: {_extract_text(m.content)[:120]}"
                        for m in discarded_raw
                        if _extract_text(m.content).strip()
                    )
                    merged = f"{current_summary_text}\n{discarded_preview}".strip() if current_summary_text else discarded_preview
                    active_summary = merged[-800:]
                    state_updates["summary"] = active_summary

                remove_cmds = [RemoveMessage(id=m.id) for m in discarded_raw if getattr(m, "id", None)]
                if remove_cmds:
                    state_updates["messages"] = remove_cmds

                folded_view, folded_count, saved_tokens = fold_old_tool_messages(
                    kept_raw,
                    fold_after_turns=tool_fold_after_turns,
                    min_chars=tool_fold_min_chars,
                )
                if recorder is not None:
                    await recorder.emit(
                        event_type=EventType.SYSTEM_ACTION,
                        summary=f"上下文触发硬阈值压缩，归档 {len(discarded_raw)} 条旧消息至结构化摘要",
                        payload={
                            "action": "context_hard_trim",
                            "discarded_count": len(discarded_raw),
                            "discarded_turns": discarded_turns_count,
                            "kept_count": len(kept_raw),
                        },
                    )

        # ---------- 3. 工具路由与 Prompt Cache 友好组装 ----------
        execution_mode = str(configurable.get("execution_mode") or "auto").lower()
        all_descriptors = _current_descriptors()
        if execution_mode == "direct":
            all_descriptors = [d for d in all_descriptors if d.name != "delegate_dag_plan"]
        if not (workspace_path and workspace_path.strip()):
            all_descriptors = [d for d in all_descriptors if d.name not in _WORKSPACE_TOOL_NAMES]
        route_started = time.perf_counter()
        decision = router.route(
            all_descriptors,
            query=_latest_human_text(folded_view),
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
            recalled_memory=recalled_prompt_block,
            workspace_path=workspace_path,
        )
        # B7: 将用户在长任务运行中途追加的实时引导指令动态注入尾部（不破坏静态 Prompt Cache 前缀）
        live_steer_notes = (turn_context or {}).get("steer_notes")
        if isinstance(live_steer_notes, list):
            cleaned_steers = [str(note).strip() for note in live_steer_notes if str(note).strip()]
            if cleaned_steers:
                steer_lines = "\n".join(f"- {s}" for s in cleaned_steers)
                sys_prompt = (
                    f"{sys_prompt}\n\n"
                    f"【用户在任务运行中途追加的补充/纠偏指令（务必优先遵守）】\n{steer_lines}"
                )

        # B1 防御兜底：清洗/补齐因上次取消或崩溃遗留的悬空 tool_calls，杜绝 OpenAI/DeepSeek 400 锁死会话
        safe_folded_view, _ = sanitize_dangling_tool_calls(
            [m for m in folded_view if not isinstance(m, SystemMessage)]
        )
        msgs_for_llm: list[BaseMessage] = [SystemMessage(content=sys_prompt)] + safe_folded_view

        selected_tools = [d.tool for d in decision.selected]
        llm = llm_resolver()
        bound_llm = llm.bind_tools(selected_tools) if selected_tools else llm

        if recorder is not None:
            resolved_model_name = model_name() if callable(model_name) else model_name
            llm_payload: dict[str, Any] = {
                "model": resolved_model_name,
                "message_count": len(msgs_for_llm),
                "estimated_tokens": estimate_messages_tokens(msgs_for_llm),
                "available_tools": decision.selected_names,
            }
            if folded_count > 0:
                llm_payload["folded_tool_messages"] = folded_count
                llm_payload["folded_saved_tokens"] = saved_tokens
            await recorder.emit(
                event_type=EventType.LLM_INPUT,
                summary=f"调用模型 {resolved_model_name}（上下文 {len(msgs_for_llm)} 条，约 {llm_payload['estimated_tokens']} tokens）",
                payload=llm_payload,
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
        session_id: str = str(configurable.get("display_session_id") or configurable.get("thread_id") or "global")
        run_id: Optional[str] = configurable.get("run_id")
        turn_context: Optional[dict[str, Any]] = configurable.get("turn_context")
        memory_scope: Optional[str] = configurable.get("memory_scope")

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

            # Phase 4B: HITL 风险分级审批门控拦截（副作用工具暂停并落库 lucid_approvals，同轮只读工具不受影响）
            if desc is not None and approval_guard is not None:
                approval = await approval_guard.intercept_if_needed(
                    desc=desc,
                    tool_args=tool_args if isinstance(tool_args, dict) else {},
                    tool_call_id=tool_call_id,
                    session_id=session_id,
                    run_id=run_id or "run_unknown",
                    memory_scope=memory_scope,
                    recorder=recorder,
                )
                if approval is not None:
                    if isinstance(turn_context, dict):
                        pending_list = turn_context.setdefault("pending_approvals", [])
                        if isinstance(pending_list, list):
                            pending_list.append(approval.approval_id)
                    return ToolMessage(
                        content=approval_guard.build_pending_tool_message(approval),
                        name=tool_name,
                        tool_call_id=tool_call_id,
                        additional_kwargs={"approval_id": approval.approval_id},
                    )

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

            # L0 大信息拦截：超过阈值自动落盘为 Artifact，返回高信息密度引用卡片
            artifact_id: Optional[str] = None
            tool_content = output_text
            if (
                memory_service is not None
                and status == "ok"
                and tool_name not in _NO_OFFLOAD_TOOLS
                and len(output_text) > artifact_offload_chars
            ):
                tool_content, art_meta = await memory_service.offload_large_output(
                    session_id=session_id,
                    content=output_text,
                    source_tool=tool_name,
                    threshold_chars=artifact_offload_chars,
                    run_id=run_id,
                )
                if art_meta is not None:
                    artifact_id = art_meta.artifact_id

            if recorder is not None:
                result_payload: dict[str, Any] = {
                    "tool": tool_name,
                    "source": source,
                    "server_name": server_name,
                    "status": status,
                    "result": tool_content,
                }
                if artifact_id is not None:
                    result_payload["artifact_id"] = artifact_id
                    result_payload["offloaded"] = True
                    result_payload["original_chars"] = len(output_text)
                await recorder.emit(
                    event_type=EventType.TOOL_RESULT,
                    summary=(
                        f"工具 `{tool_name}` {'执行成功' if status == 'ok' else '执行失败'}"
                        f"（{duration_ms}ms{'，已归档大输出引用 ' + artifact_id if artifact_id else ''}）"
                    ),
                    duration_ms=duration_ms,
                    payload=result_payload,
                )

            extra_kwargs = {"artifact_id": artifact_id} if artifact_id else {}
            return ToolMessage(
                content=tool_content,
                name=tool_name,
                tool_call_id=tool_call_id,
                additional_kwargs=extra_kwargs,
            )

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
