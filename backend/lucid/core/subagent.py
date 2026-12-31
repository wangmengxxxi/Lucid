"""隔离态子 Agent 执行器：显式预装多 Skill SOP、最小权限 MCP 工具裁剪、只读长期记忆与透明事件直播。"""

import asyncio
import json
import logging
import re
import time
from typing import Any, Callable, Optional, Sequence
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from lucid.mcp import ToolDescriptor
from lucid.observability import AuditEventStore, EventBus, RunEventRecorder
from lucid.schemas import EventType, NodeStatus, PlanNode, RiskLevel, SubagentResult, SubagentTask
from lucid.skills import SkillRegistry

from .harness_guard import AgentLoopGuard, RunUsageTracker, extract_llm_usage
from .state import estimate_messages_tokens, estimate_text_tokens

logger = logging.getLogger("lucid.core.subagent")

# 严格禁止子 Agent 写长期记忆、改全局定时任务或再次触发 DAG 编排（防写脏记忆与无限递归）
_SUBAGENT_FORBIDDEN_TOOLS = frozenset(
    {
        "upsert_fact",
        "delete_fact",
        "delegate_dag_plan",
        "create_scheduled_task",
        "delete_scheduled_task",
    }
)
_NO_OFFLOAD_TOOLS = frozenset({"read_artifact", "search_artifact", "read_workspace_file"})
_WORKSPACE_TOOL_NAMES = frozenset(
    {"list_workspace_files", "read_workspace_file", "search_workspace_text", "write_workspace_file"}
)

_FLAGS_COMMENT_RE = re.compile(r"<!--\s*FLAGS:\s*(\{.*?\})\s*-->", re.DOTALL | re.IGNORECASE)
_FLAGS_FENCE_RE = re.compile(r"```flags\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""


def extract_output_flags(text: str) -> tuple[str, dict[str, Any]]:
    """从子 Agent 最终文本中提取可选结构化 flags，返回 (清理后的正文, flags字典)。"""
    flags: dict[str, Any] = {}
    cleaned = text
    for pattern in (_FLAGS_COMMENT_RE, _FLAGS_FENCE_RE):
        match = pattern.search(cleaned)
        if match:
            try:
                loaded = json.loads(match.group(1))
                if isinstance(loaded, dict):
                    flags.update(loaded)
                    cleaned = pattern.sub("", cleaned).strip()
            except json.JSONDecodeError:
                pass
    return cleaned, flags


def assemble_scoped_tools(
    node: PlanNode,
    all_descriptors: Sequence[ToolDescriptor],
    *,
    skill_registry: Optional[SkillRegistry] = None,
) -> list[ToolDescriptor]:
    """按最小权限原则为单个 DAG 子节点裁剪专属工具子集。

    规则：
    1. 永远剔除写记忆（upsert_fact / delete_fact）与递归编排（delegate_dag_plan）工具；
    2. 保留只读内置工具（时间、计算、查事实、查记忆、读/搜 Artifact）；
    3. 若节点已显式预装 skills，则不再注入 load_skill；若未预装且存在 skill_registry 则保留 load_skill；
    4. MCP 工具严格按 node.tool_scopes 白名单放行；仅当 tool_scopes 为空时，才回退使用已选 Skill 的 recommended_tools。
    """
    explicit_scopes = {s.strip().lower() for s in node.tool_scopes if s and s.strip()}
    if not explicit_scopes and node.skills and skill_registry is not None:
        meta_map = {m.name: m for m in skill_registry.list_skills() if m.enabled}
        for sname in node.skills:
            meta = meta_map.get(sname)
            if meta is not None:
                explicit_scopes.update(t.strip().lower() for t in meta.recommended_tools if t and t.strip())

    scoped: list[ToolDescriptor] = []
    seen: set[str] = set()
    for desc in all_descriptors:
        if desc.name in seen:
            continue
        if desc.name in _SUBAGENT_FORBIDDEN_TOOLS or desc.raw_name in _SUBAGENT_FORBIDDEN_TOOLS:
            continue

        if desc.source == "builtin":
            scoped.append(desc)
            seen.add(desc.name)
            continue

        if desc.source == "skill":
            if not node.skills:
                scoped.append(desc)
                seen.add(desc.name)
            continue

        # MCP 工具：必须命中白名单（支持按 server_name、raw_name 或完整 namespaced name 精准授权）
        if desc.source == "mcp" and explicit_scopes:
            candidates = {
                desc.name.lower(),
                desc.raw_name.lower(),
                (desc.server_name or "").lower(),
            }
            if candidates & explicit_scopes:
                scoped.append(desc)
                seen.add(desc.name)

    return scoped


class SubagentRunner:
    """隔离上下文子 Agent 执行器：独立消息栈、有界 ReAct 步数、并发工具调用与透明事件直播。"""

    def __init__(
        self,
        *,
        llm_resolver: Callable[[], BaseChatModel],
        tools_provider: Callable[[], Sequence[ToolDescriptor]],
        event_bus: EventBus,
        audit_store: AuditEventStore,
        skill_registry: Optional[SkillRegistry] = None,
        memory_service: Optional[Any] = None,
        approval_guard: Optional[Any] = None,
        model_name: str | Callable[[], str] = "unknown",
        max_steps: int = 6,
        default_timeout_sec: int = 90,
        artifact_offload_chars: int = 3000,
        max_parallel_tools: int = 4,
        max_repeat_tool_calls: int = 3,
        max_consecutive_tool_errors: int = 4,
        max_node_tokens: int = 60_000,
    ) -> None:
        self._llm_resolver = llm_resolver
        self._tools_provider = tools_provider
        self._event_bus = event_bus
        self._audit_store = audit_store
        self._skill_registry = skill_registry
        self._memory_service = memory_service
        self._approval_guard = approval_guard
        self._model_name = model_name
        self._max_steps = max(1, max_steps)
        self._default_timeout = max(5, default_timeout_sec)
        self._artifact_offload_chars = artifact_offload_chars
        self._max_parallel_tools = max(1, max_parallel_tools)
        self._max_repeat_tool_calls = max(2, max_repeat_tool_calls)
        self._max_consecutive_tool_errors = max(2, max_consecutive_tool_errors)
        self._max_node_tokens = max(0, max_node_tokens)

    async def run(self, task: SubagentTask, *, attempt: int = 1) -> SubagentResult:
        """在隔离上下文中执行单个 DAG 节点，受单节点超时与最大步数硬约束。"""
        node = task.node
        timeout_sec = node.timeout_sec or self._default_timeout
        started = time.perf_counter()

        try:
            result = await asyncio.wait_for(
                self._execute_isolated(task, attempt=attempt),
                timeout=timeout_sec,
            )
            result.duration_ms = int((time.perf_counter() - started) * 1000)
            return result
        except asyncio.TimeoutError:
            duration_ms = int((time.perf_counter() - started) * 1000)
            return SubagentResult(
                node_id=node.node_id,
                status=NodeStatus.FAILED,
                error=f"子节点 `{node.node_id}` 执行超时（超过 {timeout_sec} 秒）",
                duration_ms=duration_ms,
                attempts=attempt,
            )
        except Exception as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            logger.exception("Subagent execution failed node_id=%s", node.node_id)
            return SubagentResult(
                node_id=node.node_id,
                status=NodeStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=duration_ms,
                attempts=attempt,
            )

    async def _execute_isolated(self, task: SubagentTask, *, attempt: int) -> SubagentResult:
        node = task.node
        sub_run_id = f"sub_{uuid4().hex[:10]}"
        recorder = RunEventRecorder(
            session_id=task.session_id,
            run_id=sub_run_id,
            parent_run_id=task.parent_run_id,
            node_id=node.node_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )

        # 1. 显式预装多 Skill SOP（若未指定则保留精简目录按需加载）
        loaded_skills: list[str] = []
        skill_blocks: list[str] = []
        if node.skills and self._skill_registry is not None:
            for sname in node.skills:
                detail = self._skill_registry.get_skill_detail(sname)
                if detail is None or not detail.enabled:
                    continue
                loaded_skills.append(detail.name)
                skill_blocks.append(f"===== 预装技能手册 [{detail.name}] =====\n{detail.content}")
                await recorder.emit(
                    event_type=EventType.SKILL_LOADED,
                    summary=f"子节点 `{node.node_id}` 预装技能手册 `{detail.name}`",
                    payload={
                        "skill_name": detail.name,
                        "node_id": node.node_id,
                        "preloaded": True,
                        "recommended_tools": detail.recommended_tools,
                    },
                )

        # 2. 按最小权限白名单裁剪该节点的专属工具集
        all_descriptors = list(self._tools_provider())
        if not (task.workspace_path and task.workspace_path.strip()):
            all_descriptors = [d for d in all_descriptors if d.name not in _WORKSPACE_TOOL_NAMES]
        scoped_descriptors = assemble_scoped_tools(
            node,
            all_descriptors,
            skill_registry=self._skill_registry,
        )
        allowed_tool_names = [d.name for d in scoped_descriptors]
        descriptor_map = {d.name: d for d in scoped_descriptors}

        # 3. 拼装子 Agent 专属隔离 System Prompt
        sys_parts: list[str] = [
            f"你是 Lucid 的专职子 Agent，负责完成 DAG 节点 `{node.node_id}`（{node.title}）。",
            "【子 Agent 行动边界】\n"
            "1. 你拥有隔离上下文，仅专注完成本节点目标，直接输出结构化、高信息密度的结论。\n"
            "2. 严禁假设或编造工具结果；仅使用已授权的工具完成工作。\n"
            "3. 若上游输出引用了 `artifact_id`，需要核查细节时可调用 `search_artifact` / `read_artifact`。\n"
            "4. 若本节点结果需供下游条件跳过判断，可在回复末尾附一行 `<!-- FLAGS: {\"key\": value} -->`。",
        ]
        if skill_blocks:
            if len(skill_blocks) > 1:
                sys_parts.append(
                    "【多技能叠加说明】下方按顺序预装了多个技能手册；若细则有冲突，以后置专有规范和本节点目标为准。"
                )
            sys_parts.extend(skill_blocks)
        elif self._skill_registry is not None:
            idx_prompt = self._skill_registry.build_skill_index_prompt()
            if idx_prompt:
                sys_parts.append(idx_prompt)

        if task.workspace_path and task.workspace_path.strip():
            sys_parts.append(
                f"【当前挂载的本地工作区目录】\n"
                f"- 根目录：`{task.workspace_path.strip()}`\n"
                f"- 可直接调用 `list_workspace_files` / `read_workspace_file` / `search_workspace_text` 只读分析该目录内文件。"
            )

        if task.recalled_memory.strip():
            sys_parts.append(f"【相关长期记忆（只读背景）】\n{task.recalled_memory.strip()}")

        # 4. 构造干净的任务输入消息（注入上游黑板结论与引用）
        user_parts = [f"【总体背景】{task.overall_goal}" if task.overall_goal else "", f"【本节点目标】\n{node.goal}"]
        if task.upstream_outputs:
            up_lines = ["【上游前置节点黑板输出】"]
            for up_id, payload in task.upstream_outputs.items():
                st = payload.get("status", "unknown")
                sm = payload.get("summary", "")
                art = payload.get("artifact_id")
                art_hint = f"（完整归档 artifact_id={art}）" if art else ""
                up_lines.append(f"- `{up_id}` [{st}]{art_hint}: {sm}")
            user_parts.append("\n".join(up_lines))
        user_prompt = "\n\n".join(p for p in user_parts if p)

        messages: list[BaseMessage] = [
            SystemMessage(content="\n\n".join(sys_parts)),
            HumanMessage(content=user_prompt),
        ]

        llm = self._llm_resolver()
        bound_llm = llm.bind_tools([d.tool for d in scoped_descriptors]) if scoped_descriptors else llm
        tool_sem = asyncio.Semaphore(self._max_parallel_tools)
        tools_used: list[str] = []
        pending_approvals_in_node: list[Any] = []
        final_text = ""
        loop_guard = AgentLoopGuard(
            max_steps=self._max_steps,
            max_repeat_tool_calls=self._max_repeat_tool_calls,
            max_consecutive_tool_errors=self._max_consecutive_tool_errors,
            max_run_tokens=self._max_node_tokens,
        )
        usage_tracker = RunUsageTracker()

        run_cfg: RunnableConfig = {
            "configurable": {
                "thread_id": task.session_id,
                "run_id": sub_run_id,
                "parent_run_id": task.parent_run_id,
                "node_id": node.node_id,
                "recorder": recorder,
                "pinned_tools": set(),
                "workspace_path": task.workspace_path,
                "memory_scope": task.memory_scope,
            }
        }

        # 5. 有界 ReAct 循环（支持步数上限、死循环熔断、连续错误熔断与真实 Token 采集）
        for step in range(self._max_steps + 1):
            finalize_trigger = loop_guard.next_agent_step(usage_tracker)
            resolved_model_name = self._model_name() if callable(self._model_name) else self._model_name
            call_messages = messages
            active_llm = bound_llm
            if finalize_trigger is not None:
                await recorder.emit(
                    event_type=EventType.SYSTEM_ACTION,
                    summary=f"子节点 `{node.node_id}` 触发 Harness 有界护栏（{finalize_trigger.guard_type}），进入收敛总结",
                    payload={
                        "action": "harness_guard_triggered",
                        "node_id": node.node_id,
                        "guard": finalize_trigger.guard_type,
                        "reason": finalize_trigger.reason,
                        "force_finalize": True,
                        **finalize_trigger.details,
                    },
                )
                active_llm = llm
                call_messages = [
                    SystemMessage(
                        content=f"{messages[0].content}{AgentLoopGuard.build_finalize_instruction(finalize_trigger)}"
                    ),
                    *messages[1:],
                ]

            est_in = estimate_messages_tokens(call_messages)
            await recorder.emit(
                event_type=EventType.LLM_INPUT,
                summary=f"子节点 `{node.node_id}` 第 {step + 1} 步调用模型 {resolved_model_name}",
                payload={
                    "model": resolved_model_name,
                    "node_id": node.node_id,
                    "step": step + 1,
                    "estimated_tokens": est_in,
                    "available_tools": [] if finalize_trigger is not None else allowed_tool_names,
                },
            )
            t_llm = time.perf_counter()
            resp = await active_llm.ainvoke(call_messages, config=run_cfg)
            llm_ms = int((time.perf_counter() - t_llm) * 1000)
            if not isinstance(resp, AIMessage):
                resp = AIMessage(content=_extract_text(resp))
            resp_text = _extract_text(resp.content).strip()
            step_usage = extract_llm_usage(
                resp,
                model_name=resolved_model_name,
                duration_ms=llm_ms,
                fallback_input_tokens=est_in,
                fallback_output_tokens=estimate_text_tokens(resp_text),
            )
            usage_tracker.record(step_usage)
            messages.append(resp)

            if finalize_trigger is not None:
                final_text = resp_text or f"子节点 `{node.node_id}` 触发有界保护（{finalize_trigger.guard_type}）并已安全收尾。"
                break

            tool_calls = getattr(resp, "tool_calls", None) or []
            if not tool_calls:
                final_text = resp_text
                break

            async def _run_tool(tc: dict[str, Any]) -> ToolMessage:
                t_name = str(tc.get("name", "unknown"))
                t_args = tc.get("args") or {}
                tc_id = str(tc.get("id") or f"subcall_{t_name}")
                desc = descriptor_map.get(t_name)
                tools_used.append(t_name)

                doom_trigger = loop_guard.check_tool_call(t_name, t_args)
                if doom_trigger is not None:
                    await recorder.emit(
                        event_type=EventType.SYSTEM_ACTION,
                        summary=f"子节点 `{node.node_id}` 死循环熔断拦截重复调用 `{t_name}`",
                        payload={
                            "action": "harness_guard_triggered",
                            "node_id": node.node_id,
                            "guard": doom_trigger.guard_type,
                            "reason": doom_trigger.reason,
                            "args": t_args,
                            **doom_trigger.details,
                        },
                    )
                    return ToolMessage(
                        content=AgentLoopGuard.build_doom_loop_tool_message(doom_trigger),
                        name=t_name,
                        tool_call_id=tc_id,
                        additional_kwargs={"harness_guard": doom_trigger.guard_type},
                    )

                # Phase 4B + F5: DAG 子节点命中副作用工具时走统一 HITL 门控；同一步若已有待审挂起则延后后续副作用，防止产生孤儿审批单
                if desc is not None and self._approval_guard is not None:
                    need_confirm, _ = self._approval_guard.requires_approval(desc)
                    if need_confirm and pending_approvals_in_node:
                        return ToolMessage(
                            content=(
                                f"[已延后高风险调用] 节点 `{node.node_id}` 已因 `{pending_approvals_in_node[0].tool_name}` "
                                f"进入人工审批等待，待前项审批恢复后再评估 `{t_name}`。"
                            ),
                            name=t_name,
                            tool_call_id=tc_id,
                        )
                    approval = await self._approval_guard.intercept_if_needed(
                        desc=desc,
                        tool_args=t_args if isinstance(t_args, dict) else {},
                        tool_call_id=tc_id,
                        session_id=task.session_id,
                        run_id=sub_run_id,
                        parent_run_id=task.parent_run_id,
                        dag_run_id=task.dag_run_id,
                        node_id=node.node_id,
                        memory_scope=task.memory_scope,
                        recorder=recorder,
                    )
                    if approval is not None:
                        pending_approvals_in_node.append(approval)
                        return ToolMessage(
                            content=self._approval_guard.build_pending_tool_message(approval),
                            name=t_name,
                            tool_call_id=tc_id,
                            additional_kwargs={"approval_id": approval.approval_id},
                        )

                await recorder.emit(
                    event_type=EventType.TOOL_CALL,
                    summary=f"子节点 `{node.node_id}` 调用 `{t_name}`",
                    payload={
                        "node_id": node.node_id,
                        "tool": t_name,
                        "source": desc.source if desc else "unknown",
                        "server_name": desc.server_name if desc else None,
                        "risk_level": desc.risk_level.value if desc else RiskLevel.READ_ONLY.value,
                        "args": t_args,
                    },
                )
                t0 = time.perf_counter()
                async with tool_sem:
                    if desc is None:
                        status = "error"
                        out_text = f"权限拒绝或未找到工具：`{t_name}` 不在本节点的最小权限工具白名单内。"
                    else:
                        try:
                            raw = await asyncio.wait_for(
                                desc.tool.ainvoke(t_args, config=run_cfg),
                                timeout=desc.timeout_sec,
                            )
                            out_text = _extract_text(raw)
                            status = "error" if out_text.startswith("[MCP Tool Error]") else "ok"
                        except asyncio.TimeoutError:
                            status = "error"
                            out_text = f"工具 `{t_name}` 执行超时（超过 {desc.timeout_sec} 秒）。"
                        except Exception as exc:
                            status = "error"
                            out_text = f"工具 `{t_name}` 执行异常：{exc}"
                ms = int((time.perf_counter() - t0) * 1000)

                art_id: Optional[str] = None
                msg_content = out_text
                if (
                    self._memory_service is not None
                    and status == "ok"
                    and t_name not in _NO_OFFLOAD_TOOLS
                    and len(out_text) > self._artifact_offload_chars
                ):
                    msg_content, art_meta = await self._memory_service.offload_large_output(
                        session_id=task.session_id,
                        content=out_text,
                        source_tool=f"{node.node_id}:{t_name}",
                        threshold_chars=self._artifact_offload_chars,
                        run_id=sub_run_id,
                    )
                    if art_meta is not None:
                        art_id = art_meta.artifact_id

                res_payload: dict[str, Any] = {
                    "node_id": node.node_id,
                    "tool": t_name,
                    "source": desc.source if desc else "unknown",
                    "server_name": desc.server_name if desc else None,
                    "status": status,
                    "result": msg_content,
                }
                if art_id:
                    res_payload["artifact_id"] = art_id
                    res_payload["offloaded"] = True
                await recorder.emit(
                    event_type=EventType.TOOL_RESULT,
                    summary=f"子节点 `{node.node_id}` 工具 `{t_name}` {'成功' if status == 'ok' else '失败'}（{ms}ms）",
                    duration_ms=ms,
                    payload=res_payload,
                )
                err_trigger = loop_guard.observe_tool_outcome(t_name, status=status)
                if err_trigger is not None:
                    await recorder.emit(
                        event_type=EventType.SYSTEM_ACTION,
                        summary=f"子节点 `{node.node_id}` 触发连续错误熔断",
                        payload={
                            "action": "harness_guard_triggered",
                            "node_id": node.node_id,
                            "guard": err_trigger.guard_type,
                            "reason": err_trigger.reason,
                            **err_trigger.details,
                        },
                    )
                return ToolMessage(
                    content=msg_content,
                    name=t_name,
                    tool_call_id=tc_id,
                    additional_kwargs={"artifact_id": art_id} if art_id else {},
                )

            if len(tool_calls) > 1:
                # F5: 若同一步包含多个需审批副作用调用，先顺序拦截首个副作用，其余只读调用保持并发，避免并发竞态产生重复孤儿审批单
                approval_calls: list[dict[str, Any]] = []
                readonly_calls: list[dict[str, Any]] = []
                for tc in tool_calls:
                    t_desc = descriptor_map.get(str(tc.get("name", "")))
                    if (
                        t_desc is not None
                        and self._approval_guard is not None
                        and self._approval_guard.requires_approval(t_desc)[0]
                    ):
                        approval_calls.append(tc)
                    else:
                        readonly_calls.append(tc)
                tool_msgs: list[ToolMessage] = []
                if readonly_calls:
                    tool_msgs.extend(await asyncio.gather(*(_run_tool(tc) for tc in readonly_calls)))
                for tc in approval_calls:
                    tool_msgs.append(await _run_tool(tc))
            else:
                tool_msgs = [await _run_tool(tool_calls[0])]
            messages.extend(tool_msgs)

            # 若本步触发了高风险人工审批，立即挂起该节点等待审批恢复（绝不继续空转调模型）
            if pending_approvals_in_node:
                first_apr = pending_approvals_in_node[0]
                wait_summary = (
                    f"节点 `{node.node_id}` 因高风险操作 `{first_apr.tool_name}` 暂停等待人工审批"
                    f"（approval_id={first_apr.approval_id}）"
                )
                return SubagentResult(
                    node_id=node.node_id,
                    status=NodeStatus.WAITING_APPROVAL,
                    summary=wait_summary,
                    output=wait_summary,
                    pending_approval_id=first_apr.approval_id,
                    skills_loaded=loaded_skills,
                    allowed_tools=allowed_tool_names,
                    tools_used=list(dict.fromkeys(tools_used)),
                    attempts=attempt,
                )
        else:
            # 达到最大步数仍未收敛，提取最后一条有效输出作为兜底
            for msg in reversed(messages):
                if isinstance(msg, (AIMessage, ToolMessage)):
                    candidate = _extract_text(msg.content).strip()
                    if candidate:
                        final_text = candidate
                        break

        cleaned_output, flags = extract_output_flags(final_text)
        output_artifact_id: Optional[str] = None
        output_for_blackboard = cleaned_output
        if self._memory_service is not None and len(cleaned_output) > self._artifact_offload_chars:
            output_for_blackboard, meta = await self._memory_service.offload_large_output(
                session_id=task.session_id,
                content=cleaned_output,
                source_tool=f"subagent:{node.node_id}",
                threshold_chars=self._artifact_offload_chars,
                run_id=sub_run_id,
                title=f"子节点 {node.title} 完整输出",
            )
            if meta is not None:
                output_artifact_id = meta.artifact_id

        summary_line = " ".join(cleaned_output.split())[:320] if cleaned_output else "节点执行完成（无正文输出）"
        await recorder.emit(
            event_type=EventType.AI_MESSAGE,
            summary=f"子节点 `{node.node_id}` 输出结论（{len(cleaned_output)} 字"
            + (f" · {usage_tracker.total_tokens} tok" if usage_tracker.has_real_usage else "")
            + "）",
            duration_ms=usage_tracker.total_llm_duration_ms,
            payload={
                "node_id": node.node_id,
                "content": summary_line,
                "run_usage": usage_tracker.to_payload(),
            },
        )
        return SubagentResult(
            node_id=node.node_id,
            status=NodeStatus.SUCCEEDED,
            summary=summary_line,
            output=output_for_blackboard,
            artifact_id=output_artifact_id,
            flags=flags,
            skills_loaded=loaded_skills,
            allowed_tools=allowed_tool_names,
            tools_used=list(dict.fromkeys(tools_used)),
            attempts=attempt,
        )
