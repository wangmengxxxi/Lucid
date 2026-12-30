"""HITL 风险审批业务编排服务：处理 approve / edit_and_approve（含 Schema 二次校验）/ reject 与单 Agent/DAG 精准恢复。"""

import asyncio
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Callable, Optional, Sequence
from uuid import uuid4

from langchain_core.messages import AIMessage
from pydantic import ValidationError

from lucid.core.approval_store import ApprovalStore
from lucid.mcp import ToolDescriptor
from lucid.memory import MessageStore
from lucid.observability import AuditEventStore, EventBus, RunEventRecorder, redact_value
from lucid.scheduler.notifier import DesktopNotifier
from lucid.schemas import (
    ApprovalDecision,
    ApprovalItem,
    ApprovalResolveResult,
    ApprovalStatus,
    ChatMessageDTO,
    EventType,
    RunStatus,
)

logger = logging.getLogger("lucid.service.approval")


class ApprovalNotFoundError(LookupError):
    """审批记录不存在异常。"""


def _extract_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(raw) if raw is not None else ""


class ApprovalService:
    """编排审批查询、参数二次校验、实际工具放行执行、单 Agent 上下文回写与 DAG 节点级恢复。"""

    def __init__(
        self,
        *,
        approval_store: ApprovalStore,
        tools_provider: Callable[[], Sequence[ToolDescriptor]],
        event_bus: EventBus,
        audit_store: AuditEventStore,
        message_store: Optional[MessageStore] = None,
        memory_service: Optional[Any] = None,
        dag_orchestrator: Optional[Any] = None,
        graph: Optional[Any] = None,
        run_store: Optional[Any] = None,
        session_store: Optional[Any] = None,
        notifier: Optional[DesktopNotifier] = None,
        artifact_offload_chars: int = 3000,
    ) -> None:
        self._store = approval_store
        self._tools_provider = tools_provider
        self._event_bus = event_bus
        self._audit_store = audit_store
        self._message_store = message_store
        self._memory_service = memory_service
        self._dag_orchestrator = dag_orchestrator
        self._graph = graph
        self._run_store = run_store
        self._session_store = session_store
        self._notifier = notifier
        self._artifact_offload_chars = artifact_offload_chars

    async def list_approvals(
        self,
        *,
        status: Optional[ApprovalStatus] = None,
        session_id: Optional[str] = None,
        dag_run_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[ApprovalItem]:
        return await self._store.list_approvals(
            status=status,
            session_id=session_id,
            dag_run_id=dag_run_id,
            limit=limit,
        )

    async def get_approval(self, approval_id: str) -> ApprovalItem:
        item = await self._store.get(approval_id)
        if item is None:
            raise ApprovalNotFoundError(f"未找到审批记录：`{approval_id}`")
        return item

    async def resolve(
        self,
        approval_id: str,
        *,
        decision: ApprovalDecision,
        edited_args: Optional[dict[str, Any]] = None,
        note: str = "",
    ) -> ApprovalResolveResult:
        """裁决一条 pending 审批单，并视裁决结果精准执行工具与恢复对应单 Agent 会话或 DAG 节点。"""
        approval = await self.get_approval(approval_id)
        if approval.status == ApprovalStatus.EXPIRED:
            raise ValueError(f"审批单 `{approval_id}` 已超过有效期自动失效，请重新发起操作。")
        if approval.status != ApprovalStatus.PENDING:
            raise ValueError(f"审批单 `{approval_id}` 当前状态为 `{approval.status.value}`，不可重复裁决。")

        resolve_run_id = f"apr_{uuid4().hex[:10]}"
        recorder = RunEventRecorder(
            session_id=approval.session_id,
            run_id=resolve_run_id,
            parent_run_id=approval.parent_run_id or approval.run_id,
            node_id=approval.node_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )

        # ---------- 分支 1：用户拒绝 ----------
        if decision == ApprovalDecision.REJECT:
            reason = note.strip() or "用户拒绝执行该高风险操作"
            # H5: 先原子抢占审批单，再写终态，避免与并发批准竞争
            claimed = await self._store.claim_pending(approval_id)
            if claimed is None:
                raise ValueError(f"审批单 `{approval_id}` 正在处理或已裁决，不可重复操作。")
            updated = await self._store.update_resolution(
                approval_id,
                status=ApprovalStatus.REJECTED,
                decision_note=reason,
                execution_status="skipped",
                execution_result=reason,
            )
            if updated is None:
                raise ValueError(f"审批单 `{approval_id}` 已失效或不可重复裁决。")
            await recorder.emit(
                event_type=EventType.APPROVAL_RESOLVED,
                node_id=approval.node_id,
                summary=f"审批 `{approval_id}` 已被用户拒绝（工具 `{approval.tool_name}` 未执行）",
                payload={
                    "approval_id": approval_id,
                    "decision": decision.value,
                    "tool": approval.tool_name,
                    "note": reason,
                },
            )
            followup = f"已按你的决定取消执行 `{approval.tool_name}`（审批单 `{approval_id}`，原因：{reason}）。"
            dag_status = await self._sync_post_resolution(
                approval=updated,
                approved=False,
                final_args=approval.original_args,
                tool_output=reason,
                followup_reply=followup,
                resolve_run_id=resolve_run_id,
                recorder=recorder,
            )
            return ApprovalResolveResult(
                approval=updated,
                executed=False,
                tool_output="",
                followup_reply=followup,
                dag_status=dag_status,
                dag_run_id=approval.dag_run_id,
            )

        # ---------- 分支 2：批准或修改参数后批准 ----------
        desc = self._find_tool_descriptor(approval.tool_name)
        if desc is None:
            raise ValueError(f"工具 `{approval.tool_name}` 当前未注册或所属 MCP 服务已断开，无法放行执行。")

        if decision == ApprovalDecision.EDIT_AND_APPROVE:
            if edited_args is None or not isinstance(edited_args, dict):
                raise ValueError("选择 edit_and_approve 时必须提供修改后的 edited_args 参数对象。")
            final_args = self._validate_tool_args(desc, edited_args)
            target_status = ApprovalStatus.EDITED_AND_APPROVED
        else:
            final_args = self._validate_tool_args(desc, approval.original_args)
            target_status = ApprovalStatus.APPROVED

        # H5: 参数校验通过后，先通过数据库原子抢占审批单，彻底杜绝并发双击/重放导致高危副作用重复执行
        claimed = await self._store.claim_pending(approval_id)
        if claimed is None:
            raise ValueError(f"审批单 `{approval_id}` 正在执行或已完成裁决，不可重复放行。")

        await recorder.emit(
            event_type=EventType.APPROVAL_RESOLVED,
            node_id=approval.node_id,
            summary=(
                f"审批 `{approval_id}` 已{'修改参数后' if decision == ApprovalDecision.EDIT_AND_APPROVE else ''}批准，"
                f"开始放行执行 `{approval.tool_name}`"
            ),
            payload={
                "approval_id": approval_id,
                "decision": decision.value,
                "tool": approval.tool_name,
                "original_args": redact_value(approval.original_args),
                "final_args": redact_value(final_args),
                "edited": decision == ApprovalDecision.EDIT_AND_APPROVE,
                "note": note.strip(),
            },
        )

        # 实际执行目标工具（记录标准 TOOL_CALL 与 TOOL_RESULT 事件）
        await recorder.emit(
            event_type=EventType.TOOL_CALL,
            node_id=approval.node_id,
            summary=f"人工审批放行调用 `{desc.name}`",
            payload={
                "approval_id": approval_id,
                "tool": desc.name,
                "source": desc.source,
                "server_name": desc.server_name,
                "risk_level": desc.risk_level.value,
                "args": final_args,
            },
        )

        started = time.perf_counter()
        invoke_config: dict[str, Any] = {
            "configurable": {
                "thread_id": approval.session_id,
                "run_id": resolve_run_id,
            }
        }
        if self._session_store is not None:
            try:
                sess_info = await self._session_store.get(approval.session_id)
                if sess_info is not None:
                    if sess_info.workspace_path:
                        invoke_config["configurable"]["workspace_path"] = sess_info.workspace_path
                    if sess_info.memory_scope:
                        invoke_config["configurable"]["memory_scope"] = sess_info.memory_scope
            except Exception:
                pass
        try:
            raw_out = await asyncio.wait_for(
                desc.tool.ainvoke(final_args, config=invoke_config), timeout=desc.timeout_sec
            )
            output_text = _extract_text(raw_out)
            exec_status = "error" if output_text.startswith("[MCP Tool Error]") else "ok"
        except asyncio.TimeoutError:
            exec_status = "error"
            output_text = f"工具 `{desc.name}` 放行执行超时（超过 {desc.timeout_sec} 秒）。"
        except Exception as exc:
            exec_status = "error"
            output_text = f"工具 `{desc.name}` 放行执行异常：{exc}"
        dur_ms = int((time.perf_counter() - started) * 1000)

        artifact_id: Optional[str] = None
        display_output = output_text
        if (
            self._memory_service is not None
            and exec_status == "ok"
            and len(output_text) > self._artifact_offload_chars
        ):
            display_output, meta = await self._memory_service.offload_large_output(
                session_id=approval.session_id,
                content=output_text,
                source_tool=desc.name,
                threshold_chars=self._artifact_offload_chars,
                run_id=resolve_run_id,
            )
            if meta is not None:
                artifact_id = meta.artifact_id

        res_payload: dict[str, Any] = {
            "approval_id": approval_id,
            "tool": desc.name,
            "source": desc.source,
            "server_name": desc.server_name,
            "status": exec_status,
            "result": display_output,
        }
        if artifact_id:
            res_payload["artifact_id"] = artifact_id
            res_payload["offloaded"] = True

        await recorder.emit(
            event_type=EventType.TOOL_RESULT,
            node_id=approval.node_id,
            summary=f"审批放行工具 `{desc.name}` {'执行成功' if exec_status == 'ok' else '执行失败'}（{dur_ms}ms）",
            duration_ms=dur_ms,
            payload=res_payload,
        )

        updated = await self._store.update_resolution(
            approval_id,
            status=target_status,
            edited_args=final_args if decision == ApprovalDecision.EDIT_AND_APPROVE else None,
            decision_note=note.strip(),
            execution_status=exec_status,
            execution_result=display_output,
        )
        assert updated is not None

        edit_tag = "用户修改参数后批准执行" if decision == ApprovalDecision.EDIT_AND_APPROVE else "用户批准执行"
        sanitized_final = json.dumps(redact_value(final_args), ensure_ascii=False)
        followup = (
            f"[{edit_tag} | approval_id={approval_id}] 工具 `{desc.name}` "
            f"{'执行成功' if exec_status == 'ok' else '执行失败'}。\n"
            f"- 实际入参：{sanitized_final}\n"
            f"- 执行结果：{display_output[:1200]}"
        )

        dag_status = await self._sync_post_resolution(
            approval=updated,
            approved=(exec_status == "ok"),
            final_args=final_args,
            tool_output=display_output,
            followup_reply=followup,
            resolve_run_id=resolve_run_id,
            recorder=recorder,
            exec_status=exec_status,
        )

        if self._notifier is not None:
            await self._notifier.notify(
                title="Lucid 审批操作已执行",
                message=f"工具 `{desc.raw_name or desc.name}` {'执行成功' if exec_status == 'ok' else '执行失败'}。",
                tag="approval_executed",
            )

        return ApprovalResolveResult(
            approval=updated,
            executed=True,
            tool_output=display_output,
            followup_reply=followup,
            dag_status=dag_status,
            dag_run_id=approval.dag_run_id,
        )

    async def _sync_post_resolution(
        self,
        *,
        approval: ApprovalItem,
        approved: bool,
        final_args: dict[str, Any],
        tool_output: str,
        followup_reply: str,
        resolve_run_id: str,
        recorder: RunEventRecorder,
        exec_status: str = "ok",
    ) -> Optional[str]:
        """将审批执行结果写回会话历史与工作上下文，并在关联 DAG 时恢复推进剩余下游节点。"""
        dag_status: Optional[str] = None
        if approval.dag_run_id and approval.node_id and self._dag_orchestrator is not None:
            session_memory_scope: Optional[str] = None
            session_workspace_path: Optional[str] = None
            if self._session_store is not None:
                try:
                    sess_info = await self._session_store.get(approval.session_id)
                    if sess_info is not None:
                        session_memory_scope = sess_info.memory_scope
                        session_workspace_path = sess_info.workspace_path
                except Exception:
                    pass
            resumed = await self._dag_orchestrator.resume_after_approval(
                dag_run_id=approval.dag_run_id,
                node_id=approval.node_id,
                approval=approval,
                approved=approved,
                exec_status=exec_status,
                final_args=final_args,
                tool_output=tool_output,
                memory_scope=session_memory_scope,
                workspace_path=session_workspace_path,
                recorder=recorder,
            )
            if resumed is not None:
                dag_status = resumed.status.value
                followup_reply = f"{followup_reply}\n\n{resumed.final_summary}"

        # 将真实执行结果（含用户改后参数）同步回写到会话全量消息表与 Checkpoint，保证后续对话上下文一致
        if self._message_store is not None:
            await self._message_store.append_many(
                approval.session_id,
                [ChatMessageDTO(role="ai", content=followup_reply, run_id=resolve_run_id)],
                run_id=resolve_run_id,
            )
        if self._graph is not None and hasattr(self._graph, "aupdate_state"):
            try:
                await self._graph.aupdate_state(
                    {"configurable": {"thread_id": approval.session_id}},
                    {"messages": [AIMessage(content=followup_reply)]},
                    as_node="agent",
                )
            except Exception:
                logger.debug("审批结果同步至 Checkpoint 跳过 session_id=%s", approval.session_id, exc_info=True)

        # B8: 同步更新关联的 lucid_runs 状态，避免审批完成后运行记录永久滞留在 waiting_approval
        if self._run_store is not None:
            target_run_id = approval.parent_run_id or approval.run_id
            try:
                run_rec = await self._run_store.get(target_run_id)
                if run_rec is not None and run_rec.status == RunStatus.WAITING_APPROVAL:
                    remaining = [aid for aid in run_rec.pending_approvals if aid != approval.approval_id]
                    run_rec.pending_approvals = remaining
                    if not remaining:
                        run_rec.status = (
                            RunStatus.WAITING_APPROVAL
                            if dag_status == "waiting_approval"
                            else RunStatus.COMPLETED
                        )
                        run_rec.completed_at = datetime.now(timezone.utc)
                        run_rec.progress_summary = (
                            "审批操作已放行并完成"
                            if approved
                            else "审批操作已处理完毕"
                        )
                    else:
                        run_rec.progress_summary = f"还有 {len(remaining)} 项敏感操作等待确认"
                    await self._run_store.save(run_rec)
            except Exception:
                logger.debug("同步审批结果至 RunStore 跳过 run_id=%s", target_run_id, exc_info=True)

        return dag_status

    def _find_tool_descriptor(self, tool_name: str) -> Optional[ToolDescriptor]:
        for desc in self._tools_provider():
            if desc.name == tool_name or desc.raw_name == tool_name:
                return desc
        return None

    @staticmethod
    def _validate_tool_args(desc: ToolDescriptor, args: dict[str, Any]) -> dict[str, Any]:
        """复用工具原装 Pydantic args_schema 执行严格二次校验，防改参破坏字段类型或漏必填项。"""
        schema = getattr(desc.tool, "args_schema", None)
        if schema is None or not hasattr(schema, "model_validate"):
            return dict(args)
        try:
            validated = schema.model_validate(args)
            return validated.model_dump(exclude_none=True)
        except ValidationError as exc:
            err_lines = [
                f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', '')}"
                for err in exc.errors()[:5]
            ]
            raise ValueError(f"工具 `{desc.name}` 参数校验失败：" + "；".join(err_lines)) from exc
