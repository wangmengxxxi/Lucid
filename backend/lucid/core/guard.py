"""HITL 风险分级审批拦截器（Guard）：统一护卫单 Agent 与 DAG 子节点的副作用操作并联动记忆冲突预警。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
from typing import TYPE_CHECKING, Any, Optional

from lucid.mcp import ToolDescriptor
from lucid.observability import RunEventRecorder, redact_value
from lucid.schemas import ApprovalItem, ApprovalStatus, EventType, RiskLevel

from .approval_store import ApprovalStore

if TYPE_CHECKING:
    from lucid.scheduler.notifier import DesktopNotifier

logger = logging.getLogger("lucid.core.guard")


class ApprovalGuard:
    """按工具风险等级执行 AUTO 放行或 CONFIRM 拦截挂起，并联动 Phase 3 未决记忆冲突警示。"""

    def __init__(
        self,
        *,
        approval_store: ApprovalStore,
        memory_service: Optional[Any] = None,
        notifier: Optional[DesktopNotifier] = None,
        confirm_local_write: bool = True,
        expire_hours: int = 24,
    ) -> None:
        self._store = approval_store
        self._memory_service = memory_service
        self._notifier = notifier
        self._confirm_local_write = confirm_local_write
        self._expire_hours = max(1, expire_hours)

    def requires_approval(self, desc: ToolDescriptor) -> tuple[bool, str]:
        """判断指定工具是否必须经过人工确认（返回 (是否需要审批, 风险原因)）。"""
        if desc.risk_level == RiskLevel.EXTERNAL_SIDE_EFFECT:
            return True, f"工具 `{desc.name}` 属于外部副作用动作（如发邮件/外部写入），必须经人工审批确认。"
        if desc.risk_level == RiskLevel.WRITE and self._confirm_local_write:
            return True, f"工具 `{desc.name}` 会修改本地文件或状态，按安全策略需人工确认。"
        return False, ""

    async def intercept_if_needed(
        self,
        *,
        desc: ToolDescriptor,
        tool_args: dict[str, Any],
        tool_call_id: str,
        session_id: str,
        run_id: str,
        parent_run_id: Optional[str] = None,
        dag_run_id: Optional[str] = None,
        node_id: Optional[str] = None,
        memory_scope: Optional[str] = None,
        recorder: Optional[RunEventRecorder] = None,
    ) -> Optional[ApprovalItem]:
        """若工具命中风险分级拦截策略，持久化 pending 审批单、发射透明事件并推送桌面通知；否则返回 None。"""
        need_confirm, reason = self.requires_approval(desc)
        if not need_confirm:
            return None

        conflict_warnings = await self._detect_related_memory_conflicts(
            tool_args, memory_scope=memory_scope
        )
        now = datetime.now(timezone.utc)
        item = ApprovalItem(
            session_id=session_id,
            run_id=run_id,
            parent_run_id=parent_run_id,
            dag_run_id=dag_run_id,
            node_id=node_id,
            tool_call_id=tool_call_id,
            tool_name=desc.name,
            source=desc.source,
            server_name=desc.server_name,
            risk_level=desc.risk_level,
            risk_reason=reason,
            original_args=dict(tool_args or {}),
            conflict_warnings=conflict_warnings,
            status=ApprovalStatus.PENDING,
            expires_at=now + timedelta(hours=self._expire_hours),
            created_at=now,
        )
        saved = await self._store.create(item)

        if recorder is not None:
            warn_suffix = f"（含 {len(conflict_warnings)} 条记忆冲突警示）" if conflict_warnings else ""
            await recorder.emit(
                event_type=EventType.APPROVAL_REQUIRED,
                node_id=node_id,
                summary=f"高风险操作 `{desc.name}` 已暂停等待人工审批（{saved.approval_id}）{warn_suffix}",
                payload={
                    "approval_id": saved.approval_id,
                    "tool": desc.name,
                    "source": desc.source,
                    "server_name": desc.server_name,
                    "risk_level": desc.risk_level.value,
                    "risk_reason": reason,
                    "args": redact_value(saved.original_args),
                    "conflict_warnings": conflict_warnings,
                    "dag_run_id": dag_run_id,
                    "node_id": node_id,
                    "expires_at": saved.expires_at.isoformat(),
                },
            )

        if self._notifier is not None:
            notify_msg = f"工具 `{desc.raw_name or desc.name}` 正在等待你的审批（ID: {saved.approval_id}）。"
            if conflict_warnings:
                notify_msg += f" ⚠️ 发现记忆冲突：{conflict_warnings[0][:90]}"
            await self._notifier.notify(
                title="Lucid 待人工审批提醒",
                message=notify_msg,
                tag="approval_required",
            )

        return saved

    async def _detect_related_memory_conflicts(
        self, tool_args: dict[str, Any], *, memory_scope: Optional[str] = None
    ) -> list[str]:
        """联动 Phase 3 记忆冲突库：按当前会话作用域（项目 + 全局）检索，若高风险工具入参命中未决冲突则自动挂载高危警告。"""
        if self._memory_service is None or not tool_args:
            return []
        try:
            clean_scope = memory_scope.strip() if memory_scope and memory_scope.strip() else None
            if clean_scope:
                scopes = ["global"] if clean_scope == "global" else [clean_scope, "global"]
                conflicts = await self._memory_service.list_conflicts(scopes=scopes)
            else:
                conflicts = await self._memory_service.list_conflicts()
        except Exception as exc:
            logger.debug("扫描待审记忆冲突跳过：%s", exc)
            return []
        if not conflicts:
            return []

        args_blob = json.dumps(tool_args, ensure_ascii=False).lower()
        warnings: list[str] = []
        for c in conflicts:
            entity = c.proposal.entity.strip()
            old_val = c.existing.value.strip() if c.existing else ""
            new_val = c.proposal.value.strip()
            matched = (
                (len(entity) >= 2 and entity.lower() in args_blob)
                or (len(old_val) >= 3 and old_val.lower() in args_blob)
                or (len(new_val) >= 3 and new_val.lower() in args_blob)
            )
            if matched:
                warnings.append(
                    f"记忆冲突警示：{entity}.{c.proposal.key} 当前生效值为「{old_val or '未知'}」，"
                    f"但存在待确认新值「{new_val}」（proposal_id={c.proposal.fact_id}），放行前请核对参数！"
                )
        return warnings

    @staticmethod
    def build_pending_tool_message(approval: ApprovalItem) -> str:
        """构造发回给 LLM 的挂起占位 ToolMessage（防止模型重复重试该高危工具）。"""
        args_preview = json.dumps(redact_value(approval.original_args), ensure_ascii=False)
        lines = [
            f"[等待人工审批 | approval_id={approval.approval_id}]",
            f"- 拦截工具：{approval.tool_name}（风险等级：{approval.risk_level.value}）",
            f"- 原因：{approval.risk_reason}",
            f"- 待审参数：{args_preview}",
        ]
        if approval.conflict_warnings:
            lines.append("- ⚠️ 记忆冲突警示：" + "；".join(approval.conflict_warnings))
        lines.append(
            "- 行动指引：该副作用操作已提交审批卡片暂停等待用户决定（支持批准、修改参数后批准或拒绝）。"
            "请清晰向用户展示待确认的关键参数与审批 ID，严禁重复调用该工具。"
        )
        return "\n".join(lines)
