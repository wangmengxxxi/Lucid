"""Phase 4B HITL 风险分级审批显式状态机 DTO 模型。"""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from .mcp import RiskLevel


class ApprovalStatus(StrEnum):
    """单条高风险审批记录的生命周期状态。"""

    PENDING = "pending"
    APPROVED = "approved"
    EDITED_AND_APPROVED = "edited_and_approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ApprovalDecision(StrEnum):
    """人工提交的审批裁决动作。"""

    APPROVE = "approve"
    EDIT_AND_APPROVE = "edit_and_approve"
    REJECT = "reject"


class ApprovalItem(BaseModel):
    """单条待审批/已裁决的高风险工具调用记录。"""

    approval_id: str = Field(default_factory=lambda: f"apr_{uuid4().hex[:12]}")
    session_id: str
    run_id: str
    parent_run_id: Optional[str] = None
    dag_run_id: Optional[str] = None
    node_id: Optional[str] = None
    tool_call_id: str = Field(default="")
    tool_name: str
    source: str = Field(default="mcp")
    server_name: Optional[str] = None
    risk_level: RiskLevel = Field(default=RiskLevel.EXTERNAL_SIDE_EFFECT)
    risk_reason: str = Field(default="")
    original_args: dict[str, Any] = Field(default_factory=dict)
    edited_args: Optional[dict[str, Any]] = Field(default=None)
    conflict_warnings: list[str] = Field(
        default_factory=list,
        description="联动 Phase 3 未决记忆冲突的预警提示列表",
    )
    status: ApprovalStatus = Field(default=ApprovalStatus.PENDING)
    decision_note: str = Field(default="")
    execution_status: Optional[str] = Field(default=None, description="批准执行后的状态：ok / error / skipped")
    execution_result: str = Field(default="")
    expires_at: datetime
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    resolved_at: Optional[datetime] = Field(default=None)

    @property
    def effective_args(self) -> dict[str, Any]:
        return self.edited_args if self.edited_args is not None else self.original_args


class ApprovalResolveRequest(BaseModel):
    """用户提交审批裁决请求体（支持修改参数后放行）。"""

    decision: ApprovalDecision = Field(..., description="approve / edit_and_approve / reject")
    edited_args: Optional[dict[str, Any]] = Field(
        default=None,
        description="当 decision=edit_and_approve 时必填，经目标工具 Pydantic Schema 二次校验后执行",
    )
    note: str = Field(default="", max_length=500, description="可选审批备注或拒绝原因")


class ApprovalResolveResult(BaseModel):
    """审批裁决与恢复执行的完整结果响应。"""

    approval: ApprovalItem
    executed: bool = False
    tool_output: str = Field(default="")
    followup_reply: str = Field(default="", description="批准/拒绝后写回会话的简短确认摘要")
    dag_status: Optional[str] = Field(default=None, description="若关联 DAG，返回恢复后的最新 DAG 状态")
    dag_run_id: Optional[str] = Field(default=None)
