"""后台长任务运行态 DTO 模型（支持断线重连、运行中插话纠偏与重启断点续跑）。"""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class RunStatus(StrEnum):
    """单次执行（短对话或后台长任务）的显式生命周期状态机。"""

    QUEUED = "queued"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    PAUSED_INTERRUPTED = "paused_interrupted"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SteerNote(BaseModel):
    """用户在任务运行中途追加的一条纠偏或补充指令。"""

    note_id: str = Field(..., description="插话记录 ID")
    content: str = Field(..., min_length=1, description="用户补充指令正文")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RunRecord(BaseModel):
    """持久化于 PostgreSQL `lucid_runs` 的后台执行运行态快照。"""

    run_id: str = Field(..., description="执行唯一 ID")
    session_id: str = Field(..., description="归属会话 ID")
    status: RunStatus = Field(default=RunStatus.QUEUED, description="当前状态")
    prompt: str = Field(..., description="触发本轮执行的用户原始目标")
    execution_mode: Literal["auto", "direct", "dag"] = Field(default="auto")
    dag_run_id: Optional[str] = Field(default=None, description="关联的动态 DAG 运行 ID")
    progress_summary: str = Field(default="", description="面向用户的实时一句话进度")
    partial_reply: str = Field(default="", description="已流式生成的增量正文（供断线重连恢复）")
    final_reply: str = Field(default="", description="完成后的最终正文")
    error_message: Optional[str] = Field(default=None, description="失败或中断原因")
    steer_notes: list[SteerNote] = Field(default_factory=list, description="运行中途用户追加的纠偏指令")
    pending_approvals: list[str] = Field(default_factory=list, description="关联挂起审批 ID")
    duration_ms: Optional[int] = Field(default=None, ge=0, description="累计墙钟耗时（毫秒）")
    heartbeat_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RunSteerRequest(BaseModel):
    """运行中途追加补充/纠偏指令请求。"""

    instruction: str = Field(..., min_length=1, max_length=4000, description="补充或纠偏内容")


class RunResumeRequest(BaseModel):
    """从断点续跑中断任务时的可选附加说明。"""

    note: str = Field(default="", max_length=2000, description="续跑时可选附加说明")
