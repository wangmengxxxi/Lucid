"""Phase 4B 主动心跳定时调度器与离线过期策略 DTO 模型。"""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class TaskTriggerType(StrEnum):
    """定时任务触发模式。"""

    ONCE = "once"
    INTERVAL = "interval"
    CRON = "cron"


class MisfirePolicy(StrEnum):
    """电脑休眠/离线错过触发点时的过期策略。"""

    SKIP = "skip"
    RUN_ONCE = "run_once"
    NOTIFY_ONLY = "notify_only"


class ScheduledTaskItem(BaseModel):
    """持久化定时任务实体。"""

    task_id: str = Field(default_factory=lambda: f"task_{uuid4().hex[:12]}")
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    prompt: str = Field(..., min_length=1, max_length=8000, description="到点唤醒 Agent 执行的完整指令")
    trigger_type: TaskTriggerType
    cron_expr: Optional[str] = Field(default=None, description="标准 5 段 Cron（本地时区），如 '0 15 * * 1-5'")
    interval_seconds: Optional[int] = Field(default=None, ge=10, le=31536000)
    run_at: Optional[datetime] = Field(default=None, description="一次性任务触发时间")
    execution_mode: Literal["auto", "direct", "dag"] = Field(default="auto")
    memory_scope: str = Field(default="global", min_length=1, max_length=120)
    session_id: str = Field(..., description="绑定的展示会话 ID（循环任务专属会话 / 一次性提醒收件箱）")
    persona: str = Field(default="default", min_length=1, max_length=64)
    misfire_policy: MisfirePolicy = Field(default=MisfirePolicy.SKIP)
    misfire_grace_seconds: int = Field(default=300, ge=10, le=86400)
    enabled: bool = Field(default=True)
    next_run_at: Optional[datetime] = Field(default=None)
    last_run_at: Optional[datetime] = Field(default=None)
    last_status: Optional[str] = Field(default=None)
    last_summary: str = Field(default="")
    last_run_id: Optional[str] = Field(default=None)
    run_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TaskCreateRequest(BaseModel):
    """创建定时任务请求体。"""

    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    prompt: str = Field(..., min_length=1, max_length=8000)
    trigger_type: TaskTriggerType
    cron_expr: Optional[str] = Field(default=None)
    interval_seconds: Optional[int] = Field(default=None, ge=10, le=31536000)
    run_at: Optional[datetime] = Field(default=None)
    execution_mode: Literal["auto", "direct", "dag"] = Field(default="auto")
    memory_scope: str = Field(default="global", min_length=1, max_length=120)
    session_id: Optional[str] = Field(
        default=None,
        description="留空时自动分配：循环/Cron 绑定专属任务会话；一次性提醒归入「日程与提醒」收件箱",
    )
    persona: str = Field(default="default", min_length=1, max_length=64)
    misfire_policy: MisfirePolicy = Field(default=MisfirePolicy.SKIP)
    misfire_grace_seconds: int = Field(default=300, ge=10, le=86400)
    enabled: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_trigger_fields(self) -> "TaskCreateRequest":
        if self.trigger_type == TaskTriggerType.CRON and not (self.cron_expr and self.cron_expr.strip()):
            raise ValueError("trigger_type=cron 时必须提供 cron_expr（例如 '0 15 * * 1-5'）")
        if self.trigger_type == TaskTriggerType.INTERVAL and not self.interval_seconds:
            raise ValueError("trigger_type=interval 时必须提供 interval_seconds（>=10）")
        if self.trigger_type == TaskTriggerType.ONCE and self.run_at is None:
            raise ValueError("trigger_type=once 时必须提供 run_at 触发时间")
        return self


class TaskUpdateRequest(BaseModel):
    """更新或启停定时任务请求体。"""

    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=500)
    prompt: Optional[str] = Field(default=None, min_length=1, max_length=8000)
    cron_expr: Optional[str] = Field(default=None)
    interval_seconds: Optional[int] = Field(default=None, ge=10, le=31536000)
    run_at: Optional[datetime] = Field(default=None)
    execution_mode: Optional[Literal["auto", "direct", "dag"]] = None
    memory_scope: Optional[str] = Field(default=None, min_length=1, max_length=120)
    misfire_policy: Optional[MisfirePolicy] = None
    misfire_grace_seconds: Optional[int] = Field(default=None, ge=10, le=86400)
    enabled: Optional[bool] = None


class TaskTriggerResult(BaseModel):
    """单次定时任务执行/过期处置结果。"""

    task_id: str
    task_name: str
    session_id: str
    run_id: Optional[str] = None
    dag_run_id: Optional[str] = None
    status: str
    summary: str = Field(default="")
    pending_approvals: list[str] = Field(default_factory=list)
    episode_id: Optional[str] = Field(default=None)
    notified: bool = False
    next_run_at: Optional[datetime] = None


class SchedulerTickReport(BaseModel):
    """单次心跳巡检报告。"""

    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    due_count: int = 0
    results: list[TaskTriggerResult] = Field(default_factory=list)
