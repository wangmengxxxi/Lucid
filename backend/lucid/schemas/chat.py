"""会话与对话接口 DTO 模型。"""

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .event import LucidEvent


class SessionCreateRequest(BaseModel):
    """创建新会话请求体。"""

    title: str = Field(default="新对话", min_length=1, max_length=120, description="会话标题")
    persona: str = Field(default="default", min_length=1, max_length=64, description="人设名称")


class SessionInfo(BaseModel):
    """会话元数据响应模型（支持普通聊天与定时任务专属会话分区）。"""

    session_id: str = Field(..., description="会话唯一标识")
    title: str = Field(..., description="会话标题")
    persona: str = Field(default="default", description="绑定的助手人设")
    session_type: Literal["chat", "task"] = Field(default="chat", description="会话分区：chat 普通对话 / task 定时任务")
    task_id: Optional[str] = Field(default=None, description="若为定时任务专属会话，关联对应 task_id")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ChatMessageDTO(BaseModel):
    """历史对话消息标准化视图。"""

    role: Literal["human", "ai", "tool", "system"] = Field(..., description="消息角色")
    content: str = Field(default="", description="消息文本内容")
    name: Optional[str] = Field(default=None, description="工具名（当 role=tool 时）")
    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list, description="AI 发起的工具调用列表"
    )
    run_id: Optional[str] = Field(default=None, description="所属执行链路 ID（可选）")
    artifact_id: Optional[str] = Field(default=None, description="关联大输出引用 ID（可选）")


class ChatRequest(BaseModel):
    """同步聊天请求体。"""

    content: str = Field(..., min_length=1, max_length=32000, description="用户输入内容")
    execution_mode: Literal["auto", "direct", "dag"] = Field(
        default="auto",
        description="执行路由模式：auto（主管家自升维）/ direct（强制单 Agent）/ dag（直通动态 DAG 编排）",
    )


class ChatResponse(BaseModel):
    """同步聊天响应体（含本轮 run_id、可选 dag_run_id、待审批 ID 列表与全部透明事件）。"""

    session_id: str = Field(..., description="所属会话 ID")
    run_id: str = Field(..., description="本轮执行链路 ID")
    reply: str = Field(..., description="AI 最终回复内容")
    dag_run_id: Optional[str] = Field(default=None, description="若本轮触发了动态 DAG 编排，返回对应轨迹 ID")
    pending_approvals: list[str] = Field(
        default_factory=list, description="若本轮命中高风险副作用操作，返回待人工确认的 approval_id 列表"
    )
    events: list[LucidEvent] = Field(
        default_factory=list, description="本轮执行产生的完整透明事件时间轴"
    )
