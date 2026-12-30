"""会话与对话接口 DTO 模型。"""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from .event import LucidEvent

_SCOPE_SLUG_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff_-]+")


def derive_workspace_memory_scope(workspace_path: Optional[str]) -> str:
    """由本地工作区路径派生稳定、跨平台一致的项目记忆作用域标识（未绑定时为 'global'）。"""
    if not workspace_path or not workspace_path.strip():
        return "global"
    cleaned = workspace_path.strip().rstrip("\\/")
    if not cleaned:
        return "global"
    norm = os.path.normcase(os.path.normpath(cleaned))
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
    raw_name = Path(cleaned).name or "workspace"
    slug = _SCOPE_SLUG_RE.sub("-", raw_name).strip("-_")[:24] or "workspace"
    return f"project:{slug}_{digest}"


class SessionCreateRequest(BaseModel):
    """创建新会话请求体。"""

    title: str = Field(default="新对话", min_length=1, max_length=120, description="会话标题")
    persona: str = Field(default="default", min_length=1, max_length=64, description="人设名称")
    workspace_path: Optional[str] = Field(
        default=None,
        max_length=500,
        description="可选：绑定至本会话的本地工作区目录绝对路径",
    )


class SessionWorkspaceUpdateRequest(BaseModel):
    """绑定、切换或解除当前会话本地工作区目录请求体。"""

    workspace_path: Optional[str] = Field(
        default=None,
        max_length=500,
        description="新的本地工作区绝对路径；传 null 或空字符串表示解除绑定",
    )


class WorkspaceEntryDTO(BaseModel):
    """本地工作区目录树条目。"""

    name: str
    relative_path: str
    is_dir: bool
    size_bytes: Optional[int] = None


class WorkspaceTreeResponse(BaseModel):
    """本地工作区目录列表响应。"""

    workspace_path: str
    subdir: str = ""
    entries: list[WorkspaceEntryDTO] = Field(default_factory=list)
    truncated: bool = False


class WorkspaceFilePreviewDTO(BaseModel):
    """本地工作区文件内容预览响应。"""

    workspace_path: str
    relative_path: str
    start_line: int
    end_line: int
    total_lines: int
    content: str
    truncated: bool = False


class SessionInfo(BaseModel):
    """会话元数据响应模型（支持普通聊天与定时任务专属会话分区及本地工作区挂载）。"""

    session_id: str = Field(..., description="会话唯一标识")
    title: str = Field(..., description="会话标题")
    persona: str = Field(default="default", description="绑定的助手人设")
    session_type: Literal["chat", "task"] = Field(default="chat", description="会话分区：chat 普通对话 / task 定时任务")
    task_id: Optional[str] = Field(default=None, description="若为定时任务专属会话，关联对应 task_id")
    workspace_path: Optional[str] = Field(default=None, description="绑定至本会话的本地工作区根目录路径")
    memory_scope: str = Field(
        default="global",
        description="会话归属的记忆作用域（普通对话为 'global'，绑定本地目录后自动派生为 'project:<name>_<hash>'）",
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def _sync_memory_scope(self) -> "SessionInfo":
        self.memory_scope = derive_workspace_memory_scope(self.workspace_path)
        return self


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
