"""全链路透明可观测事件契约（前后端共享的核心数据结构）。"""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class EventType(StrEnum):
    """透明事件标准类型枚举。"""

    LLM_INPUT = "llm_input"
    MEMORY_RECALL = "memory_recall"
    SKILL_LOADED = "skill_loaded"
    TOOL_ROUTED = "tool_routed"
    TOOL_CALL = "tool_call"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_RESOLVED = "approval_resolved"
    TOOL_RESULT = "tool_result"
    AI_MESSAGE = "ai_message"
    SYSTEM_ACTION = "system_action"
    # Phase 4A: 动态 DAG 多 Agent 编排事件
    DAG_PLAN_CREATED = "dag_plan_created"
    DAG_NODE_STARTED = "dag_node_started"
    DAG_NODE_COMPLETED = "dag_node_completed"
    DAG_REPLANNED = "dag_replanned"


class MemoryRecallItem(BaseModel):
    """单条召回记忆的透明引用项，前端可据此直接定位并纠错。"""

    memory_id: str = Field(..., min_length=1, description="记忆主键 ID，供页面一键编辑/删除")
    source: str = Field(..., min_length=1, description="记忆来源（profile / fact / episode）")
    snippet: str = Field(..., min_length=1, description="召回内容摘要")
    score: Optional[float] = Field(default=None, ge=0.0, description="相关性评分（可选）")
    entity: Optional[str] = Field(default=None, description="关联主体（可选）")
    has_conflict: bool = Field(default=False, description="是否存在待审核的冲突变更提案")
    conflict_hint: Optional[str] = Field(default=None, description="冲突简短说明（供前端高亮）")


class LucidEvent(BaseModel):
    """单条透明可观测事件（同时支撑实时 WebSocket 推送与历史 PG 回放）。"""

    event_id: str = Field(
        default_factory=lambda: uuid4().hex,
        description="事件唯一标识",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="事件产生时间（UTC）",
    )
    event_type: EventType = Field(..., description="标准事件类型")

    # 链路追踪字段：确保前端能按 run_id 精准挂接到对应消息并联动右栏 X-Ray 面板
    session_id: str = Field(..., min_length=1, description="所属会话 ID")
    run_id: str = Field(..., min_length=1, description="单次请求或后台任务的执行链路 ID")
    step_index: int = Field(default=0, ge=0, description="同一 run_id 内的递增步骤序号")
    parent_run_id: Optional[str] = Field(
        default=None, description="父链路 ID（用于子 Agent 或定时任务关联）"
    )
    node_id: Optional[str] = Field(
        default=None, description="DAG 节点标识（Phase 4 多 Agent 编排启用）"
    )
    duration_ms: Optional[int] = Field(
        default=None, ge=0, description="当前步骤耗时（毫秒，可选）"
    )

    # 双视图展示字段：人话摘要给中栏胶囊，原始详情给右栏深度检视
    summary: str = Field(..., min_length=1, description="一句话人类可读摘要")
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="脱敏后的结构化详情（如工具入参、返回预览、召回记忆列表、Token 统计）",
    )
