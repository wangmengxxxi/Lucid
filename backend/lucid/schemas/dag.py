"""Phase 4A 动态 DAG 多 Agent 编排、子 Agent 通信信封与执行轨迹持久化 DTO 模型。"""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class FailurePolicy(StrEnum):
    """单节点执行失败时的处理策略。"""

    RETRY = "retry"
    SKIP_DEGRADE = "skip_degrade"
    FAIL_FAST = "fail_fast"
    REPLAN = "replan"


class NodeStatus(StrEnum):
    """DAG 单个子节点的生命周期状态（预留 waiting_approval 衔接 Phase 4B）。"""

    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


class DAGRunStatus(StrEnum):
    """整个 DAG 执行实例的状态。"""

    PLANNING = "planning"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    SUCCEEDED = "succeeded"
    PARTIAL_SUCCEEDED = "partial_succeeded"
    FAILED = "failed"


class PlanNode(BaseModel):
    """Planner 生成的单个 DAG 任务节点声明。"""

    node_id: str = Field(..., min_length=1, max_length=64, description="图内唯一节点 ID，如 n1_codex_review")
    title: str = Field(..., min_length=1, max_length=120, description="人类可读节点标题")
    goal: str = Field(..., min_length=1, max_length=2000, description="该节点的清晰目标与产出要求")
    depends_on: list[str] = Field(default_factory=list, description="前置依赖节点 ID 列表")
    skills: list[str] = Field(default_factory=list, description="显式预装的 Skill 名称列表（按优先级顺序）")
    tool_scopes: list[str] = Field(
        default_factory=list,
        description="最小权限工具白名单（MCP server 名、raw_name 或完整工具名）",
    )
    input_refs: list[str] = Field(
        default_factory=list,
        description="需要引用的上游节点 ID 列表（默认注入所有 depends_on 上游输出）",
    )
    skip_if_upstream_flag: Optional[str] = Field(
        default=None,
        description="动态条件跳过表达式，如 'n1.high_risk_count==0' 或 'n1.skip_notify==true'",
    )
    on_failure: FailurePolicy = Field(default=FailurePolicy.RETRY, description="节点失败策略")
    max_retries: int = Field(default=1, ge=0, le=3, description="允许的最大自动重试次数")
    timeout_sec: Optional[int] = Field(default=None, ge=5, le=600, description="可选单节点超时覆盖（秒）")


class TaskPlan(BaseModel):
    """Planner 生成的完整强类型 DAG 执行计划。"""

    plan_id: str = Field(default_factory=lambda: f"plan_{uuid4().hex[:10]}")
    goal: str = Field(..., min_length=1, max_length=4000, description="总体任务目标")
    rationale: str = Field(default="", max_length=1000, description="规划思路简述（透明展示给用户）")
    nodes: list[PlanNode] = Field(default_factory=list, description="DAG 节点列表")
    replan_count: int = Field(default=0, ge=0, description="当前计划已发生的局部重规划次数")


class SubagentTask(BaseModel):
    """进程内主从委派信封：发往隔离态子 Agent 的强类型输入。"""

    dag_run_id: str
    parent_run_id: str
    session_id: str
    node: PlanNode
    overall_goal: str = Field(default="")
    upstream_outputs: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="上游前置节点的黑板精炼摘要与 artifact_id 引用",
    )
    recalled_memory: str = Field(default="", description="前置召回的相关只读长期记忆")
    memory_scope: Optional[str] = Field(default=None)
    workspace_path: Optional[str] = Field(default=None, description="归属会话挂载的本地工作区根目录")


class SubagentResult(BaseModel):
    """进程内子 Agent 回传信封：写入共享黑板的强类型结果。"""

    node_id: str
    status: NodeStatus = Field(default=NodeStatus.SUCCEEDED)
    summary: str = Field(default="", description="精炼结论摘要（供下游节点与主管家快速消费）")
    output: str = Field(default="", description="完整结构化输出（超长时自动转为引用卡片）")
    artifact_id: Optional[str] = Field(default=None, description="大产出落盘后的 Artifact ID")
    flags: dict[str, Any] = Field(
        default_factory=dict,
        description="结构化状态标志（供下游 skip_if_upstream_flag 条件判断，如 {'high_risk_count': 0}）",
    )
    error: Optional[str] = Field(default=None)
    pending_approval_id: Optional[str] = Field(default=None)
    skills_loaded: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    duration_ms: int = Field(default=0, ge=0)
    attempts: int = Field(default=1, ge=0)


class DAGNodeRecord(BaseModel):
    """持久化与前端可视化展示用的单节点实时快照。"""

    node_id: str
    title: str
    goal: str
    depends_on: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    tool_scopes: list[str] = Field(default_factory=list)
    status: NodeStatus = Field(default=NodeStatus.PENDING)
    summary: str = Field(default="")
    artifact_id: Optional[str] = Field(default=None)
    flags: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = Field(default=None)
    pending_approval_id: Optional[str] = Field(default=None)
    allowed_tools: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    attempts: int = Field(default=0, ge=0)
    duration_ms: Optional[int] = Field(default=None, ge=0)
    started_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)


class DAGRunRecord(BaseModel):
    """完整的 DAG 执行轨迹与共享黑板快照（存入 PG lucid_dag_runs）。"""

    dag_run_id: str = Field(default_factory=lambda: f"dag_{uuid4().hex[:12]}")
    session_id: str
    run_id: str
    goal: str
    status: DAGRunStatus = Field(default=DAGRunStatus.PLANNING)
    plan: TaskPlan
    nodes: dict[str, DAGNodeRecord] = Field(default_factory=dict)
    blackboard: dict[str, dict[str, Any]] = Field(default_factory=dict)
    final_summary: str = Field(default="")
    replan_count: int = Field(default=0, ge=0)
    duration_ms: Optional[int] = Field(default=None, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PlanPreviewRequest(BaseModel):
    """仅预览 Planner 规划结果与静态拓扑校验的请求体（不执行任何工具）。"""

    goal: str = Field(..., min_length=1, max_length=4000, description="任务目标描述")
    context_summary: str = Field(default="", max_length=4000, description="可选背景摘要")


class PlanPreviewResponse(BaseModel):
    """Planner 预览响应：返回合法计划、拓扑序、最大深度与规划期可见能力摘要。"""

    plan: TaskPlan
    topo_order: list[str]
    max_depth: int
    capability_catalog: str
