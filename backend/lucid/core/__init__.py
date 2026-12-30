"""Agent 核心领域层：模型工厂、状态与裁剪、人设构建、工具路由、LangGraph 状态图与内置工具。"""

from .approval_store import ApprovalStore, InMemoryApprovalStore, PostgresApprovalStore
from .dag_executor import DAGOrchestrator, create_delegate_dag_tool, evaluate_skip_condition
from .dag_store import DAGRunStore, InMemoryDAGRunStore, PostgresDAGRunStore
from .graph import build_agent_graph
from .guard import ApprovalGuard
from .llm_factory import (
    LLM_PROVIDER_PRESETS,
    build_openai_compatible_chat_model,
    create_chat_model,
    create_memory_chat_model,
    mask_api_key,
    resolve_effective_base_url,
    validate_base_url,
)
from .planner import DAGPlanner, PlanValidationError, build_capability_catalog, validate_task_plan
from .prompt_builder import PromptBuilder
from .state import (
    AgentState,
    estimate_messages_tokens,
    fold_old_tool_messages,
    split_into_turns,
    trim_context_messages,
)
from .subagent import SubagentRunner, assemble_scoped_tools, extract_output_flags
from .tool_router import RouteDecision, ToolRouter
from .tools import (
    get_builtin_tools,
    get_workspace_tool_descriptors,
    list_workspace_directory,
    normalize_workspace_dir,
    preview_workspace_file,
)

__all__ = [
    "AgentState",
    "ApprovalGuard",
    "ApprovalStore",
    "DAGOrchestrator",
    "DAGPlanner",
    "DAGRunStore",
    "InMemoryApprovalStore",
    "InMemoryDAGRunStore",
    "LLM_PROVIDER_PRESETS",
    "PlanValidationError",
    "PostgresApprovalStore",
    "PostgresDAGRunStore",
    "PromptBuilder",
    "RouteDecision",
    "SubagentRunner",
    "ToolRouter",
    "assemble_scoped_tools",
    "build_agent_graph",
    "build_capability_catalog",
    "build_openai_compatible_chat_model",
    "create_chat_model",
    "create_delegate_dag_tool",
    "create_memory_chat_model",
    "estimate_messages_tokens",
    "evaluate_skip_condition",
    "extract_output_flags",
    "fold_old_tool_messages",
    "get_builtin_tools",
    "get_workspace_tool_descriptors",
    "list_workspace_directory",
    "mask_api_key",
    "normalize_workspace_dir",
    "preview_workspace_file",
    "resolve_effective_base_url",
    "split_into_turns",
    "trim_context_messages",
    "validate_base_url",
    "validate_task_plan",
]
