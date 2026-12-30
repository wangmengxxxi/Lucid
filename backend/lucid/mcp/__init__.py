"""原生 MCP 接入层：声明式配置、环境变量清洗、连接池、熔断与多工具聚合。"""

from .config_loader import MCPConfigLoader, build_scrubbed_env, default_mcp_configs
from .manager import MCPManager, ToolDescriptor

__all__ = [
    "MCPConfigLoader",
    "MCPManager",
    "ToolDescriptor",
    "build_scrubbed_env",
    "default_mcp_configs",
]
