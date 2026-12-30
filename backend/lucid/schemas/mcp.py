"""MCP 服务配置、状态监控与风险分级 DTO 模型。"""

from enum import StrEnum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class RiskLevel(StrEnum):
    """工具安全风险等级（Phase 4 HITL 审批门控直接消费该字段）。"""

    READ_ONLY = "read_only"
    WRITE = "write"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"


class MCPTransport(StrEnum):
    """MCP 传输协议类型。"""

    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable_http"


class MCPServerConfig(BaseModel):
    """单个 MCP Server 的声明式配置（持久化于 workspace/mcp_servers.json）。"""

    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    enabled: bool = Field(default=True, description="是否启用该 MCP 服务")
    description: str = Field(default="", max_length=500, description="服务能力概述（参与工具路由）")
    transport: MCPTransport = Field(default=MCPTransport.STDIO, description="连接协议")

    # stdio 模式参数
    command: Optional[str] = Field(default=None, description="启动命令（支持 ${PYTHON} 占位符）")
    args: list[str] = Field(default_factory=list, description="命令参数列表（支持 ${BACKEND_DIR}/${WORKSPACE_DIR}）")
    cwd: Optional[str] = Field(default=None, description="子进程工作目录")

    # streamable_http 模式参数
    url: Optional[str] = Field(default=None, description="远程 MCP HTTP 端点 URL")
    headers: dict[str, str] = Field(default_factory=dict, description="HTTP 请求头（支持 ${ENV_VAR}）")

    # 安全与隔离配置：stdio 子进程严格只接收此处显式声明的环境变量（加最小系统变量）
    env: dict[str, str] = Field(
        default_factory=dict,
        description="环境变量白名单（值支持 ${ENV_VAR} 引用宿主 .env，不落盘明文密钥）",
    )
    timeout_sec: int = Field(default=30, ge=1, le=600, description="单次工具调用超时秒数")
    max_result_chars: int = Field(default=12000, ge=500, le=100000, description="单次返回最大字符截断")
    risk_default: RiskLevel = Field(default=RiskLevel.READ_ONLY, description="默认工具风险等级")
    tool_risks: dict[str, RiskLevel] = Field(
        default_factory=dict,
        description="按原始工具名覆盖风险等级（例如 send_email: external_side_effect）",
    )

    @model_validator(mode="after")
    def _validate_transport_fields(self) -> "MCPServerConfig":
        if self.transport == MCPTransport.STDIO and not (self.command and self.command.strip()):
            raise ValueError("stdio 模式必须提供非空的 command")
        if self.transport == MCPTransport.STREAMABLE_HTTP and not (self.url and self.url.strip()):
            raise ValueError("streamable_http 模式必须提供非空的 url")
        return self


class MCPServerToggleRequest(BaseModel):
    """启停单个 MCP 服务请求。"""

    enabled: bool


class MCPToolSummary(BaseModel):
    """单个已聚合 MCP 工具的透明描述。"""

    namespaced_name: str
    raw_name: str
    server_name: str
    description: str
    risk_level: RiskLevel
    input_schema: dict[str, Any] = Field(default_factory=dict)


class MCPServerStatus(BaseModel):
    """MCP 服务实时状态卡片（前端左栏状态灯与管理页数据源）。"""

    name: str
    enabled: bool
    description: str
    transport: MCPTransport
    status: Literal["connected", "disabled", "failed", "degraded"]
    tool_count: int = 0
    tools: list[MCPToolSummary] = Field(default_factory=list)
    consecutive_failures: int = 0
    last_error: Optional[str] = None
    env_keys_passed: list[str] = Field(
        default_factory=list,
        description="显式放行传给子进程的环境变量键名列表（仅展示键名，绝不暴露值）",
    )
