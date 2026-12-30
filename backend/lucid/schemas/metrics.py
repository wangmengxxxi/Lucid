"""工具调用成功率与耗时观测指标 DTO 模型。"""

from pydantic import BaseModel, Field


class ToolMetricItem(BaseModel):
    """单个工具的聚合观测指标。"""

    tool_name: str
    source: str = Field(default="unknown", description="来源：builtin / mcp / skill")
    total_calls: int = Field(default=0, ge=0)
    success_calls: int = Field(default=0, ge=0)
    error_calls: int = Field(default=0, ge=0)
    success_rate: float = Field(default=0.0, ge=0.0, le=1.0, description="执行成功率（0~1）")
    avg_duration_ms: float = Field(default=0.0, ge=0.0, description="平均耗时（毫秒）")


class ToolMetricsReport(BaseModel):
    """全局工具调用质量报表（基于 PG lucid_audit_events 实时聚合）。"""

    total_tool_calls: int = Field(default=0, ge=0)
    overall_success_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    tools: list[ToolMetricItem] = Field(default_factory=list)
