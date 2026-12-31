"""工具调用成功率、LLM 真实 Token/成本与 Harness 护栏实时观测指标接口。"""

from fastapi import APIRouter, Request

from lucid.observability import AuditEventStore
from lucid.schemas import ApiResponse, HarnessMetricsReport, ToolMetricsReport

router = APIRouter(prefix="/metrics", tags=["Observability"])


@router.get(
    "/tools",
    response_model=ApiResponse[ToolMetricsReport],
    summary="获取全局及各工具调用成功率与平均耗时报表",
)
async def get_tool_metrics(request: Request) -> ApiResponse[ToolMetricsReport]:
    audit_store: AuditEventStore = request.app.state.audit_store
    report = await audit_store.get_tool_metrics()
    return ApiResponse.ok(report)


@router.get(
    "/harness",
    response_model=ApiResponse[HarnessMetricsReport],
    summary="获取 Agent Harness 真实 Token 消耗、估算成本与有界护栏触发统计",
)
async def get_harness_metrics(request: Request) -> ApiResponse[HarnessMetricsReport]:
    audit_store: AuditEventStore = request.app.state.audit_store
    report = await audit_store.get_harness_metrics()
    return ApiResponse.ok(report)
