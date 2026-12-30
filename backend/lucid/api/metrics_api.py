"""工具调用成功率、错误率与耗时实时观测指标接口。"""

from fastapi import APIRouter, Request

from lucid.observability import AuditEventStore
from lucid.schemas import ApiResponse, ToolMetricsReport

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
