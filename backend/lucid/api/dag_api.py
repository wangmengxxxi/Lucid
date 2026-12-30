"""Phase 4A 动态 DAG 多 Agent 编排轨迹回放与 Planner 规划预览接口。"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from lucid.core import DAGOrchestrator, DAGRunStore, PlanValidationError
from lucid.schemas import ApiResponse, DAGRunRecord, PlanPreviewRequest, PlanPreviewResponse

router = APIRouter(prefix="/dags", tags=["DAG Orchestration"])


def _get_dag_store(request: Request) -> DAGRunStore:
    return request.app.state.dag_store


def _get_orchestrator(request: Request) -> DAGOrchestrator:
    return request.app.state.dag_orchestrator


@router.get("", response_model=ApiResponse[list[DAGRunRecord]], summary="列出动态 DAG 执行记录")
async def list_dag_runs(
    request: Request,
    session_id: Optional[str] = Query(default=None, description="可选：按会话 ID 筛选"),
    limit: int = Query(default=50, ge=1, le=200),
) -> ApiResponse[list[DAGRunRecord]]:
    store = _get_dag_store(request)
    return ApiResponse.ok(await store.list_runs(session_id=session_id, limit=limit))


@router.get("/{dag_run_id}", response_model=ApiResponse[DAGRunRecord], summary="查看单次 DAG 完整拓扑、节点与黑板")
async def get_dag_run(dag_run_id: str, request: Request) -> ApiResponse[DAGRunRecord]:
    store = _get_dag_store(request)
    rec = await store.get(dag_run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"未找到 DAG 执行记录 `{dag_run_id}`")
    return ApiResponse.ok(rec)


@router.post(
    "/plan-preview",
    response_model=ApiResponse[PlanPreviewResponse],
    summary="仅预览 Planner 生成的 DAG 计划与静态拓扑校验结果（不执行工具）",
)
async def preview_dag_plan(
    body: PlanPreviewRequest,
    request: Request,
) -> ApiResponse[PlanPreviewResponse]:
    orchestrator = _get_orchestrator(request)
    try:
        plan, topo_order, max_depth, catalog = await orchestrator.preview_plan(
            goal=body.goal,
            context_summary=body.context_summary,
        )
    except PlanValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(
        PlanPreviewResponse(
            plan=plan,
            topo_order=topo_order,
            max_depth=max_depth,
            capability_catalog=catalog,
        )
    )
