"""Phase 4B HITL 高风险操作人工审批接口（支持全局待审收件箱、approve / edit_and_approve / reject）。"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from lucid.schemas import (
    ApiResponse,
    ApprovalItem,
    ApprovalResolveRequest,
    ApprovalResolveResult,
    ApprovalStatus,
)
from lucid.service import ApprovalNotFoundError, ApprovalService

router = APIRouter(prefix="/approvals", tags=["HITL Approvals"])


def _get_approval_service(request: Request) -> ApprovalService:
    return request.app.state.approval_service


@router.get("", response_model=ApiResponse[list[ApprovalItem]], summary="列出待审批或历史审批记录（自动清理过期项）")
async def list_approvals(
    request: Request,
    status: Optional[ApprovalStatus] = Query(default=None, description="可选筛选：pending / approved / edited_and_approved / rejected / expired"),
    session_id: Optional[str] = Query(default=None),
    dag_run_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> ApiResponse[list[ApprovalItem]]:
    svc = _get_approval_service(request)
    items = await svc.list_approvals(
        status=status,
        session_id=session_id,
        dag_run_id=dag_run_id,
        limit=limit,
    )
    return ApiResponse.ok(items)


@router.get("/{approval_id}", response_model=ApiResponse[ApprovalItem], summary="查看单条审批详情与记忆冲突警示")
async def get_approval(approval_id: str, request: Request) -> ApiResponse[ApprovalItem]:
    svc = _get_approval_service(request)
    try:
        item = await svc.get_approval(approval_id)
    except ApprovalNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(item)


@router.post(
    "/{approval_id}/resolve",
    response_model=ApiResponse[ApprovalResolveResult],
    summary="人工裁决审批单（支持批准、修改参数后批准、拒绝，自动放行并恢复 DAG）",
)
async def resolve_approval(
    approval_id: str,
    body: ApprovalResolveRequest,
    request: Request,
) -> ApiResponse[ApprovalResolveResult]:
    svc = _get_approval_service(request)
    try:
        result = await svc.resolve(
            approval_id,
            decision=body.decision,
            edited_args=body.edited_args,
            note=body.note,
        )
    except ApprovalNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(result)
