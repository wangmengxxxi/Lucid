"""后台长任务运行控制接口（查询、取消、中途插话引导与断点续跑）。"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from lucid.schemas import ApiResponse, RunRecord, RunResumeRequest, RunStatus, RunSteerRequest
from lucid.service import RunManager, RunNotFoundError, SessionNotFoundError

router = APIRouter(prefix="/runs", tags=["Runs"])


def _get_run_manager(request: Request) -> RunManager:
    return request.app.state.run_manager


@router.get("", response_model=ApiResponse[list[RunRecord]], summary="列出后台执行记录（支持按会话或状态筛选）")
async def list_runs(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    status: Optional[RunStatus] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> ApiResponse[list[RunRecord]]:
    manager = _get_run_manager(request)
    items = await manager.list_runs(session_id=session_id, status=status, limit=limit)
    return ApiResponse.ok(items)


@router.get("/{run_id}", response_model=ApiResponse[RunRecord], summary="查询单个后台长任务的实时状态快照")
async def get_run(run_id: str, request: Request) -> ApiResponse[RunRecord]:
    manager = _get_run_manager(request)
    try:
        rec = await manager.get_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(rec)


@router.post("/{run_id}/cancel", response_model=ApiResponse[RunRecord], summary="安全终止正在后台运行的长任务")
async def cancel_run(run_id: str, request: Request) -> ApiResponse[RunRecord]:
    manager = _get_run_manager(request)
    try:
        rec = await manager.cancel_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(rec)


@router.post("/{run_id}/steer", response_model=ApiResponse[RunRecord], summary="在长任务运行中途追加补充/纠偏指令")
async def steer_run(
    run_id: str,
    body: RunSteerRequest,
    request: Request,
) -> ApiResponse[RunRecord]:
    manager = _get_run_manager(request)
    try:
        rec = await manager.steer_run(run_id, body.instruction)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(rec)


@router.post("/{run_id}/resume", response_model=ApiResponse[RunRecord], summary="从断点恢复中断/失败的后台长任务")
async def resume_run(
    run_id: str,
    request: Request,
    body: Optional[RunResumeRequest] = None,
) -> ApiResponse[RunRecord]:
    manager = _get_run_manager(request)
    note = body.note if body is not None else ""
    try:
        rec = await manager.resume_run(run_id, note=note)
    except (RunNotFoundError, SessionNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(rec)
