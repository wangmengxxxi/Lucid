"""Phase 4B 主动心跳与定时任务管理接口（once / interval / cron、离线过期策略、手动触发与心跳巡检）。"""

from fastapi import APIRouter, HTTPException, Query, Request

from lucid.scheduler import HeartbeatScheduler, TaskNotFoundError
from lucid.schemas import (
    ApiResponse,
    ScheduledTaskItem,
    SchedulerTickReport,
    TaskCreateRequest,
    TaskTriggerResult,
    TaskUpdateRequest,
)

router = APIRouter(prefix="/tasks", tags=["Scheduled Tasks"])


def _get_scheduler(request: Request) -> HeartbeatScheduler:
    return request.app.state.scheduler


@router.get("", response_model=ApiResponse[list[ScheduledTaskItem]], summary="列出所有定时任务")
async def list_tasks(
    request: Request,
    enabled_only: bool = Query(default=False),
    limit: int = Query(default=200, ge=1, le=500),
) -> ApiResponse[list[ScheduledTaskItem]]:
    scheduler = _get_scheduler(request)
    return ApiResponse.ok(await scheduler.list_tasks(enabled_only=enabled_only, limit=limit))


@router.post("", response_model=ApiResponse[ScheduledTaskItem], summary="创建一次性 / 周期 / Cron 定时任务")
async def create_task(body: TaskCreateRequest, request: Request) -> ApiResponse[ScheduledTaskItem]:
    scheduler = _get_scheduler(request)
    try:
        created = await scheduler.create_task(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(created)


@router.post("/tick", response_model=ApiResponse[SchedulerTickReport], summary="手动触发一次心跳巡检（便于调试与确定性测试）")
async def tick_scheduler(request: Request) -> ApiResponse[SchedulerTickReport]:
    scheduler = _get_scheduler(request)
    return ApiResponse.ok(await scheduler.tick())


@router.get("/{task_id}", response_model=ApiResponse[ScheduledTaskItem], summary="查看单个定时任务详情")
async def get_task(task_id: str, request: Request) -> ApiResponse[ScheduledTaskItem]:
    scheduler = _get_scheduler(request)
    try:
        item = await scheduler.get_task(task_id)
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(item)


@router.patch("/{task_id}", response_model=ApiResponse[ScheduledTaskItem], summary="修改定时任务配置或启停状态")
async def update_task(
    task_id: str,
    body: TaskUpdateRequest,
    request: Request,
) -> ApiResponse[ScheduledTaskItem]:
    scheduler = _get_scheduler(request)
    try:
        updated = await scheduler.update_task(task_id, body)
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(updated)


@router.delete("/{task_id}", response_model=ApiResponse[dict], summary="删除定时任务")
async def delete_task(task_id: str, request: Request) -> ApiResponse[dict]:
    scheduler = _get_scheduler(request)
    ok = await scheduler.delete_task(task_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到定时任务 `{task_id}`")
    return ApiResponse.ok({"deleted": True, "task_id": task_id})


@router.post(
    "/{task_id}/trigger",
    response_model=ApiResponse[TaskTriggerResult],
    summary="手动立即执行一次指定定时任务（不破坏原有定期计划）",
)
async def trigger_task_now(task_id: str, request: Request) -> ApiResponse[TaskTriggerResult]:
    scheduler = _get_scheduler(request)
    try:
        res = await scheduler.trigger_now(task_id)
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(res)
