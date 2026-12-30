"""透明可观测历史事件回放接口（支撑右栏 X-Ray 刷新不丢与后台任务追溯）。"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from lucid.schemas import ApiResponse, EventType, LucidEvent
from lucid.service import ChatService, SessionNotFoundError

router = APIRouter(tags=["Observability"])


def _get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


@router.get(
    "/sessions/{session_id}/events",
    response_model=ApiResponse[list[LucidEvent]],
    summary="按会话回放历史透明事件",
)
async def list_session_events(
    session_id: str,
    request: Request,
    event_type: Optional[EventType] = Query(default=None, description="按事件类型过滤"),
    limit: int = Query(default=200, ge=1, le=1000, description="返回最大事件条数"),
) -> ApiResponse[list[LucidEvent]]:
    service = _get_chat_service(request)
    try:
        events = await service.list_session_events(
            session_id,
            event_type=event_type,
            limit=limit,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(events)


@router.get(
    "/runs/{run_id}/events",
    response_model=ApiResponse[list[LucidEvent]],
    summary="按单次执行链路 run_id 回放透明事件时间轴",
)
async def list_run_events(
    run_id: str,
    request: Request,
) -> ApiResponse[list[LucidEvent]]:
    service = _get_chat_service(request)
    events = await service.list_run_events(run_id)
    return ApiResponse.ok(events)
