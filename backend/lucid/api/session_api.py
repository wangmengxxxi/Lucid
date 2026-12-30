"""会话管理与历史消息查询接口。"""

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from lucid.schemas import ApiResponse, ChatMessageDTO, SessionCreateRequest, SessionInfo
from lucid.service import ChatService, SessionNotFoundError

router = APIRouter(prefix="/sessions", tags=["Sessions"])


def _get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


@router.post("", response_model=ApiResponse[SessionInfo], summary="创建新会话")
async def create_session(
    body: SessionCreateRequest,
    request: Request,
) -> ApiResponse[SessionInfo]:
    service = _get_chat_service(request)
    info = await service.create_session(title=body.title, persona=body.persona)
    return ApiResponse.ok(info)


@router.get("", response_model=ApiResponse[list[SessionInfo]], summary="列出所有会话（支持按 chat/task 分区筛选）")
async def list_sessions(
    request: Request,
    session_type: Optional[Literal["chat", "task"]] = Query(default=None, description="可选分区过滤：chat / task"),
    limit: int = Query(default=100, ge=1, le=500),
) -> ApiResponse[list[SessionInfo]]:
    service = _get_chat_service(request)
    sessions = await service.list_sessions(limit=limit, session_type=session_type)
    return ApiResponse.ok(sessions)


@router.get("/{session_id}", response_model=ApiResponse[SessionInfo], summary="获取单个会话信息")
async def get_session(session_id: str, request: Request) -> ApiResponse[SessionInfo]:
    service = _get_chat_service(request)
    try:
        info = await service.get_session(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(info)


@router.delete("/{session_id}", response_model=ApiResponse[dict[str, bool]], summary="删除会话及关联记录")
async def delete_session(session_id: str, request: Request) -> ApiResponse[dict[str, bool]]:
    service = _get_chat_service(request)
    run_manager = getattr(request.app.state, "run_manager", None)
    if run_manager is not None:
        await run_manager.delete_by_session(session_id)
    try:
        await service.delete_session(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok({"deleted": True})


@router.get(
    "/{session_id}/messages",
    response_model=ApiResponse[list[ChatMessageDTO]],
    summary="获取会话历史对话消息",
)
async def list_session_messages(
    session_id: str,
    request: Request,
) -> ApiResponse[list[ChatMessageDTO]]:
    service = _get_chat_service(request)
    try:
        messages = await service.get_messages(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ApiResponse.ok(messages)
