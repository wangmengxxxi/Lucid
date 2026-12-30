"""同步对话调试接口与实时 WebSocket 流式对话通道。"""

import asyncio
from contextlib import suppress
import logging

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from lucid.observability import EventBus
from lucid.schemas import ApiResponse, ChatRequest, ChatResponse
from lucid.service import ChatService, SessionNotFoundError

logger = logging.getLogger("lucid.api.chat")
router = APIRouter(tags=["Chat"])


@router.post(
    "/sessions/{session_id}/chat",
    response_model=ApiResponse[ChatResponse],
    summary="同步发送对话（支持 auto / direct / dag 执行路由模式）",
)
async def chat_once(
    session_id: str,
    body: ChatRequest,
    request: Request,
) -> ApiResponse[ChatResponse]:
    service: ChatService = request.app.state.chat_service
    try:
        result = await service.chat(
            session_id,
            body.content,
            execution_mode=body.execution_mode,
        )
    except SessionNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(result)


@router.websocket("/ws/{session_id}")
async def websocket_chat(websocket: WebSocket, session_id: str) -> None:
    """双向流式对话通道：实时推送 AI 回复 token 帧与透明可观测 LucidEvent 帧。"""
    service: ChatService = websocket.app.state.chat_service
    event_bus: EventBus = websocket.app.state.event_bus

    await websocket.accept()
    send_lock = asyncio.Lock()

    async def safe_send(payload: dict) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    try:
        await service.get_session(session_id)
    except SessionNotFoundError as exc:
        await safe_send({"type": "error", "message": str(exc)})
        await websocket.close(code=4004)
        return

    async with event_bus.subscribe(session_id) as event_queue:
        async def flush_pending_events() -> None:
            while not event_queue.empty():
                event = event_queue.get_nowait()
                await safe_send({"type": "event", "data": event.model_dump(mode="json")})

        async def event_forwarder() -> None:
            while True:
                event = await event_queue.get()
                await safe_send({"type": "event", "data": event.model_dump(mode="json")})

        forward_task = asyncio.create_task(event_forwarder())
        try:
            while True:
                incoming = await websocket.receive_json()
                msg_type = incoming.get("type", "chat")
                if msg_type == "ping":
                    await safe_send({"type": "pong"})
                    continue
                if msg_type != "chat":
                    await safe_send({"type": "error", "message": f"不支持的消息类型: {msg_type}"})
                    continue

                content = str(incoming.get("content", "")).strip()
                if not content:
                    await safe_send({"type": "error", "message": "消息内容不能为空"})
                    continue

                execution_mode = str(incoming.get("execution_mode", "auto")).strip().lower()
                if execution_mode not in ("auto", "direct", "dag"):
                    execution_mode = "auto"

                try:
                    async for frame in service.stream_chat(
                        session_id, content, execution_mode=execution_mode
                    ):
                        if frame.get("type") == "done":
                            # 确保本轮所有透明事件都在 done 帧之前送达前端
                            await asyncio.sleep(0)
                            await flush_pending_events()
                        await safe_send(frame)
                except ValueError as exc:
                    await safe_send({"type": "error", "message": str(exc)})
                except Exception as exc:
                    logger.exception("WebSocket chat error on session=%s", session_id)
                    await safe_send({"type": "error", "message": f"对话执行失败：{exc}"})
        except WebSocketDisconnect:
            logger.debug("WebSocket disconnected: session=%s", session_id)
        finally:
            forward_task.cancel()
            with suppress(asyncio.CancelledError):
                await forward_task
