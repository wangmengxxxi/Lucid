"""同步对话调试接口与解耦式实时 WebSocket 流式通道（支持后台长任务与断线无缝重连）。"""

import asyncio
from contextlib import suppress
import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from lucid.config import AppSettings, is_host_allowed, is_origin_allowed, verify_api_token
from lucid.schemas import ApiResponse, ChatRequest, ChatResponse, RunStatus
from lucid.service import ChatService, RunManager, RunNotFoundError, SessionNotFoundError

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
    """解耦式双向流式对话通道：
    - 发送 {"type":"chat", ...} 提交至后台 RunManager 独立执行，断开 WS 不中断任务；
    - 发送 {"type":"attach", "run_id"?: ...} 断线重连或切回会话时无缝接管实时流与历史快照。
    """
    service: ChatService = websocket.app.state.chat_service
    run_manager: RunManager = websocket.app.state.run_manager
    settings: AppSettings = websocket.app.state.settings

    # H1: 握手前校验 Host、Origin（阻断 CSWSH）与可选 API Token
    if not is_host_allowed(websocket.headers.get("host"), settings):
        await websocket.close(code=4403)
        return
    if not is_origin_allowed(websocket.headers.get("origin"), settings):
        await websocket.close(code=4403)
        return
    if not verify_api_token(
        settings=settings,
        headers=websocket.headers,
        query_token=websocket.query_params.get("token"),
    ):
        await websocket.close(code=4401)
        return

    await websocket.accept()
    send_lock = asyncio.Lock()

    async def safe_send(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(payload)

    try:
        await service.get_session(session_id)
    except SessionNotFoundError as exc:
        await safe_send({"type": "error", "message": str(exc)})
        await websocket.close(code=4004)
        return

    pump_task: Optional[asyncio.Task[None]] = None

    async def _stop_pump() -> None:
        nonlocal pump_task
        if pump_task is not None and not pump_task.done():
            pump_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await pump_task
        pump_task = None

    async def _pump_attached_run(run_id: str, *, send_snapshot: bool) -> None:
        try:
            # H4: 强制校验 run_id 归属当前 session_id，阻断跨会话窃听
            async with run_manager.attach_run(run_id, session_id=session_id) as (
                snap,
                past_events,
                stream_queue,
            ):
                seen_event_ids: set[str] = set()
                if send_snapshot:
                    await safe_send(
                        {
                            "type": "run_snapshot",
                            "run": snap.model_dump(mode="json"),
                            "events": [e.model_dump(mode="json") for e in past_events],
                        }
                    )
                    for ev in past_events:
                        seen_event_ids.add(ev.event_id)
                else:
                    await safe_send(
                        {
                            "type": "run_started",
                            "run_id": snap.run_id,
                            "run": snap.model_dump(mode="json"),
                        }
                    )
                    for ev in past_events:
                        seen_event_ids.add(ev.event_id)
                        await safe_send({"type": "event", "data": ev.model_dump(mode="json")})

                # 若任务在 attach 瞬间已结束，直接补发终态帧
                if stream_queue is None:
                    if snap.status in (RunStatus.COMPLETED, RunStatus.WAITING_APPROVAL):
                        if not send_snapshot and snap.final_reply:
                            await safe_send(
                                {"type": "token", "run_id": snap.run_id, "delta": snap.final_reply}
                            )
                        done_f: dict[str, Any] = {
                            "type": "done",
                            "run_id": snap.run_id,
                            "reply": snap.final_reply,
                        }
                        if snap.dag_run_id:
                            done_f["dag_run_id"] = snap.dag_run_id
                        if snap.pending_approvals:
                            done_f["pending_approvals"] = snap.pending_approvals
                        await safe_send(done_f)
                    elif snap.status == RunStatus.CANCELLED:
                        await safe_send(
                            {
                                "type": "cancelled",
                                "run_id": snap.run_id,
                                "partial_reply": snap.partial_reply,
                            }
                        )
                    else:
                        await safe_send(
                            {
                                "type": "error",
                                "run_id": snap.run_id,
                                "message": snap.error_message or "任务执行失败",
                            }
                        )
                    return

                while True:
                    frame = await stream_queue.get()
                    kind = frame.get("type")
                    if kind == "event":
                        data = frame.get("data")
                        ev_id = data.get("event_id") if isinstance(data, dict) else None
                        if ev_id and ev_id in seen_event_ids:
                            continue
                        if ev_id:
                            seen_event_ids.add(ev_id)
                    await safe_send(frame)
                    if kind in ("done", "error", "cancelled"):
                        return
        except (RunNotFoundError, PermissionError) as exc:
            with suppress(Exception):
                await safe_send({"type": "error", "message": str(exc)})
        except (WebSocketDisconnect, RuntimeError):
            return
        except asyncio.CancelledError:
            raise

    async def _start_pump(run_id: str, *, send_snapshot: bool) -> None:
        nonlocal pump_task
        await _stop_pump()
        pump_task = asyncio.create_task(
            _pump_attached_run(run_id, send_snapshot=send_snapshot),
            name=f"lucid-ws-pump-{run_id}",
        )

    try:
        # B9: 接收循环与帧推送任务并发运行，长任务期间 ping 实时响应且断连瞬时释放订阅队列
        while True:
            incoming = await websocket.receive_json()
            msg_type = incoming.get("type", "chat")

            if msg_type == "ping":
                await safe_send({"type": "pong"})
                continue

            if msg_type == "attach":
                req_run_id: Optional[str] = incoming.get("run_id")
                target_id = req_run_id
                if not target_id:
                    active = await run_manager.get_session_active_run(session_id)
                    target_id = active.run_id if active is not None else None
                if not target_id:
                    await safe_send({"type": "idle", "session_id": session_id})
                    continue
                await _start_pump(target_id, send_snapshot=True)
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
                record = await run_manager.submit_run(
                    session_id,
                    content,
                    execution_mode=execution_mode,  # type: ignore[arg-type]
                )
            except ValueError as exc:
                await safe_send({"type": "error", "message": str(exc)})
                continue
            except Exception as exc:
                logger.exception("Submit background run failed: session=%s", session_id)
                await safe_send({"type": "error", "message": f"启动任务失败：{exc}"})
                continue

            await _start_pump(record.run_id, send_snapshot=False)
    except WebSocketDisconnect:
        # 关键设计：WS 断开绝不中断后台 RunManager 里的运行任务，仅立即释放前端订阅协程
        logger.debug("WebSocket disconnected (background runs preserved): session=%s", session_id)
    except asyncio.CancelledError:
        raise
    finally:
        await _stop_pump()
