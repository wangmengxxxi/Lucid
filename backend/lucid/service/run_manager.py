"""后台长任务运行管理器（彻底解耦执行与 WebSocket，支持断线重连、多会话并发、取消、中途插话与断点续跑）。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import time
from typing import TYPE_CHECKING, Any, AsyncIterator, Literal, Optional
from uuid import uuid4

from lucid.observability import AuditEventStore, EventBus, RunEventRecorder
from lucid.schemas import ChatMessageDTO, EventType, LucidEvent, RunRecord, RunStatus, SteerNote

from .run_store import RunStore

if TYPE_CHECKING:
    from lucid.memory import MessageStore
    from lucid.scheduler import DesktopNotifier
    from .chat_service import ChatService

logger = logging.getLogger("lucid.service.run_manager")


class RunNotFoundError(LookupError):
    """未找到对应后台运行记录。"""


@dataclass
class _ActiveRunContext:
    record: RunRecord
    steer_notes: list[str]
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    task: Optional[asyncio.Task[None]] = None
    started_mono: float = field(default_factory=time.perf_counter)
    last_flush_mono: float = field(default_factory=time.perf_counter)
    cancel_requested: bool = False
    session_deleted: bool = False


class RunManager:
    """后台异步任务生命周期管理器：让长任务脱离 WebSocket 稳定在后台持续推进并随时可重连观测。"""

    def __init__(
        self,
        *,
        run_store: RunStore,
        chat_service: "ChatService",
        event_bus: EventBus,
        audit_store: AuditEventStore,
        message_store: Optional["MessageStore"] = None,
        notifier: Optional["DesktopNotifier"] = None,
        long_run_timeout_sec: int = 1800,
        heartbeat_sec: int = 5,
        notify_threshold_sec: int = 25,
    ) -> None:
        self._store = run_store
        self._chat = chat_service
        self._event_bus = event_bus
        self._audit = audit_store
        self._messages = message_store
        self._notifier = notifier
        self._timeout_sec = max(30, long_run_timeout_sec)
        self._heartbeat_sec = max(1, heartbeat_sec)
        self._notify_threshold_sec = max(1, notify_threshold_sec)

        self._active_by_run: dict[str, _ActiveRunContext] = {}
        self._active_by_session: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._shutting_down = False

    # ---------- 启动恢复与停机保护 ----------

    async def startup_recover(self) -> int:
        """服务启动时扫描上次崩溃/关机遗留的运行中任务，标记为可断点续跑状态。"""
        count = await self._store.mark_stale_running_as_interrupted(
            "本地服务曾重启或异常关闭，任务在断点处安全挂起"
        )
        if count:
            logger.info("RunManager recovered %d interrupted run(s) as paused_interrupted", count)
        return count

    async def shutdown(self, timeout: float = 4.0) -> None:
        """优雅停机：将尚未完成的后台长任务安全标记为可断点续跑后退出。"""
        self._shutting_down = True
        active_list = list(self._active_by_run.values())
        if not active_list:
            return
        for ctx in active_list:
            if ctx.task and not ctx.task.done():
                ctx.task.cancel()
        tasks = [ctx.task for ctx in active_list if ctx.task is not None]
        if tasks:
            await asyncio.wait(tasks, timeout=timeout)
        await self._store.mark_stale_running_as_interrupted("后端服务正常关闭，可在重启后一键从断点继续")

    # ---------- 查询接口 ----------

    async def list_runs(
        self,
        *,
        session_id: Optional[str] = None,
        status: Optional[RunStatus] = None,
        limit: int = 50,
    ) -> list[RunRecord]:
        rows = await self._store.list_runs(session_id=session_id, status=status, limit=limit)
        # 用内存中实时快照覆盖正在运行的条目，保证 partial_reply 与 progress_summary 零延迟
        merged: list[RunRecord] = []
        for row in rows:
            ctx = self._active_by_run.get(row.run_id)
            if ctx is not None:
                merged.append(ctx.record.model_copy(deep=True))
            else:
                merged.append(row)
        return merged

    async def get_run(self, run_id: str) -> RunRecord:
        ctx = self._active_by_run.get(run_id)
        if ctx is not None:
            return ctx.record.model_copy(deep=True)
        rec = await self._store.get(run_id)
        if rec is None:
            raise RunNotFoundError(f"未找到后台运行记录：{run_id}")
        return rec

    async def get_session_active_run(self, session_id: str) -> Optional[RunRecord]:
        rid = self._active_by_session.get(session_id)
        if not rid:
            return None
        ctx = self._active_by_run.get(rid)
        return ctx.record.model_copy(deep=True) if ctx is not None else None

    async def delete_by_session(self, session_id: str) -> int:
        async with self._lock:
            active_rid = self._active_by_session.get(session_id)
            ctx = self._active_by_run.get(active_rid) if active_rid else None
            if ctx is not None:
                ctx.session_deleted = True
                ctx.cancel_requested = True
        if active_rid:
            with suppress(Exception):
                await self.cancel_run(active_rid)
        return await self._store.delete_by_session(session_id)

    # ---------- 核心控制：提交 / 订阅重连 / 取消 / 中途插话 / 断点续跑 ----------

    async def submit_run(
        self,
        session_id: str,
        content: str,
        *,
        execution_mode: Literal["auto", "direct", "dag"] = "auto",
    ) -> RunRecord:
        """创建并启动一个与 WebSocket 彻底解耦的后台执行任务（受异步锁保护防并发覆盖）。"""
        await self._chat.get_session(session_id)
        async with self._lock:
            existing_rid = self._active_by_session.get(session_id)
            if existing_rid and existing_rid in self._active_by_run:
                raise ValueError("当前会话已有任务正在后台运行，请直接追加引导或等待/停止后再发起新任务")

            now = datetime.now(timezone.utc)
            run_id = f"run_{uuid4().hex[:12]}"
            record = RunRecord(
                run_id=run_id,
                session_id=session_id,
                status=RunStatus.RUNNING,
                prompt=content,
                execution_mode=execution_mode,
                progress_summary="正在理解任务并启动透明审计…",
                heartbeat_at=now,
                started_at=now,
                created_at=now,
                updated_at=now,
            )
            ctx = _ActiveRunContext(record=record, steer_notes=[])
            self._active_by_run[run_id] = ctx
            self._active_by_session[session_id] = run_id
            try:
                await self._store.save(record)
            except Exception:
                self._active_by_run.pop(run_id, None)
                if self._active_by_session.get(session_id) == run_id:
                    self._active_by_session.pop(session_id, None)
                raise

            ctx.task = asyncio.create_task(
                self._execute_background_run(ctx, resume_dag_id=None),
                name=f"lucid-run-{run_id}",
            )
            return record.model_copy(deep=True)

    async def resume_run(self, run_id: str, *, note: str = "") -> RunRecord:
        """从中断、失败或取消的运行记录恢复执行（若关联动态 DAG，自动复用全部已完成节点黑板）。"""
        async with self._lock:
            existing = await self.get_run(run_id)
            if existing.run_id in self._active_by_run:
                return existing
            if existing.status not in (
                RunStatus.PAUSED_INTERRUPTED,
                RunStatus.FAILED,
                RunStatus.CANCELLED,
            ):
                raise ValueError(f"当前状态 `{existing.status.value}` 无需断点续跑")

            active_rid = self._active_by_session.get(existing.session_id)
            if active_rid and active_rid in self._active_by_run:
                raise ValueError("该会话已有另一个任务正在运行，请稍后再续跑")

            now = datetime.now(timezone.utc)
            steer_notes_objs = list(existing.steer_notes)
            if note.strip():
                steer_notes_objs.append(
                    SteerNote(note_id=f"steer_{uuid4().hex[:8]}", content=note.strip(), created_at=now)
                )

            existing.status = RunStatus.RUNNING
            existing.error_message = None
            existing.completed_at = None
            # B8: 清空上次中断残留的流式草稿，防止续跑输出与旧残片拼接错乱
            existing.partial_reply = ""
            existing.final_reply = ""
            existing.heartbeat_at = now
            existing.steer_notes = steer_notes_objs
            existing.progress_summary = (
                f"正在从断点续跑动态协作图 `{existing.dag_run_id}`…"
                if existing.dag_run_id
                else "正在重新拉起并续跑任务…"
            )

            ctx = _ActiveRunContext(
                record=existing,
                steer_notes=[n.content for n in steer_notes_objs],
            )
            self._active_by_run[existing.run_id] = ctx
            self._active_by_session[existing.session_id] = existing.run_id
            try:
                await self._store.save(existing)
            except Exception:
                self._active_by_run.pop(existing.run_id, None)
                if self._active_by_session.get(existing.session_id) == existing.run_id:
                    self._active_by_session.pop(existing.session_id, None)
                raise

            ctx.task = asyncio.create_task(
                self._execute_background_run(ctx, resume_dag_id=existing.dag_run_id),
                name=f"lucid-resume-{existing.run_id}",
            )
            return existing.model_copy(deep=True)

    async def steer_run(self, run_id: str, instruction: str) -> RunRecord:
        """在后台长任务执行中途追加补充/纠偏指令（即时写入审计轨迹并影响后续节点/汇总）。"""
        text = instruction.strip()
        if not text:
            raise ValueError("补充指令不能为空")

        ctx = self._active_by_run.get(run_id)
        if ctx is None:
            rec = await self.get_run(run_id)
            raise ValueError(f"任务 `{rec.run_id}` 当前状态为 `{rec.status.value}`，仅运行中的任务支持中途插话")

        note = SteerNote(note_id=f"steer_{uuid4().hex[:8]}", content=text)
        ctx.record.steer_notes.append(note)
        ctx.steer_notes.append(text)
        ctx.record.progress_summary = f"已收到追加引导：{text[:48]}"
        await self._store.save(ctx.record)

        recorder = RunEventRecorder(
            session_id=ctx.record.session_id,
            run_id=ctx.record.run_id,
            event_bus=self._event_bus,
            audit_store=self._audit,
        )
        await recorder.emit(
            event_type=EventType.SYSTEM_ACTION,
            summary=f"用户运行中途追加引导：{text[:120]}",
            payload={"action": "run_steer", "note_id": note.note_id, "instruction": text},
        )
        self._broadcast(
            ctx,
            {
                "type": "steer",
                "run_id": ctx.record.run_id,
                "note": note.model_dump(mode="json"),
            },
        )
        return ctx.record.model_copy(deep=True)

    async def cancel_run(self, run_id: str) -> RunRecord:
        """优雅终止正在后台运行的长任务。"""
        ctx = self._active_by_run.get(run_id)
        if ctx is None:
            return await self.get_run(run_id)

        ctx.cancel_requested = True
        if ctx.task and not ctx.task.done():
            ctx.task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(ctx.task), timeout=3.0)
        return await self.get_run(run_id)

    @asynccontextmanager
    async def attach_run(
        self,
        run_id: str,
        *,
        session_id: Optional[str] = None,
    ) -> AsyncIterator[tuple[RunRecord, list[LucidEvent], Optional[asyncio.Queue[dict[str, Any]]]]]:
        """订阅指定运行实例的实时帧流，并先返回当前最新快照与已有审计事件（防查库期间漏帧/死锁并校验会话归属）。"""
        ctx = self._active_by_run.get(run_id)
        if ctx is None:
            record = await self.get_run(run_id)
            if session_id is not None and record.session_id != session_id:
                raise PermissionError(f"无权订阅其他会话的运行记录：{run_id}")
            events = await self._audit.list_by_run(run_id)
            yield record, events, None
            return

        if session_id is not None and ctx.record.session_id != session_id:
            raise PermissionError(f"无权订阅其他会话的运行记录：{run_id}")

        # B3: 先注册实时订阅队列，再查历史事件；查库后复核任务是否仍活跃，避免漏事件或永久死锁
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=512)
        ctx.subscribers.add(queue)
        try:
            events = await self._audit.list_by_run(run_id)
            if self._active_by_run.get(run_id) is not ctx:
                ctx.subscribers.discard(queue)
                final_record = ctx.record.model_copy(deep=True)
                yield final_record, events, None
                return
            yield ctx.record.model_copy(deep=True), events, queue
        finally:
            ctx.subscribers.discard(queue)

    # ---------- 内部后台执行协程 ----------

    def _broadcast(self, ctx: _ActiveRunContext, frame: dict[str, Any]) -> None:
        for q in list(ctx.subscribers):
            if q.full():
                with suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with suppress(asyncio.QueueFull):
                q.put_nowait(frame)

    async def _execute_background_run(
        self,
        ctx: _ActiveRunContext,
        *,
        resume_dag_id: Optional[str],
    ) -> None:
        run_id = ctx.record.run_id
        session_id = ctx.record.session_id

        async def _event_watcher() -> None:
            async with self._event_bus.subscribe(session_id) as ev_queue:
                while True:
                    ev = await ev_queue.get()
                    # B5: 同时放行主链路事件与 DAG 子 Agent（parent_run_id == run_id）实时事件
                    if ev.run_id != run_id and ev.parent_run_id != run_id:
                        continue
                    ctx.record.progress_summary = ev.summary[:160]
                    ctx.record.heartbeat_at = datetime.now(timezone.utc)
                    dag_id = ev.payload.get("dag_run_id") if isinstance(ev.payload, dict) else None
                    if isinstance(dag_id, str) and dag_id:
                        ctx.record.dag_run_id = dag_id
                    self._broadcast(ctx, {"type": "event", "data": ev.model_dump(mode="json")})

        async def _heartbeat_loop() -> None:
            while True:
                await asyncio.sleep(self._heartbeat_sec)
                if ctx.session_deleted:
                    return
                ctx.record.heartbeat_at = datetime.now(timezone.utc)
                ctx.record.duration_ms = int((time.perf_counter() - ctx.started_mono) * 1000)
                with suppress(Exception):
                    await self._store.save(ctx.record)

        watcher_task = asyncio.create_task(_event_watcher(), name=f"lucid-watch-{run_id}")
        hb_task = asyncio.create_task(_heartbeat_loop(), name=f"lucid-hb-{run_id}")

        try:
            async def _run_stream() -> dict[str, Any]:
                if resume_dag_id:
                    iterator = self._chat.resume_dag_run(
                        session_id=session_id,
                        run_id=run_id,
                        dag_run_id=resume_dag_id,
                        original_prompt=ctx.record.prompt,
                        steer_notes=ctx.steer_notes,
                    )
                else:
                    # B7: 保持用户原始 prompt 干净入库，steer_notes 通过实时上下文动态注入 graph/DAG
                    iterator = self._chat.stream_chat(
                        session_id,
                        ctx.record.prompt,
                        execution_mode=ctx.record.execution_mode,
                        run_id=run_id,
                        steer_notes=ctx.steer_notes,
                    )

                last_done: dict[str, Any] = {"type": "done", "run_id": run_id, "reply": ""}
                async for frame in iterator:
                    kind = frame.get("type")
                    if kind == "token":
                        delta = str(frame.get("delta") or "")
                        if delta:
                            ctx.record.partial_reply += delta
                            self._broadcast(ctx, frame)
                            now_m = time.perf_counter()
                            if now_m - ctx.last_flush_mono >= 1.2:
                                ctx.last_flush_mono = now_m
                                ctx.record.heartbeat_at = datetime.now(timezone.utc)
                                with suppress(Exception):
                                    await self._store.save(ctx.record)
                    elif kind == "done":
                        last_done = frame
                return last_done

            done_frame = await asyncio.wait_for(_run_stream(), timeout=self._timeout_sec)

            # 给 event_watcher 一个微步机会把最后一批审计事件送达订阅者
            await asyncio.sleep(0.05)

            elapsed_ms = int((time.perf_counter() - ctx.started_mono) * 1000)
            now = datetime.now(timezone.utc)
            pending_approvals = list(done_frame.get("pending_approvals") or [])
            final_reply = str(done_frame.get("reply") or ctx.record.partial_reply)
            dag_id = done_frame.get("dag_run_id") or ctx.record.dag_run_id

            ctx.record.dag_run_id = dag_id
            ctx.record.final_reply = final_reply
            ctx.record.partial_reply = final_reply
            ctx.record.pending_approvals = pending_approvals
            ctx.record.duration_ms = elapsed_ms
            ctx.record.heartbeat_at = now
            ctx.record.completed_at = now
            ctx.record.status = (
                RunStatus.WAITING_APPROVAL if pending_approvals else RunStatus.COMPLETED
            )
            ctx.record.progress_summary = (
                f"检测到 {len(pending_approvals)} 项敏感操作等待确认"
                if pending_approvals
                else f"任务已完成（耗时 {elapsed_ms / 1000:.1f}s）"
            )
            await self._store.save(ctx.record)
            self._broadcast(ctx, done_frame)

            # 长任务完成自动弹出桌面通知（B4: 补全 await）
            if (
                self._notifier is not None
                and elapsed_ms >= self._notify_threshold_sec * 1000
            ):
                title = (
                    "Lucid 长任务需要你的确认"
                    if pending_approvals
                    else "Lucid 后台长任务已完成"
                )
                body = (
                    f"共耗时 {elapsed_ms / 1000:.0f}s · {final_reply[:90]}"
                    if final_reply
                    else f"共耗时 {elapsed_ms / 1000:.0f}s，请回到 Lucid 查看结果。"
                )
                with suppress(Exception):
                    await self._notifier.notify(title=title, message=body, tag="long_run_completed")

        except asyncio.CancelledError:
            elapsed_ms = int((time.perf_counter() - ctx.started_mono) * 1000)
            now = datetime.now(timezone.utc)
            ctx.record.duration_ms = elapsed_ms
            ctx.record.heartbeat_at = now
            # B1: 主动修补中断时可能悬空的 tool_calls，防止会话 Checkpoint 永久损坏
            if not ctx.session_deleted:
                with suppress(Exception):
                    await self._chat.repair_interrupted_checkpoint(session_id)

            if ctx.session_deleted:
                ctx.record.status = RunStatus.CANCELLED
                ctx.record.completed_at = now
            elif self._shutting_down and not ctx.cancel_requested:
                ctx.record.status = RunStatus.PAUSED_INTERRUPTED
                ctx.record.error_message = "后端服务关闭，重启后可一键从断点续跑"
                ctx.record.progress_summary = "任务已在断点挂起"
                with suppress(Exception):
                    await self._store.save(ctx.record)
            else:
                ctx.record.status = RunStatus.CANCELLED
                ctx.record.completed_at = now
                ctx.record.error_message = "用户手动终止了任务"
                ctx.record.progress_summary = "已手动停止"
                # 若已有部分产出，落盘保留以免白白丢失
                if ctx.record.partial_reply.strip() and self._messages is not None:
                    with suppress(Exception):
                        await self._messages.append_many(
                            session_id,
                            [
                                ChatMessageDTO(role="human", content=ctx.record.prompt, run_id=run_id),
                                ChatMessageDTO(
                                    role="ai",
                                    content=f"{ctx.record.partial_reply.rstrip()}\n\n> *[任务已手动停止，可点击从断点继续]*",
                                    run_id=run_id,
                                ),
                            ],
                            run_id=run_id,
                        )
                recorder = RunEventRecorder(
                    session_id=session_id,
                    run_id=run_id,
                    event_bus=self._event_bus,
                    audit_store=self._audit,
                )
                with suppress(Exception):
                    await recorder.emit(
                        event_type=EventType.SYSTEM_ACTION,
                        summary="用户手动停止了后台运行任务",
                        payload={"action": "run_cancelled", "duration_ms": elapsed_ms},
                    )
                with suppress(Exception):
                    await self._store.save(ctx.record)
            self._broadcast(
                ctx,
                {
                    "type": "cancelled",
                    "run_id": run_id,
                    "partial_reply": ctx.record.partial_reply,
                },
            )
            raise

        except asyncio.TimeoutError:
            elapsed_ms = int((time.perf_counter() - ctx.started_mono) * 1000)
            now = datetime.now(timezone.utc)
            msg = f"后台任务超出最长执行上限（{self._timeout_sec}s），已在断点处暂停，可点击续跑"
            ctx.record.status = RunStatus.PAUSED_INTERRUPTED
            ctx.record.error_message = msg
            ctx.record.duration_ms = elapsed_ms
            ctx.record.heartbeat_at = now
            ctx.record.progress_summary = "超出单次时长上限，可从断点续跑"
            with suppress(Exception):
                await self._chat.repair_interrupted_checkpoint(session_id)
            await self._store.save(ctx.record)
            self._broadcast(ctx, {"type": "error", "run_id": run_id, "message": msg})
            if self._notifier is not None:
                with suppress(Exception):
                    await self._notifier.notify(
                        title="Lucid 长任务已到达时长上限", message=msg, tag="long_run_timeout"
                    )

        except Exception as exc:
            logger.exception("Background run failed: run_id=%s session=%s", run_id, session_id)
            elapsed_ms = int((time.perf_counter() - ctx.started_mono) * 1000)
            now = datetime.now(timezone.utc)
            msg = f"任务执行异常：{exc}"
            ctx.record.status = RunStatus.FAILED
            ctx.record.error_message = msg
            ctx.record.duration_ms = elapsed_ms
            ctx.record.heartbeat_at = now
            ctx.record.completed_at = now
            ctx.record.progress_summary = "执行出错，支持重试或断点续跑"
            with suppress(Exception):
                await self._chat.repair_interrupted_checkpoint(session_id)
            if not ctx.session_deleted:
                with suppress(Exception):
                    await self._store.save(ctx.record)
            self._broadcast(ctx, {"type": "error", "run_id": run_id, "message": msg})
            if self._notifier is not None and elapsed_ms >= self._notify_threshold_sec * 1000:
                with suppress(Exception):
                    await self._notifier.notify(
                        title="Lucid 后台任务执行失败", message=msg[:120], tag="long_run_failed"
                    )

        finally:
            watcher_task.cancel()
            hb_task.cancel()
            with suppress(asyncio.CancelledError):
                await watcher_task
            with suppress(asyncio.CancelledError):
                await hb_task
            self._active_by_run.pop(run_id, None)
            if self._active_by_session.get(session_id) == run_id:
                self._active_by_session.pop(session_id, None)
