"""主动心跳与定时调度引擎（支持 once / interval / cron、misfire_policy、任务专属会话、独立执行链路与长期记忆沉淀）。"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime, timedelta, timezone
import logging
from typing import TYPE_CHECKING, Any, Optional
from uuid import uuid4

from lucid.observability import AuditEventStore, EventBus, RunEventRecorder
from lucid.schemas import (
    EpisodeSourceType,
    EventType,
    MisfirePolicy,
    ScheduledTaskItem,
    SchedulerTickReport,
    TaskCreateRequest,
    TaskTriggerResult,
    TaskTriggerType,
    TaskUpdateRequest,
)

from .cron import next_cron_time, parse_cron_expr
from .notifier import DesktopNotifier
from .store import TaskStore

if TYPE_CHECKING:
    from lucid.service.session_store import SessionStore

logger = logging.getLogger("lucid.scheduler.engine")

REMINDER_INBOX_SESSION_ID = "sess_inbox_reminders"


class TaskNotFoundError(LookupError):
    """定时任务不存在异常。"""


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        local_tz = datetime.now().astimezone().tzinfo or timezone.utc
        return dt.replace(tzinfo=local_tz).astimezone(timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_next_run_at(
    *,
    trigger_type: TaskTriggerType,
    cron_expr: Optional[str],
    interval_seconds: Optional[int],
    run_at: Optional[datetime],
    after: Optional[datetime] = None,
    is_initial: bool = False,
) -> Optional[datetime]:
    """根据触发器类型计算下一次执行时间（UTC）。"""
    ref = _ensure_utc(after or datetime.now(timezone.utc))
    if trigger_type == TaskTriggerType.ONCE:
        if not is_initial:
            return None
        if run_at is None:
            raise ValueError("一次性定时任务必须指定 run_at")
        return _ensure_utc(run_at)

    if trigger_type == TaskTriggerType.INTERVAL:
        if not interval_seconds or interval_seconds < 10:
            raise ValueError("周期任务 interval_seconds 不能小于 10 秒")
        return ref + timedelta(seconds=interval_seconds)

    if trigger_type == TaskTriggerType.CRON:
        if not cron_expr or not cron_expr.strip():
            raise ValueError("Cron 任务必须提供 cron_expr")
        return next_cron_time(cron_expr.strip(), after=ref)

    return None


class HeartbeatScheduler:
    """后台异步心跳调度器：负责定时任务 CRUD、到期认领、离线策略处置与到点执行闭环。"""

    def __init__(
        self,
        *,
        task_store: TaskStore,
        session_store: SessionStore,
        chat_service: Any,
        event_bus: EventBus,
        audit_store: AuditEventStore,
        notifier: DesktopNotifier,
        memory_service: Optional[Any] = None,
        poll_interval_sec: int = 15,
        enabled: bool = True,
    ) -> None:
        self._store = task_store
        self._sessions = session_store
        self._chat_service = chat_service
        self._event_bus = event_bus
        self._audit_store = audit_store
        self._notifier = notifier
        self._memory_service = memory_service
        self._poll_interval = max(1, poll_interval_sec)
        self._enabled = enabled
        self._tick_lock = asyncio.Lock()
        self._runner_task: Optional[asyncio.Task[Any]] = None
        self._stop_event = asyncio.Event()

    # ---------- 后台常驻心跳生命周期 ----------

    def start(self) -> None:
        if not self._enabled or self._runner_task is not None:
            return
        self._stop_event.clear()
        self._runner_task = asyncio.create_task(self._heartbeat_loop(), name="lucid-heartbeat-scheduler")
        logger.info("HeartbeatScheduler started | poll_interval=%ds", self._poll_interval)

    async def stop(self) -> None:
        if self._runner_task is None:
            return
        self._stop_event.set()
        self._runner_task.cancel()
        with suppress(asyncio.CancelledError):
            await self._runner_task
        self._runner_task = None
        logger.info("HeartbeatScheduler stopped cleanly.")

    async def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("HeartbeatScheduler tick error")
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval)
            except asyncio.TimeoutError:
                continue

    # ---------- 定时任务 CRUD ----------

    async def create_task(self, req: TaskCreateRequest) -> ScheduledTaskItem:
        if req.trigger_type == TaskTriggerType.CRON and req.cron_expr:
            parse_cron_expr(req.cron_expr)

        task_id = f"task_{uuid4().hex[:12]}"
        session_id = await self._resolve_or_create_task_session(
            requested_session_id=req.session_id,
            task_id=task_id,
            task_name=req.name,
            trigger_type=req.trigger_type,
            persona=req.persona,
        )
        next_run_at = (
            compute_next_run_at(
                trigger_type=req.trigger_type,
                cron_expr=req.cron_expr,
                interval_seconds=req.interval_seconds,
                run_at=req.run_at,
                is_initial=True,
            )
            if req.enabled
            else None
        )
        item = ScheduledTaskItem(
            task_id=task_id,
            name=req.name.strip(),
            description=req.description.strip(),
            prompt=req.prompt.strip(),
            trigger_type=req.trigger_type,
            cron_expr=req.cron_expr.strip() if req.cron_expr else None,
            interval_seconds=req.interval_seconds,
            run_at=_ensure_utc(req.run_at) if req.run_at else None,
            execution_mode=req.execution_mode,
            memory_scope=req.memory_scope.strip() or "global",
            session_id=session_id,
            persona=req.persona.strip() or "default",
            misfire_policy=req.misfire_policy,
            misfire_grace_seconds=req.misfire_grace_seconds,
            enabled=req.enabled,
            next_run_at=next_run_at,
        )
        return await self._store.create(item)

    async def list_tasks(self, *, enabled_only: bool = False, limit: int = 200) -> list[ScheduledTaskItem]:
        return await self._store.list_all(enabled_only=enabled_only, limit=limit)

    async def get_task(self, task_id: str) -> ScheduledTaskItem:
        item = await self._store.get(task_id)
        if item is None:
            raise TaskNotFoundError(f"未找到定时任务：`{task_id}`")
        return item

    async def update_task(self, task_id: str, req: TaskUpdateRequest) -> ScheduledTaskItem:
        existing = await self.get_task(task_id)
        new_cron = req.cron_expr.strip() if req.cron_expr is not None else existing.cron_expr
        if existing.trigger_type == TaskTriggerType.CRON and new_cron:
            parse_cron_expr(new_cron)

        new_interval = req.interval_seconds if req.interval_seconds is not None else existing.interval_seconds
        new_run_at = _ensure_utc(req.run_at) if req.run_at is not None else existing.run_at
        new_enabled = req.enabled if req.enabled is not None else existing.enabled

        schedule_changed = (
            req.cron_expr is not None
            or req.interval_seconds is not None
            or req.run_at is not None
            or (req.enabled is True and not existing.enabled)
        )
        next_run_at = existing.next_run_at
        if not new_enabled:
            next_run_at = None
        elif schedule_changed or next_run_at is None:
            next_run_at = compute_next_run_at(
                trigger_type=existing.trigger_type,
                cron_expr=new_cron,
                interval_seconds=new_interval,
                run_at=new_run_at,
                is_initial=(existing.trigger_type == TaskTriggerType.ONCE),
            )

        updated = existing.model_copy(
            update={
                "name": req.name.strip() if req.name is not None else existing.name,
                "description": req.description.strip() if req.description is not None else existing.description,
                "prompt": req.prompt.strip() if req.prompt is not None else existing.prompt,
                "cron_expr": new_cron,
                "interval_seconds": new_interval,
                "run_at": new_run_at,
                "execution_mode": req.execution_mode if req.execution_mode is not None else existing.execution_mode,
                "memory_scope": req.memory_scope.strip() if req.memory_scope is not None else existing.memory_scope,
                "misfire_policy": req.misfire_policy if req.misfire_policy is not None else existing.misfire_policy,
                "misfire_grace_seconds": (
                    req.misfire_grace_seconds
                    if req.misfire_grace_seconds is not None
                    else existing.misfire_grace_seconds
                ),
                "enabled": new_enabled,
                "next_run_at": next_run_at,
            }
        )
        return await self._store.update(updated)

    async def delete_task(self, task_id: str) -> bool:
        return await self._store.delete(task_id)

    # ---------- 心跳巡检与到期执行 ----------

    async def tick(self, *, now: Optional[datetime] = None) -> SchedulerTickReport:
        """执行一次受锁保护的到期任务巡检，按 misfire_policy 处理离线错过或准点唤醒执行。"""
        ref = _ensure_utc(now or datetime.now(timezone.utc))
        async with self._tick_lock:
            due_tasks = await self._store.list_due(now=ref)
            results: list[TaskTriggerResult] = []
            for task in due_tasks:
                res = await self._dispatch_due_task(task, now=ref)
                results.append(res)
            return SchedulerTickReport(checked_at=ref, due_count=len(due_tasks), results=results)

    async def trigger_now(self, task_id: str) -> TaskTriggerResult:
        """手动立即触发一次指定定时任务（不改动原有的未来定期计划，一次性任务仍执行一次）。"""
        task = await self.get_task(task_id)
        now = datetime.now(timezone.utc)
        return await self._execute_task(task, now=now, advance_schedule=False, trigger_label="manual_trigger")

    async def _dispatch_due_task(self, task: ScheduledTaskItem, *, now: datetime) -> TaskTriggerResult:
        assert task.next_run_at is not None
        scheduled_at = _ensure_utc(task.next_run_at)
        delay_sec = (now - scheduled_at).total_seconds()
        is_misfired = delay_sec > task.misfire_grace_seconds

        if is_misfired and task.misfire_policy == MisfirePolicy.SKIP:
            next_at, still_enabled = self._advance_next_schedule(task, now=now)
            msg = f"离线错过触发点 {int(delay_sec)} 秒（策略：skip），已跳过并顺延至下一次执行。"
            updated = task.model_copy(
                update={
                    "enabled": still_enabled,
                    "next_run_at": next_at,
                    "last_status": "misfired_skipped",
                    "last_summary": msg,
                }
            )
            await self._store.update(updated)
            await self._emit_scheduler_event(task, summary=f"定时任务《{task.name}》错过已跳过", payload={"policy": "skip", "delay_sec": int(delay_sec)})
            return TaskTriggerResult(
                task_id=task.task_id,
                task_name=task.name,
                session_id=task.session_id,
                status="misfired_skipped",
                summary=msg,
                next_run_at=next_at,
            )

        if is_misfired and task.misfire_policy == MisfirePolicy.NOTIFY_ONLY:
            next_at, still_enabled = self._advance_next_schedule(task, now=now)
            msg = f"离线期间错过定时任务《{task.name}》（延迟 {int(delay_sec)} 秒，策略：notify_only，未自动补执行）。"
            updated = task.model_copy(
                update={
                    "enabled": still_enabled,
                    "next_run_at": next_at,
                    "last_status": "misfired_notified",
                    "last_summary": msg,
                }
            )
            await self._store.update(updated)
            await self._emit_scheduler_event(
                task,
                summary=f"定时任务《{task.name}》离线错过仅通知",
                payload={"policy": "notify_only", "delay_sec": int(delay_sec)},
            )
            notified = await self._notifier.notify(
                title=f"Lucid 定时任务错过提醒：{task.name}",
                message=msg,
                tag="task_misfire",
            )
            return TaskTriggerResult(
                task_id=task.task_id,
                task_name=task.name,
                session_id=task.session_id,
                status="misfired_notified",
                summary=msg,
                notified=notified,
                next_run_at=next_at,
            )

        label = "misfire_run_once" if is_misfired else "scheduled_due"
        return await self._execute_task(task, now=now, advance_schedule=True, trigger_label=label)

    async def _execute_task(
        self,
        task: ScheduledTaskItem,
        *,
        now: datetime,
        advance_schedule: bool,
        trigger_label: str,
    ) -> TaskTriggerResult:
        # 先推进下一次计划，防止任务执行耗时较长引发重复触发风暴
        if advance_schedule:
            next_at, still_enabled = self._advance_next_schedule(task, now=now)
        else:
            next_at, still_enabled = task.next_run_at, task.enabled

        working = task.model_copy(update={"enabled": still_enabled, "next_run_at": next_at})
        await self._store.update(working)

        await self._emit_scheduler_event(
            task,
            summary=f"心跳唤醒定时任务《{task.name}》（模式：{task.execution_mode}，原因：{trigger_label}）",
            payload={
                "action": "scheduler_wakeup",
                "task_id": task.task_id,
                "execution_mode": task.execution_mode,
                "memory_scope": task.memory_scope,
                "trigger_label": trigger_label,
            },
        )

        try:
            chat_resp = await self._chat_service.run_scheduled_task(
                task_id=task.task_id,
                task_name=task.name,
                display_session_id=task.session_id,
                prompt=task.prompt,
                persona=task.persona,
                execution_mode=task.execution_mode,
                memory_scope=task.memory_scope,
            )
            status = "waiting_approval" if chat_resp.pending_approvals else "succeeded"
            summary = " ".join(chat_resp.reply.split())[:320]

            # 跨天长期记忆自动沉淀：写入 lucid_episodes，方便用户在日常对话中随时回忆
            episode_id: Optional[str] = None
            if (
                self._memory_service is not None
                and status == "succeeded"
                and len(chat_resp.reply.strip()) >= 8
            ):
                try:
                    ep = await self._memory_service.create_episode(
                        title=f"[定时任务] {task.name}",
                        summary=chat_resp.reply.strip()[:800],
                        scope=task.memory_scope,
                        entities=[task.name],
                        tags=["scheduled_task", task.memory_scope],
                        importance=4,
                        source_type=EpisodeSourceType.SCHEDULED_TASK,
                        source_session_id=task.session_id,
                        source_run_id=chat_resp.run_id,
                    )
                    episode_id = ep.episode_id
                except Exception as exc:
                    logger.warning("定时任务结论沉淀情景记忆跳过 task_id=%s: %s", task.task_id, exc)

            finished = working.model_copy(
                update={
                    "last_run_at": now,
                    "last_status": status,
                    "last_summary": summary,
                    "last_run_id": chat_resp.run_id,
                    "run_count": task.run_count + 1,
                }
            )
            await self._store.update(finished)

            if chat_resp.pending_approvals:
                notified = await self._notifier.notify(
                    title=f"Lucid 定时任务待审批：{task.name}",
                    message=f"任务执行命中 {len(chat_resp.pending_approvals)} 项高风险操作，请审批确认：{summary[:120]}",
                    tag="task_waiting_approval",
                )
            else:
                notified = await self._notifier.notify(
                    title=f"Lucid 定时任务完成：{task.name}",
                    message=summary[:180] or "任务已执行完成。",
                    tag="task_completed",
                )

            return TaskTriggerResult(
                task_id=task.task_id,
                task_name=task.name,
                session_id=task.session_id,
                run_id=chat_resp.run_id,
                dag_run_id=chat_resp.dag_run_id,
                status=status,
                summary=summary,
                pending_approvals=list(chat_resp.pending_approvals),
                episode_id=episode_id,
                notified=notified,
                next_run_at=next_at,
            )
        except Exception as exc:
            logger.exception("定时任务执行异常 task_id=%s", task.task_id)
            err_msg = f"定时任务执行失败：{exc}"
            failed = working.model_copy(
                update={
                    "last_run_at": now,
                    "last_status": "failed",
                    "last_summary": err_msg[:320],
                    "run_count": task.run_count + 1,
                }
            )
            await self._store.update(failed)
            notified = await self._notifier.notify(
                title=f"Lucid 定时任务异常：{task.name}",
                message=err_msg[:180],
                tag="task_failed",
            )
            return TaskTriggerResult(
                task_id=task.task_id,
                task_name=task.name,
                session_id=task.session_id,
                status="failed",
                summary=err_msg,
                notified=notified,
                next_run_at=next_at,
            )

    async def _resolve_or_create_task_session(
        self,
        *,
        requested_session_id: Optional[str],
        task_id: str,
        task_name: str,
        trigger_type: TaskTriggerType,
        persona: str,
    ) -> str:
        if requested_session_id:
            existing = await self._sessions.get(requested_session_id)
            if existing is not None:
                return existing.session_id

        if trigger_type == TaskTriggerType.ONCE:
            inbox = await self._sessions.get(REMINDER_INBOX_SESSION_ID)
            if inbox is None:
                inbox = await self._sessions.create(
                    title="日程与提醒",
                    persona=persona,
                    session_id=REMINDER_INBOX_SESSION_ID,
                    session_type="task",
                    task_id=None,
                )
            return inbox.session_id

        dedicated = await self._sessions.create(
            title=f"[定时] {task_name.strip()[:28]}",
            persona=persona,
            session_type="task",
            task_id=task_id,
        )
        return dedicated.session_id

    @staticmethod
    def _advance_next_schedule(task: ScheduledTaskItem, *, now: datetime) -> tuple[Optional[datetime], bool]:
        if task.trigger_type == TaskTriggerType.ONCE:
            return None, False
        nxt = compute_next_run_at(
            trigger_type=task.trigger_type,
            cron_expr=task.cron_expr,
            interval_seconds=task.interval_seconds,
            run_at=task.run_at,
            after=now,
            is_initial=False,
        )
        return nxt, task.enabled

    async def _emit_scheduler_event(
        self,
        task: ScheduledTaskItem,
        *,
        summary: str,
        payload: dict[str, Any],
    ) -> None:
        recorder = RunEventRecorder(
            session_id=task.session_id,
            run_id=f"sch_{uuid4().hex[:10]}",
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )
        await recorder.emit(
            event_type=EventType.SYSTEM_ACTION,
            summary=summary,
            payload={"task_id": task.task_id, **payload},
        )
