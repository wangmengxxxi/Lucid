"""单次执行链路的透明事件记录器（自动递增 step_index、脱敏、落库并广播）。"""

import logging
from typing import Any, Optional

from lucid.schemas import EventType, LucidEvent

from .audit_store import AuditEventStore
from .event_bus import EventBus
from .redactor import redact_value

logger = logging.getLogger("lucid.observability")


class RunEventRecorder:
    """绑定单个 run_id 的事件记录器，通过 LangGraph configurable 注入以保证并发隔离。"""

    def __init__(
        self,
        *,
        session_id: str,
        run_id: str,
        event_bus: EventBus,
        audit_store: AuditEventStore,
        parent_run_id: Optional[str] = None,
        node_id: Optional[str] = None,
    ) -> None:
        self.session_id = session_id
        self.run_id = run_id
        self.parent_run_id = parent_run_id
        self.node_id = node_id
        self._event_bus = event_bus
        self._audit_store = audit_store
        self._step_index = 0
        self.events: list[LucidEvent] = []

    async def emit(
        self,
        *,
        event_type: EventType,
        summary: str,
        payload: Optional[dict[str, Any]] = None,
        duration_ms: Optional[int] = None,
        node_id: Optional[str] = None,
    ) -> LucidEvent:
        """构建、脱敏、持久化并实时推送一条透明事件。"""
        sanitized_payload = redact_value(payload or {})
        event = LucidEvent(
            event_type=event_type,
            session_id=self.session_id,
            run_id=self.run_id,
            step_index=self._step_index,
            parent_run_id=self.parent_run_id,
            node_id=node_id or self.node_id,
            duration_ms=duration_ms,
            summary=summary,
            payload=sanitized_payload if isinstance(sanitized_payload, dict) else {"value": sanitized_payload},
        )
        self._step_index += 1
        self.events.append(event)

        # 先推送实时流保证低延迟，再持久化用于历史回放
        self._event_bus.publish(event)
        try:
            await self._audit_store.save(event)
        except Exception:
            logger.exception("Failed to persist LucidEvent event_id=%s", event.event_id)
        return event
