"""内存异步发布-订阅事件总线（负责将 LucidEvent 实时广播到 WebSocket 前端）。"""

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import AsyncIterator

from lucid.schemas import LucidEvent


class EventBus:
    """按 session_id 隔离的内存异步事件总线，慢消费者自动丢弃最旧帧不阻塞主执行链路。"""

    def __init__(self, max_queue_size: int = 256) -> None:
        self._max_queue_size = max_queue_size
        self._subscribers: dict[str, set[asyncio.Queue[LucidEvent]]] = defaultdict(set)

    @asynccontextmanager
    async def subscribe(self, session_id: str) -> AsyncIterator[asyncio.Queue[LucidEvent]]:
        """订阅指定 session_id（或 '*' 全局通配）的实时事件流。"""
        queue: asyncio.Queue[LucidEvent] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers[session_id].add(queue)
        try:
            yield queue
        finally:
            self._subscribers[session_id].discard(queue)
            if not self._subscribers[session_id]:
                self._subscribers.pop(session_id, None)

    def publish(self, event: LucidEvent) -> None:
        """非阻塞广播事件到当前会话订阅者与全局订阅者。"""
        targets: list[asyncio.Queue[LucidEvent]] = []
        if event.session_id in self._subscribers:
            targets.extend(self._subscribers[event.session_id])
        if "*" in self._subscribers:
            targets.extend(self._subscribers["*"])

        for queue in targets:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
