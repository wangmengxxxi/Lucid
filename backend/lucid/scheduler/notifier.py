"""Windows 原生桌面通知封装（winotify + 测试用内存记录器，非 Windows 或禁停时优雅降级）。"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import sys
from typing import Protocol

logger = logging.getLogger("lucid.scheduler.notifier")


@dataclass(frozen=True)
class NotificationRecord:
    """已发出的桌面通知记录（便于审计与单测断言）。"""

    title: str
    message: str
    tag: str = "info"
    delivered: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class DesktopNotifier(Protocol):
    """桌面通知统一协议。"""

    async def notify(self, title: str, message: str, *, tag: str = "info") -> bool: ...


class WinotifyNotifier:
    """基于 winotify 的 Windows 原生 Toast 桌面通知器（无 GUI / 非 Windows / 关闭开关时平滑降级为日志）。"""

    def __init__(self, *, app_id: str = "Lucid AI 管家", enabled: bool = True) -> None:
        self._app_id = app_id
        self._enabled = enabled

    async def notify(self, title: str, message: str, *, tag: str = "info") -> bool:
        clean_title = title.strip()[:80] or "Lucid 通知"
        clean_msg = message.strip()[:240]
        if not self._enabled:
            logger.info("[DesktopNotify:disabled] [%s] %s - %s", tag, clean_title, clean_msg)
            return False

        if sys.platform != "win32":
            logger.info("[DesktopNotify:non-win32] [%s] %s - %s", tag, clean_title, clean_msg)
            return False

        def _send_toast() -> bool:
            try:
                from winotify import Notification, audio

                toast = Notification(
                    app_id=self._app_id,
                    title=clean_title,
                    msg=clean_msg,
                    duration="short",
                )
                toast.set_audio(audio.Default, loop=False)
                toast.show()
                return True
            except Exception as exc:
                logger.warning("winotify 桌面弹窗发送失败，已降级日志：%s", exc)
                return False

        return await asyncio.to_thread(_send_toast)


class InMemoryNotifier:
    """单元测试与无头评测专用桌面通知替身（零系统弹窗，完整记录供断言）。"""

    def __init__(self) -> None:
        self.records: list[NotificationRecord] = []

    async def notify(self, title: str, message: str, *, tag: str = "info") -> bool:
        self.records.append(
            NotificationRecord(title=title.strip(), message=message.strip(), tag=tag, delivered=True)
        )
        return True
