"""Windows 专属 Proactor 事件循环桥接线程。

说明：在 Windows 上 psycopg 异步连接池强制要求主事件循环为 SelectorEventLoop，
但 asyncio 子进程（MCP stdio_client）需要 ProactorEventLoop。
通过独立后台 Proactor 线程执行 MCP 进程 I/O，两者互不冲突且完全非阻塞 await。
"""

import asyncio
import sys
import threading
from typing import Any, Coroutine, Optional, TypeVar

T = TypeVar("T")


class DedicatedProactorBridge:
    """按需运行在独立线程中的 ProactorEventLoop 桥接器（非 Windows 自动直通当前循环）。"""

    def __init__(self) -> None:
        self._use_thread = sys.platform == "win32"
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()

    def start(self) -> None:
        if not self._use_thread or self._thread is not None:
            return

        def _worker() -> None:
            loop = asyncio.ProactorEventLoop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._ready.set()
            try:
                loop.run_forever()
            finally:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()

        self._thread = threading.Thread(target=_worker, name="lucid-mcp-proactor", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    async def run(self, coro: Coroutine[Any, Any, T]) -> T:
        """在目标循环中执行协程并在调用方循环中非阻塞等待结果。"""
        if not self._use_thread:
            return await coro
        if self._loop is None:
            self.start()
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return await asyncio.wrap_future(future)

    def stop(self) -> None:
        if not self._use_thread or self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._loop = None
        self._thread = None
        self._ready.clear()
