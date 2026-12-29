"""Lucid 后端应用入口与生命周期管理。"""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from lucid import __version__
from lucid.api import api_router
from lucid.config import AppSettings, WorkspacePaths, get_settings
from lucid.schemas import ApiResponse

logger = logging.getLogger("lucid")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def create_app(settings: Optional[AppSettings] = None) -> FastAPI:
    """应用工厂：支持传入自定义配置（便于测试隔离与多环境启动）。"""
    resolved_settings = settings or get_settings()
    paths = WorkspacePaths(root=resolved_settings.workspace_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging(resolved_settings.log_level)
        paths.ensure_dirs()
        app.state.settings = resolved_settings
        app.state.paths = paths
        logger.info(
            "Lucid backend started | env=%s | version=%s | workspace=%s",
            resolved_settings.env,
            __version__,
            paths.root,
        )
        yield
        logger.info("Lucid backend shutting down cleanly.")

    app = FastAPI(
        title=f"{resolved_settings.app_name} Backend",
        version=__version__,
        description="本地常驻、全链路透明可观测的个人主动式 AI 管家后端服务",
        lifespan=lifespan,
    )

    # 预绑定，防止极端情况下未触发 lifespan 直接访问 app.state 报错
    app.state.settings = resolved_settings
    app.state.paths = paths

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        body = ApiResponse.fail(message="服务内部异常，请查看本地后端日志", code=500)
        return JSONResponse(status_code=500, content=body.model_dump())

    app.include_router(api_router)
    return app


app = create_app()


def run() -> None:
    """命令行启动入口：python -m lucid.main"""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "lucid.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.env == "development",
    )


if __name__ == "__main__":
    run()
