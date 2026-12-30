"""Lucid 后端应用入口与生命周期管理。"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import sys
from typing import Any, AsyncIterator, Callable, Optional, Sequence

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

# Windows 上 psycopg 异步连接池要求 SelectorEventLoop（不支持默认 ProactorEventLoop）
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from lucid import __version__
from lucid.api import api_router
from lucid.config import AppSettings, DatabaseManager, WorkspacePaths, get_settings
from lucid.core import (
    PromptBuilder,
    ToolRouter,
    build_agent_graph,
    create_chat_model,
    get_builtin_tools,
)
from lucid.mcp import MCPManager, ToolDescriptor
from lucid.observability import AuditEventStore, EventBus, PostgresAuditStore
from lucid.schemas import ApiResponse, RiskLevel
from lucid.service import ChatService, PostgresSessionStore, SessionStore
from lucid.skills import SkillRegistry

logger = logging.getLogger("lucid")


@dataclass
class RuntimeDependencies:
    """可选依赖覆盖容器（单元测试可注入内存仓储与替身模型，零外部依赖回归）。"""

    db_manager: Optional[Any] = None
    checkpointer: Optional[Any] = None
    session_store: Optional[SessionStore] = None
    audit_store: Optional[AuditEventStore] = None
    event_bus: Optional[EventBus] = None
    llm_resolver: Optional[Callable[[], BaseChatModel]] = None
    tools: Optional[Sequence[BaseTool | ToolDescriptor]] = None
    mcp_manager: Optional[MCPManager] = None
    skill_registry: Optional[SkillRegistry] = None
    enable_mcp: bool = True
    enable_skills: bool = True


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def create_app(
    settings: Optional[AppSettings] = None,
    *,
    deps: Optional[RuntimeDependencies] = None,
) -> FastAPI:
    """应用工厂：支持传入自定义配置与测试依赖注入。"""
    resolved_settings = settings or get_settings()
    paths = WorkspacePaths(root=resolved_settings.workspace_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _configure_logging(resolved_settings.log_level)
        paths.ensure_dirs()
        prompt_builder = PromptBuilder(paths)
        prompt_builder.ensure_default_persona()

        managed_db: Optional[DatabaseManager] = None
        if deps is not None and deps.session_store is not None and deps.audit_store is not None:
            db_manager = deps.db_manager
            session_store = deps.session_store
            audit_store = deps.audit_store
            checkpointer = deps.checkpointer
        else:
            managed_db = DatabaseManager(resolved_settings)
            await managed_db.startup()
            db_manager = managed_db
            assert managed_db.pool is not None
            session_store = PostgresSessionStore(managed_db.pool)
            audit_store = PostgresAuditStore(managed_db.pool)
            checkpointer = managed_db.checkpointer

        event_bus = deps.event_bus if (deps is not None and deps.event_bus is not None) else EventBus()

        # 初始化渐进式 Skill 注册中心
        enable_skills = deps.enable_skills if deps is not None else True
        if deps is not None and deps.skill_registry is not None:
            skill_registry = deps.skill_registry
        else:
            skill_registry = SkillRegistry(paths, seed_defaults=enable_skills)
        if enable_skills:
            skill_registry.startup()
        else:
            skill_registry.reload()

        # 初始化多 MCP 客户端管理器（单 Server 失败隔离，不阻塞后端启动）
        enable_mcp = deps.enable_mcp if deps is not None else True
        if deps is not None and deps.mcp_manager is not None:
            mcp_manager = deps.mcp_manager
        else:
            mcp_manager = MCPManager(paths, seed_defaults=enable_mcp)
        if enable_mcp:
            await mcp_manager.startup()

        cached_llm: list[BaseChatModel] = []

        def default_llm_resolver() -> BaseChatModel:
            if not cached_llm:
                cached_llm.append(create_chat_model(resolved_settings))
            return cached_llm[0]

        llm_resolver = (
            deps.llm_resolver
            if (deps is not None and deps.llm_resolver is not None)
            else default_llm_resolver
        )

        load_skill_tool = skill_registry.create_load_skill_tool()

        def aggregate_tools() -> list[ToolDescriptor]:
            if deps is not None and deps.tools is not None:
                custom_items: list[ToolDescriptor] = []
                for item in deps.tools:
                    if isinstance(item, ToolDescriptor):
                        custom_items.append(item)
                    else:
                        custom_items.append(
                            ToolDescriptor(
                                tool=item,
                                source="builtin",
                                raw_name=item.name,
                                risk_level=RiskLevel.READ_ONLY,
                            )
                        )
                return custom_items

            combined: list[ToolDescriptor] = [
                ToolDescriptor(
                    tool=t,
                    source="builtin",
                    raw_name=t.name,
                    risk_level=RiskLevel.READ_ONLY,
                )
                for t in get_builtin_tools()
            ]
            if enable_skills:
                combined.append(
                    ToolDescriptor(
                        tool=load_skill_tool,
                        source="skill",
                        raw_name="load_skill",
                        risk_level=RiskLevel.READ_ONLY,
                    )
                )
            if enable_mcp:
                combined.extend(mcp_manager.get_tool_descriptors())
            return combined

        graph = build_agent_graph(
            llm_resolver=llm_resolver,
            tools_provider=aggregate_tools,
            skill_index_provider=(skill_registry.build_skill_index_prompt if enable_skills else None),
            prompt_builder=prompt_builder,
            tool_router=ToolRouter(max_tools=15),
            checkpointer=checkpointer,
            model_name=resolved_settings.llm_model,
        )
        chat_service = ChatService(
            graph=graph,
            session_store=session_store,
            audit_store=audit_store,
            event_bus=event_bus,
            checkpointer=checkpointer,
        )

        app.state.settings = resolved_settings
        app.state.paths = paths
        app.state.db_manager = db_manager
        app.state.audit_store = audit_store
        app.state.event_bus = event_bus
        app.state.mcp_manager = mcp_manager
        app.state.skill_registry = skill_registry
        app.state.chat_service = chat_service

        logger.info(
            "Lucid backend started | env=%s | version=%s | db=%s | mcp_servers=%d | skills=%d",
            resolved_settings.env,
            __version__,
            resolved_settings.masked_database_url(),
            len(mcp_manager.list_statuses()),
            len(skill_registry.list_skills()),
        )
        try:
            yield
        finally:
            if enable_mcp:
                await mcp_manager.shutdown()
            if managed_db is not None:
                await managed_db.shutdown()
            logger.info("Lucid backend shutting down cleanly.")

    app = FastAPI(
        title=f"{resolved_settings.app_name} Backend",
        version=__version__,
        description="本地常驻、全链路透明可观测的个人主动式 AI 管家后端服务",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.paths = paths

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        body = ApiResponse.fail(message=str(exc.detail), code=exc.status_code)
        return JSONResponse(status_code=exc.status_code, content=body.model_dump())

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
        loop="asyncio",
    )


if __name__ == "__main__":
    run()
