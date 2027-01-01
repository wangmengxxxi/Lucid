"""Lucid 后端应用入口与生命周期管理。"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import sys
from typing import Any, AsyncIterator, Callable, Optional, Sequence, Union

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
from lucid.config import (
    AppSettings,
    DatabaseManager,
    SQLiteDatabaseManager,
    WorkspacePaths,
    build_allowed_origins,
    get_settings,
    is_host_allowed,
    is_origin_allowed,
    verify_api_token,
)
from lucid.core import (
    ApprovalGuard,
    ApprovalStore,
    DAGOrchestrator,
    DAGPlanner,
    DAGRunStore,
    InMemoryApprovalStore,
    InMemoryDAGRunStore,
    PostgresApprovalStore,
    PostgresDAGRunStore,
    PromptBuilder,
    SqliteApprovalStore,
    SqliteDAGRunStore,
    SubagentRunner,
    ToolRouter,
    build_agent_graph,
    create_chat_model,
    create_deepseek_tool_descriptors,
    create_delegate_dag_tool,
    create_document_tool_descriptors,
    create_memory_chat_model,
    get_builtin_tools,
    get_workspace_tool_descriptors,
)
from lucid.mcp import MCPManager, ToolDescriptor
from lucid.memory import (
    ArtifactStore,
    EmbeddingClient,
    InMemoryArtifactStore,
    InMemoryMemoryStore,
    InMemoryMessageStore,
    MemoryConsolidator,
    MemoryRecallEngine,
    MemoryStore,
    MessageStore,
    NullEmbeddingClient,
    PostgresArtifactStore,
    PostgresMemoryStore,
    PostgresMessageStore,
    ProfileStore,
    SqliteArtifactStore,
    SqliteMemoryStore,
    SqliteMessageStore,
    create_embedding_client,
    create_memory_tools,
)
from lucid.observability import AuditEventStore, EventBus, PostgresAuditStore, SqliteAuditStore
from lucid.scheduler import (
    DesktopNotifier,
    HeartbeatScheduler,
    InMemoryNotifier,
    InMemoryTaskStore,
    PostgresTaskStore,
    SqliteTaskStore,
    TaskStore,
    WinotifyNotifier,
    create_scheduler_tool_descriptors,
)
from lucid.schemas import ApiResponse, RiskLevel
from lucid.service import (
    ApprovalService,
    ChatService,
    InMemoryRunStore,
    LLMConfigService,
    MemoryService,
    PostgresRunStore,
    PostgresSessionStore,
    RunManager,
    RunStore,
    SessionStore,
    SqliteRunStore,
    SqliteSessionStore,
)
from lucid.skills import SkillRegistry

logger = logging.getLogger("lucid")


@dataclass
class RuntimeDependencies:
    """可选依赖覆盖容器（单元测试可注入内存仓储与替身模型，零外部依赖回归）。"""

    db_manager: Optional[Any] = None
    checkpointer: Optional[Any] = None
    session_store: Optional[SessionStore] = None
    audit_store: Optional[AuditEventStore] = None
    message_store: Optional[MessageStore] = None
    memory_store: Optional[MemoryStore] = None
    artifact_store: Optional[ArtifactStore] = None
    profile_store: Optional[ProfileStore] = None
    embedding_client: Optional[EmbeddingClient] = None
    dag_store: Optional[DAGRunStore] = None
    approval_store: Optional[ApprovalStore] = None
    task_store: Optional[TaskStore] = None
    run_store: Optional[RunStore] = None
    notifier: Optional[DesktopNotifier] = None
    event_bus: Optional[EventBus] = None
    llm_resolver: Optional[Callable[[], BaseChatModel]] = None
    memory_llm_resolver: Optional[Callable[[], BaseChatModel]] = None
    planner_llm_resolver: Optional[Callable[[], BaseChatModel]] = None
    llm_config_service: Optional[LLMConfigService] = None
    probe_model_factory: Optional[Callable[..., BaseChatModel]] = None
    tools: Optional[Sequence[BaseTool | ToolDescriptor]] = None
    mcp_manager: Optional[MCPManager] = None
    skill_registry: Optional[SkillRegistry] = None
    enable_mcp: bool = True
    enable_skills: bool = True
    enable_memory_tools: bool = True
    enable_deepseek_tools: Optional[bool] = None
    enable_document_tools: bool = True
    enable_dag: bool = True
    enable_scheduler_loop: Optional[bool] = None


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

        profile_store = (
            deps.profile_store
            if (deps is not None and deps.profile_store is not None)
            else ProfileStore(paths, seed_default=True)
        )
        profile_store.ensure_default()

        prompt_builder = PromptBuilder(paths, profile_store=profile_store)
        prompt_builder.ensure_default_persona()

        managed_db: Optional[Union[DatabaseManager, SQLiteDatabaseManager]] = None
        fts5_enabled = False
        sqlite_vec_enabled = False
        pg_trgm_enabled = False
        pgvector_enabled = False

        in_memory_mode = deps is not None and deps.session_store is not None and deps.audit_store is not None
        if in_memory_mode:
            assert deps is not None and deps.session_store is not None and deps.audit_store is not None
            db_manager = deps.db_manager
            session_store = deps.session_store
            audit_store = deps.audit_store
            checkpointer = deps.checkpointer
            message_store: MessageStore = deps.message_store or InMemoryMessageStore()
            memory_store: MemoryStore = deps.memory_store or InMemoryMemoryStore()
            artifact_store: ArtifactStore = deps.artifact_store or InMemoryArtifactStore(paths)
            embedding_client: EmbeddingClient = deps.embedding_client or NullEmbeddingClient()
            dag_store: DAGRunStore = deps.dag_store or InMemoryDAGRunStore()
            approval_store: ApprovalStore = deps.approval_store or InMemoryApprovalStore()
            task_store: TaskStore = deps.task_store or InMemoryTaskStore()
            run_store: RunStore = deps.run_store or InMemoryRunStore()
            notifier: DesktopNotifier = deps.notifier or InMemoryNotifier()
        elif resolved_settings.is_sqlite:
            sqlite_db = SQLiteDatabaseManager(resolved_settings)
            await sqlite_db.startup()
            managed_db = sqlite_db
            db_manager = sqlite_db
            fts5_enabled = sqlite_db.fts5_enabled
            sqlite_vec_enabled = sqlite_db.sqlite_vec_enabled
            session_store = SqliteSessionStore(sqlite_db)
            audit_store = SqliteAuditStore(sqlite_db)
            checkpointer = sqlite_db.checkpointer
            message_store = (
                deps.message_store
                if (deps is not None and deps.message_store is not None)
                else SqliteMessageStore(sqlite_db)
            )
            memory_store = (
                deps.memory_store
                if (deps is not None and deps.memory_store is not None)
                else SqliteMemoryStore(
                    sqlite_db,
                    fts5_enabled=fts5_enabled,
                    sqlite_vec_enabled=sqlite_vec_enabled,
                )
            )
            artifact_store = (
                deps.artifact_store
                if (deps is not None and deps.artifact_store is not None)
                else SqliteArtifactStore(sqlite_db, paths)
            )
            embedding_client = (
                deps.embedding_client
                if (deps is not None and deps.embedding_client is not None)
                else create_embedding_client(resolved_settings)
            )
            dag_store = (
                deps.dag_store
                if (deps is not None and deps.dag_store is not None)
                else SqliteDAGRunStore(sqlite_db)
            )
            approval_store = (
                deps.approval_store
                if (deps is not None and deps.approval_store is not None)
                else SqliteApprovalStore(sqlite_db)
            )
            task_store = (
                deps.task_store
                if (deps is not None and deps.task_store is not None)
                else SqliteTaskStore(sqlite_db)
            )
            run_store = (
                deps.run_store
                if (deps is not None and deps.run_store is not None)
                else SqliteRunStore(sqlite_db)
            )
            notifier = (
                deps.notifier
                if (deps is not None and deps.notifier is not None)
                else WinotifyNotifier(
                    app_id=f"{resolved_settings.app_name} AI 管家",
                    enabled=resolved_settings.desktop_notifications_enabled,
                )
            )
        else:
            pg_db = DatabaseManager(resolved_settings)
            await pg_db.startup()
            managed_db = pg_db
            db_manager = pg_db
            assert pg_db.pool is not None
            pg_trgm_enabled = pg_db.pg_trgm_enabled
            pgvector_enabled = pg_db.pgvector_enabled
            session_store = PostgresSessionStore(pg_db.pool)
            audit_store = PostgresAuditStore(pg_db.pool)
            checkpointer = pg_db.checkpointer
            message_store = (
                deps.message_store
                if (deps is not None and deps.message_store is not None)
                else PostgresMessageStore(pg_db.pool)
            )
            memory_store = (
                deps.memory_store
                if (deps is not None and deps.memory_store is not None)
                else PostgresMemoryStore(
                    pg_db.pool,
                    pg_trgm_enabled=pg_trgm_enabled,
                    pgvector_enabled=pgvector_enabled,
                )
            )
            artifact_store = (
                deps.artifact_store
                if (deps is not None and deps.artifact_store is not None)
                else PostgresArtifactStore(pg_db.pool, paths)
            )
            embedding_client = (
                deps.embedding_client
                if (deps is not None and deps.embedding_client is not None)
                else create_embedding_client(resolved_settings)
            )
            dag_store = (
                deps.dag_store
                if (deps is not None and deps.dag_store is not None)
                else PostgresDAGRunStore(pg_db.pool)
            )
            approval_store = (
                deps.approval_store
                if (deps is not None and deps.approval_store is not None)
                else PostgresApprovalStore(pg_db.pool)
            )
            task_store = (
                deps.task_store
                if (deps is not None and deps.task_store is not None)
                else PostgresTaskStore(pg_db.pool)
            )
            run_store = (
                deps.run_store
                if (deps is not None and deps.run_store is not None)
                else PostgresRunStore(pg_db.pool)
            )
            notifier = (
                deps.notifier
                if (deps is not None and deps.notifier is not None)
                else WinotifyNotifier(
                    app_id=f"{resolved_settings.app_name} AI 管家",
                    enabled=resolved_settings.desktop_notifications_enabled,
                )
            )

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
            mcp_manager = MCPManager(
                paths,
                seed_defaults=enable_mcp,
                allow_shell_commands=resolved_settings.mcp_allow_shell_commands,
            )
        if enable_mcp:
            await mcp_manager.startup()

        cached_llm: list[BaseChatModel] = []
        cached_mem_llm: list[BaseChatModel] = []

        def _invalidate_llm_cache() -> None:
            cached_llm.clear()
            cached_mem_llm.clear()

        llm_config_service = (
            deps.llm_config_service
            if (deps is not None and deps.llm_config_service is not None)
            else LLMConfigService(
                settings=resolved_settings,
                paths=paths,
                on_change=_invalidate_llm_cache,
                probe_model_factory=(deps.probe_model_factory if deps is not None else None),
            )
        )

        def default_llm_resolver() -> BaseChatModel:
            if not cached_llm:
                cached_llm.append(create_chat_model(resolved_settings))
            return cached_llm[0]

        def default_memory_llm_resolver() -> BaseChatModel:
            if not cached_mem_llm:
                cached_mem_llm.append(create_memory_chat_model(resolved_settings))
            return cached_mem_llm[0]

        llm_resolver = (
            deps.llm_resolver
            if (deps is not None and deps.llm_resolver is not None)
            else default_llm_resolver
        )
        memory_llm_resolver = (
            deps.memory_llm_resolver
            if (deps is not None and deps.memory_llm_resolver is not None)
            else (deps.llm_resolver if (deps is not None and deps.llm_resolver is not None) else default_memory_llm_resolver)
        )

        # 初始化 Phase 3 四层记忆服务（前置召回 + 结构化摘要/后台提炼 + Artifact 大引用）
        recall_engine = MemoryRecallEngine(
            memory_store=memory_store,
            embedding_client=embedding_client,
            top_k=resolved_settings.memory_recall_top_k,
            min_score=resolved_settings.memory_recall_min_score,
        )
        consolidator = MemoryConsolidator(
            memory_store=memory_store,
            embedding_client=embedding_client,
            llm_resolver=memory_llm_resolver,
        )
        memory_service = MemoryService(
            profile_store=profile_store,
            memory_store=memory_store,
            artifact_store=artifact_store,
            embedding_client=embedding_client,
            recall_engine=recall_engine,
            consolidator=consolidator,
            message_store=message_store,
            fts5_enabled=fts5_enabled,
            sqlite_vec_enabled=sqlite_vec_enabled,
            pg_trgm_enabled=pg_trgm_enabled,
            pgvector_enabled=pgvector_enabled,
        )

        # 初始化 Phase 4B HITL 风险分级审批拦截器
        approval_guard = ApprovalGuard(
            approval_store=approval_store,
            memory_service=memory_service,
            notifier=notifier,
            confirm_local_write=resolved_settings.approval_confirm_local_write,
            expire_hours=resolved_settings.approval_expire_hours,
        )

        load_skill_tool = skill_registry.create_load_skill_tool()
        memory_tools = create_memory_tools(memory_service)
        workspace_tool_descriptors = get_workspace_tool_descriptors()
        enable_deepseek_tools = (
            deps.enable_deepseek_tools
            if (deps is not None and deps.enable_deepseek_tools is not None)
            else resolved_settings.deepseek_tools_enabled
        )
        enable_document_tools = deps.enable_document_tools if deps is not None else True
        deepseek_tool_descriptors = (
            create_deepseek_tool_descriptors(
                settings=resolved_settings,
                paths=paths,
                llm_config_service=llm_config_service,
            )
            if enable_deepseek_tools
            else []
        )
        document_tool_descriptors = (
            create_document_tool_descriptors(
                settings=resolved_settings,
                paths=paths,
                llm_config_service=llm_config_service,
            )
            if enable_document_tools
            else []
        )
        scheduler_tool_descriptors: list[ToolDescriptor] = []
        enable_memory_tools = deps.enable_memory_tools if deps is not None else True
        enable_dag = deps.enable_dag if deps is not None else True
        planner_llm_resolver = (
            deps.planner_llm_resolver
            if (deps is not None and deps.planner_llm_resolver is not None)
            else llm_resolver
        )

        def aggregate_base_tools() -> list[ToolDescriptor]:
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
            combined.extend(workspace_tool_descriptors)
            if deepseek_tool_descriptors:
                combined.extend(deepseek_tool_descriptors)
            if document_tool_descriptors:
                combined.extend(document_tool_descriptors)
            if enable_memory_tools:
                combined.extend(
                    ToolDescriptor(
                        tool=t,
                        source="builtin",
                        raw_name=t.name,
                        risk_level=RiskLevel.READ_ONLY,
                    )
                    for t in memory_tools
                )
            if scheduler_tool_descriptors:
                combined.extend(scheduler_tool_descriptors)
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

        # 初始化 Phase 4A 动态 DAG 多 Agent 编排引擎（接入 HITL 审批门控）
        dag_planner = DAGPlanner(
            llm_resolver=planner_llm_resolver,
            max_nodes=resolved_settings.dag_max_nodes,
            max_depth=resolved_settings.dag_max_depth,
            max_skills_per_node=resolved_settings.dag_max_skills_per_node,
        )
        subagent_runner = SubagentRunner(
            llm_resolver=llm_resolver,
            tools_provider=aggregate_base_tools,
            event_bus=event_bus,
            audit_store=audit_store,
            skill_registry=skill_registry if enable_skills else None,
            memory_service=memory_service,
            approval_guard=approval_guard,
            model_name=lambda: resolved_settings.llm_model,
            max_steps=resolved_settings.dag_node_max_steps,
            default_timeout_sec=resolved_settings.dag_node_timeout_sec,
            artifact_offload_chars=resolved_settings.artifact_offload_chars,
            max_repeat_tool_calls=resolved_settings.agent_max_repeat_tool_calls,
            max_consecutive_tool_errors=resolved_settings.agent_max_consecutive_tool_errors,
            max_node_tokens=resolved_settings.agent_max_run_tokens,
        )
        dag_orchestrator = DAGOrchestrator(
            planner=dag_planner,
            subagent_runner=subagent_runner,
            dag_store=dag_store,
            tools_provider=aggregate_base_tools,
            skill_registry=skill_registry if enable_skills else None,
            max_concurrency=resolved_settings.dag_max_concurrency,
            max_replans=resolved_settings.dag_max_replans,
        )
        delegate_dag_tool = create_delegate_dag_tool(dag_orchestrator)

        def aggregate_tools() -> list[ToolDescriptor]:
            items = aggregate_base_tools()
            if enable_dag and (deps is None or deps.tools is None):
                items.append(
                    ToolDescriptor(
                        tool=delegate_dag_tool,
                        source="builtin",
                        raw_name="delegate_dag_plan",
                        risk_level=RiskLevel.READ_ONLY,
                        timeout_sec=max(
                            resolved_settings.long_run_timeout_sec,
                            resolved_settings.dag_node_timeout_sec * 3,
                        ),
                    )
                )
            return items

        hard_max_tokens = int(
            resolved_settings.context_budget_tokens * resolved_settings.context_hard_token_ratio
        )
        graph = build_agent_graph(
            llm_resolver=llm_resolver,
            tools_provider=aggregate_tools,
            skill_index_provider=(skill_registry.build_skill_index_prompt if enable_skills else None),
            prompt_builder=prompt_builder,
            tool_router=ToolRouter(max_tools=38),
            checkpointer=checkpointer,
            memory_service=memory_service,
            consolidator=consolidator,
            approval_guard=approval_guard,
            model_name=lambda: resolved_settings.llm_model,
            trigger_turns=resolved_settings.context_hard_trigger_turns,
            keep_turns=resolved_settings.context_keep_turns,
            max_tokens=hard_max_tokens,
            artifact_offload_chars=resolved_settings.artifact_offload_chars,
            tool_fold_after_turns=resolved_settings.tool_fold_after_turns,
            tool_fold_min_chars=resolved_settings.tool_fold_min_chars,
            max_steps=resolved_settings.agent_max_steps,
            max_repeat_tool_calls=resolved_settings.agent_max_repeat_tool_calls,
            max_consecutive_tool_errors=resolved_settings.agent_max_consecutive_tool_errors,
            max_run_tokens=resolved_settings.agent_max_run_tokens,
        )
        chat_service = ChatService(
            graph=graph,
            session_store=session_store,
            audit_store=audit_store,
            event_bus=event_bus,
            checkpointer=checkpointer,
            message_store=message_store,
            memory_service=memory_service,
            dag_orchestrator=dag_orchestrator if enable_dag else None,
            dag_store=dag_store,
            approval_store=approval_store,
            llm_resolver=llm_resolver,
            prompt_builder=prompt_builder,
            settings=resolved_settings,
            paths=paths,
        )
        approval_service = ApprovalService(
            approval_store=approval_store,
            tools_provider=aggregate_tools,
            event_bus=event_bus,
            audit_store=audit_store,
            message_store=message_store,
            memory_service=memory_service,
            dag_orchestrator=dag_orchestrator if enable_dag else None,
            graph=graph,
            run_store=run_store,
            session_store=session_store,
            notifier=notifier,
            artifact_offload_chars=resolved_settings.artifact_offload_chars,
        )
        enable_scheduler_loop = (
            deps.enable_scheduler_loop
            if (deps is not None and deps.enable_scheduler_loop is not None)
            else (resolved_settings.scheduler_enabled and not in_memory_mode)
        )
        scheduler = HeartbeatScheduler(
            task_store=task_store,
            session_store=session_store,
            chat_service=chat_service,
            event_bus=event_bus,
            audit_store=audit_store,
            notifier=notifier,
            memory_service=memory_service,
            poll_interval_sec=resolved_settings.scheduler_poll_interval_sec,
            enabled=enable_scheduler_loop,
        )
        scheduler_tool_descriptors.extend(create_scheduler_tool_descriptors(scheduler))
        scheduler.start()

        run_manager = RunManager(
            run_store=run_store,
            chat_service=chat_service,
            event_bus=event_bus,
            audit_store=audit_store,
            message_store=message_store,
            notifier=notifier,
            long_run_timeout_sec=resolved_settings.long_run_timeout_sec,
            heartbeat_sec=resolved_settings.long_run_heartbeat_sec,
            notify_threshold_sec=resolved_settings.long_run_notify_threshold_sec,
        )
        await run_manager.startup_recover()

        app.state.settings = resolved_settings
        app.state.paths = paths
        app.state.llm_config_service = llm_config_service
        app.state.db_manager = db_manager
        app.state.audit_store = audit_store
        app.state.event_bus = event_bus
        app.state.mcp_manager = mcp_manager
        app.state.skill_registry = skill_registry
        app.state.memory_service = memory_service
        app.state.message_store = message_store
        app.state.dag_store = dag_store
        app.state.dag_orchestrator = dag_orchestrator
        app.state.approval_store = approval_store
        app.state.approval_guard = approval_guard
        app.state.approval_service = approval_service
        app.state.task_store = task_store
        app.state.run_store = run_store
        app.state.run_manager = run_manager
        app.state.scheduler = scheduler
        app.state.notifier = notifier
        app.state.chat_service = chat_service

        logger.info(
            "Lucid backend started | env=%s | version=%s | db=%s | mcp_servers=%d | skills=%d | memory_mode=%s | scheduler=%s",
            resolved_settings.env,
            __version__,
            resolved_settings.masked_database_url(),
            len(mcp_manager.list_statuses()),
            len(skill_registry.list_skills()),
            memory_service.retrieval_mode,
            enable_scheduler_loop,
        )
        try:
            yield
        finally:
            await run_manager.shutdown(timeout=4.0)
            await scheduler.stop()
            await chat_service.drain_background_tasks(timeout=5.0)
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

    # H1: 本地安全边界中间件（防 DNS Rebinding、跨站简单请求 CSRF 与可选 API Token 强制校验）
    @app.middleware("http")
    async def local_security_middleware(request: Request, call_next: Callable[[Request], Any]) -> Any:
        if request.method == "OPTIONS":
            return await call_next(request)

        if not is_host_allowed(request.headers.get("host"), resolved_settings):
            body = ApiResponse.fail(message="安全拦截：拒绝未授权 Host 请求", code=403)
            return JSONResponse(status_code=403, content=body.model_dump())

        origin = request.headers.get("origin")
        if origin and not is_origin_allowed(origin, resolved_settings):
            body = ApiResponse.fail(message="安全拦截：拒绝未授权跨站 Origin 请求", code=403)
            return JSONResponse(status_code=403, content=body.model_dump())

        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site == "cross-site" and (not origin or not is_origin_allowed(origin, resolved_settings)):
            body = ApiResponse.fail(message="安全拦截：拒绝跨站请求（CSRF 防护）", code=403)
            return JSONResponse(status_code=403, content=body.model_dump())

        if request.url.path.startswith("/api/"):
            allow_query_token = request.method == "GET" and request.url.path.startswith("/api/files/")
            query_token = request.query_params.get("token") if allow_query_token else None
            if not verify_api_token(
                settings=resolved_settings,
                headers=request.headers,
                query_token=query_token,
            ):
                body = ApiResponse.fail(message="未授权访问：缺少或无效的本地 API Token", code=401)
                return JSONResponse(status_code=401, content=body.model_dump())

        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(build_allowed_origins(resolved_settings)),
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


def selector_loop_factory() -> asyncio.AbstractEventLoop:
    """显式创建 SelectorEventLoop 实例，避免 uvicorn 0.34+ 在 Windows 非 reload 模式下切回 ProactorEventLoop 导致 psycopg 报错。"""
    return asyncio.SelectorEventLoop()


def run() -> None:
    """命令行启动入口：python -m lucid.main"""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "lucid.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.env == "development",
        loop="lucid.main:selector_loop_factory",
    )


if __name__ == "__main__":
    run()
