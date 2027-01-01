"""健康检查与基础运行状态接口。"""

from fastapi import APIRouter, Request

from lucid import __version__
from lucid.config import AppSettings, WorkspacePaths
from lucid.schemas import ApiResponse, HealthData

router = APIRouter(tags=["System"])


@router.get("/health", response_model=ApiResponse[HealthData], summary="服务健康检查")
async def health_check(request: Request) -> ApiResponse[HealthData]:
    """返回服务状态、版本、数据库（SQLite/PostgreSQL）连通性与本地工作区就绪情况。"""
    settings: AppSettings = request.app.state.settings
    paths: WorkspacePaths = request.app.state.paths
    db_manager = getattr(request.app.state, "db_manager", None)
    database_connected = await db_manager.ping() if db_manager is not None else False

    workspace_ready = all(
        directory.is_dir()
        for directory in (paths.root, paths.memory_dir, paths.personas_dir, paths.logs_dir)
    )
    return ApiResponse.ok(
        HealthData(
            status="ok",
            app_name=settings.app_name,
            version=__version__,
            env=settings.env,
            database_target=settings.masked_database_url(),
            database_connected=database_connected,
            workspace_dir=str(paths.root),
            workspace_ready=workspace_ready,
        )
    )
