"""健康检查与基础运行状态接口。"""

from fastapi import APIRouter, Request

from lucid import __version__
from lucid.config import AppSettings, WorkspacePaths
from lucid.schemas import ApiResponse, HealthData

router = APIRouter(tags=["System"])


@router.get("/health", response_model=ApiResponse[HealthData], summary="服务健康检查")
async def health_check(request: Request) -> ApiResponse[HealthData]:
    """返回服务状态、版本及本地工作区初始化情况。"""
    settings: AppSettings = request.app.state.settings
    paths: WorkspacePaths = request.app.state.paths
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
            workspace_dir=str(paths.root),
            workspace_ready=workspace_ready,
        )
    )
