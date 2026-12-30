"""配置层：强类型应用配置、本地工作区路径与 PostgreSQL 连接管理。"""

from .database import DatabaseManager, ensure_database_exists
from .paths import WorkspacePaths
from .security import (
    build_allowed_origins,
    is_host_allowed,
    is_origin_allowed,
    verify_api_token,
)
from .settings import AppSettings, get_settings

__all__ = [
    "AppSettings",
    "DatabaseManager",
    "WorkspacePaths",
    "build_allowed_origins",
    "ensure_database_exists",
    "get_settings",
    "is_host_allowed",
    "is_origin_allowed",
    "verify_api_token",
]
