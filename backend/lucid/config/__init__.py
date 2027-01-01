"""配置层：强类型应用配置、本地工作区路径与数据库（SQLite 默认 / PostgreSQL 可选）连接管理。"""

from .database import DatabaseManager, ensure_database_exists
from .paths import WorkspacePaths
from .security import (
    build_allowed_origins,
    is_host_allowed,
    is_origin_allowed,
    verify_api_token,
)
from .settings import AppSettings, get_settings
from .sqlite_database import (
    SQLiteDatabaseManager,
    dt_to_iso,
    iso_to_dt,
    json_dumps,
    json_loads,
    pack_embedding,
    unpack_embedding,
)

__all__ = [
    "AppSettings",
    "DatabaseManager",
    "SQLiteDatabaseManager",
    "WorkspacePaths",
    "build_allowed_origins",
    "dt_to_iso",
    "ensure_database_exists",
    "get_settings",
    "is_host_allowed",
    "is_origin_allowed",
    "iso_to_dt",
    "json_dumps",
    "json_loads",
    "pack_embedding",
    "unpack_embedding",
    "verify_api_token",
]
