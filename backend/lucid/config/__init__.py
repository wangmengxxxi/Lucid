"""配置层：强类型应用配置与本地工作区路径管理。"""

from .paths import WorkspacePaths
from .settings import AppSettings, get_settings

__all__ = ["AppSettings", "WorkspacePaths", "get_settings"]
