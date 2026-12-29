"""本地工作区目录与文件路径统一管理。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkspacePaths:
    """集中定义 workspace/ 下的所有运行时目录与关键文件位置。"""

    root: Path

    @property
    def memory_dir(self) -> Path:
        return self.root / "memory"

    @property
    def personas_dir(self) -> Path:
        return self.root / "personas"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def state_db_path(self) -> Path:
        return self.root / "state.sqlite3"

    @property
    def memory_db_path(self) -> Path:
        return self.memory_dir / "memory.sqlite3"

    @property
    def profile_path(self) -> Path:
        return self.memory_dir / "profile.md"

    @property
    def default_persona_path(self) -> Path:
        return self.personas_dir / "default.md"

    @property
    def mcp_config_path(self) -> Path:
        return self.root / "mcp_servers.json"

    @property
    def tasks_db_path(self) -> Path:
        return self.root / "tasks.sqlite3"

    def ensure_dirs(self) -> None:
        """按需创建所有运行时基础目录（幂等操作）。"""
        for directory in (
            self.root,
            self.memory_dir,
            self.personas_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
