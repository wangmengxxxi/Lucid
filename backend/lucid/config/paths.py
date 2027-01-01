"""本地工作区目录与可读配置文件路径统一管理。"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkspacePaths:
    """集中定义 workspace/ 下的本地目录与可读配置文件位置（默认 SQLite 嵌入式数据库位于 workspace/lucid.db）。"""

    root: Path

    @property
    def memory_dir(self) -> Path:
        return self.root / "memory"

    @property
    def personas_dir(self) -> Path:
        return self.root / "personas"

    @property
    def skills_dir(self) -> Path:
        return self.root / "skills"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def drafts_dir(self) -> Path:
        return self.root / "drafts"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def uploads_dir(self) -> Path:
        return self.root / "uploads"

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
    def llm_config_path(self) -> Path:
        return self.root / "llm_config.json"

    @property
    def sqlite_db_path(self) -> Path:
        return self.root / "lucid.db"

    def ensure_dirs(self) -> None:
        """按需创建所有运行时基础目录（幂等操作）。"""
        for directory in (
            self.root,
            self.memory_dir,
            self.personas_dir,
            self.skills_dir,
            self.logs_dir,
            self.drafts_dir,
            self.artifacts_dir,
            self.uploads_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
