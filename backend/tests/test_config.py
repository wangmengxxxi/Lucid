"""配置层与工作区路径初始化单元测试。"""

from pathlib import Path

from pydantic import ValidationError
import pytest

from lucid.config import AppSettings, WorkspacePaths


def test_settings_defaults_and_cors_parsing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LUCID_PORT", "9001")
    monkeypatch.setenv("LUCID_DATABASE_URL", "postgresql://lucid:secret123@db.example.local:5432/lucid")
    monkeypatch.setenv("LUCID_DB_POOL_MIN_SIZE", "2")
    monkeypatch.setenv("LUCID_DB_POOL_MAX_SIZE", "8")
    monkeypatch.setenv("LUCID_WORKSPACE_DIR", str(tmp_path / "custom_ws"))
    monkeypatch.setenv("LUCID_CORS_ORIGINS", "http://localhost:3000, tauri://localhost")

    settings = AppSettings(_env_file=None)

    assert settings.app_name == "Lucid"
    assert settings.port == 9001
    assert settings.db_pool_min_size == 2
    assert settings.db_pool_max_size == 8
    assert settings.masked_database_url() == "postgresql://lucid:***@db.example.local:5432/lucid"
    assert settings.workspace_dir == (tmp_path / "custom_ws").resolve()
    assert settings.cors_origins == ["http://localhost:3000", "tauri://localhost"]


def test_settings_rejects_invalid_database_url_or_pool_bounds() -> None:
    with pytest.raises(ValidationError):
        AppSettings(_env_file=None, database_url="sqlite:///local.db")

    with pytest.raises(ValidationError):
        AppSettings(_env_file=None, db_pool_min_size=10, db_pool_max_size=2)


def test_workspace_paths_ensure_dirs(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()

    assert paths.root.is_dir()
    assert paths.memory_dir.is_dir()
    assert paths.personas_dir.is_dir()
    assert paths.logs_dir.is_dir()
    assert paths.profile_path == paths.memory_dir / "profile.md"
    assert paths.default_persona_path == paths.personas_dir / "default.md"
    assert paths.mcp_config_path == paths.root / "mcp_servers.json"
