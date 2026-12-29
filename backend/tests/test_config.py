"""配置层与工作区路径初始化单元测试。"""

from pathlib import Path

from lucid.config import AppSettings, WorkspacePaths


def test_settings_defaults_and_cors_parsing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LUCID_PORT", "9001")
    monkeypatch.setenv("LUCID_WORKSPACE_DIR", str(tmp_path / "custom_ws"))
    monkeypatch.setenv("LUCID_CORS_ORIGINS", "http://localhost:3000, tauri://localhost")

    settings = AppSettings(_env_file=None)

    assert settings.app_name == "Lucid"
    assert settings.port == 9001
    assert settings.workspace_dir == (tmp_path / "custom_ws").resolve()
    assert settings.cors_origins == ["http://localhost:3000", "tauri://localhost"]


def test_workspace_paths_ensure_dirs(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()

    assert paths.root.is_dir()
    assert paths.memory_dir.is_dir()
    assert paths.personas_dir.is_dir()
    assert paths.logs_dir.is_dir()
    assert paths.state_db_path == paths.root / "state.sqlite3"
    assert paths.memory_db_path == paths.memory_dir / "memory.sqlite3"
    assert paths.mcp_config_path == paths.root / "mcp_servers.json"
