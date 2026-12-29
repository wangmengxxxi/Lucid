"""Pytest 共享夹具：提供隔离的临时工作区与测试客户端。"""

from pathlib import Path
from typing import Iterator

from fastapi.testclient import TestClient
import pytest

from lucid.config import AppSettings
from lucid.main import create_app


@pytest.fixture()
def test_settings(tmp_path: Path) -> AppSettings:
    """每个测试使用独立临时 workspace，避免污染本地数据目录。"""
    return AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "workspace",
        log_level="WARNING",
    )


@pytest.fixture()
def client(test_settings: AppSettings) -> Iterator[TestClient]:
    """带完整 FastAPI lifespan 的测试客户端。"""
    app = create_app(settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client
