"""FastAPI 健康检查与统一响应格式集成测试。"""

from fastapi.testclient import TestClient

from lucid import __version__
from lucid.config import AppSettings


def test_health_check_endpoint(client: TestClient, test_settings: AppSettings) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 0
    assert body["message"] == "ok"

    data = body["data"]
    assert data["status"] == "ok"
    assert data["app_name"] == "Lucid"
    assert data["version"] == __version__
    assert data["env"] == "test"
    assert data["database_target"] == test_settings.masked_database_url()
    assert data["database_target"].startswith("sqlite:///")
    assert data["database_connected"] is True
    assert data["workspace_dir"] == str(test_settings.workspace_dir)
    assert data["workspace_ready"] is True
    assert data["server_time"]
