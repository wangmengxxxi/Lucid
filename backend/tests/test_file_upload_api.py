"""Phase 5 文件上传与读取接口单元测试。"""

from pathlib import Path

from fastapi.testclient import TestClient

from lucid.config import AppSettings
from lucid.main import RuntimeDependencies, create_app
from lucid.observability import InMemoryAuditStore
from lucid.service import InMemorySessionStore


def _build_client(tmp_path: Path) -> TestClient:
    settings = AppSettings(workspace_dir=tmp_path)
    app = create_app(
        settings=settings,
        deps=RuntimeDependencies(
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            enable_mcp=False,
            enable_skills=False,
            enable_scheduler_loop=False,
        ),
    )
    return TestClient(app)


def test_upload_text_file_creates_artifact_and_downloads(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        content = "def hello(name: str) -> str:\n    return f'hi {name}'\n"
        resp = client.post(
            "/api/files/upload",
            data={"session_id": "sess_demo"},
            files={"file": ("demo.py", content.encode("utf-8"), "text/x-python")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 0
        data = body["data"]
        assert data["filename"] == "demo.py"
        assert data["is_text"] is True
        assert data["is_image"] is False
        assert data["artifact_id"] is not None
        assert data["line_count"] == 2
        assert data["relative_path"].startswith("uploads/sess_demo/")
        assert "def hello" in data["inline_excerpt"]

        # 下载回读一致
        dl = client.get(data["download_url"])
        assert dl.status_code == 200
        assert dl.content == content.encode("utf-8")


def test_upload_image_and_block_path_traversal(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        # 最小合法 PNG 头字节
        png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        resp = client.post(
            "/api/files/upload",
            data={"session_id": "sess_img"},
            files={"file": ("screen.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["is_image"] is True
        assert data["is_text"] is False
        assert data["artifact_id"] is None

        # 防路径穿越
        bad = client.get("/api/files/sess_img/..%5Csecret.txt")
        assert bad.status_code in (400, 404)
