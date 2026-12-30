"""Phase 6D 多方案大模型配置（自定义 API Key / 请求端点 Base URL / 模型热切换与连通性探测）单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver

from lucid.config import AppSettings
from lucid.main import RuntimeDependencies, create_app
from lucid.observability import InMemoryAuditStore
from lucid.service import InMemorySessionStore


class _FakeProbeModel(BaseChatModel):
    reply_text: str = "OK"
    fail_error: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        return "fake-probe-llm"

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.fail_error:
            raise RuntimeError(self.fail_error)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply_text))])


def test_llm_multi_profile_crud_masking_hot_switch_and_probe(tmp_path: Path) -> None:
    observed_probes: list[dict[str, Any]] = []

    def _fake_probe_factory(**kwargs: Any) -> BaseChatModel:
        observed_probes.append(dict(kwargs))
        if kwargs.get("api_key") == "sk-bad-key":
            return _FakeProbeModel(fail_error="Error code: 401 - invalid_api_key")
        return _FakeProbeModel(reply_text=f"OK from {kwargs.get('model')}")

    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws",
        llm_provider="deepseek",
        llm_model="deepseek-chat",
        llm_api_key="sk-env-secret-9999",
        llm_base_url="https://api.deepseek.com",
    )
    app = create_app(
        settings=settings,
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            probe_model_factory=_fake_probe_factory,
            enable_mcp=False,
            enable_skills=False,
            enable_dag=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        # 1. 初始读取 .env 回退方案，绝不泄露明文 API Key
        cfg = client.get("/api/settings/llm").json()["data"]
        assert cfg["active_model"] == "deepseek-chat"
        assert cfg["active_has_api_key"] is True
        assert len(cfg["profiles"]) == 1
        assert cfg["profiles"][0]["api_key_masked"] == "sk-e****9999"
        assert "sk-env-secret-9999" not in json.dumps(cfg)

        # 2. 非法 URL 协议应被拦截返回 400
        bad_url = client.post(
            "/api/settings/llm/profiles",
            json={
                "name": "非法端点",
                "provider": "compatible",
                "model": "gpt-4o",
                "base_url": "ftp://example.com/v1",
                "api_key": "sk-test-1234",
            },
        )
        assert bad_url.status_code == 400

        # 3. 新增自定义中转端点方案并立即启用（热切换 settings）
        added = client.post(
            "/api/settings/llm/profiles",
            json={
                "name": "自定义中转 GPT-4o",
                "provider": "compatible",
                "model": "gpt-4o",
                "base_url": "https://relay.example.com/v1",
                "api_key": "sk-relay-abcdef1234",
                "note": "公司中转",
                "activate": True,
            },
        )
        assert added.status_code == 200
        data = added.json()["data"]
        assert data["active_model"] == "gpt-4o"
        assert data["active_base_url"] == "https://relay.example.com/v1"
        assert settings.llm_model == "gpt-4o"
        assert settings.llm_base_url == "https://relay.example.com/v1"
        assert settings.llm_api_key == "sk-relay-abcdef1234"
        relay_id = data["active_profile_id"]
        assert "sk-relay-abcdef1234" not in json.dumps(data)

        # 4. 新增本地免密 Ollama 方案（无需 API Key）并设为记忆提炼专用模型
        ollama_resp = client.post(
            "/api/settings/llm/profiles",
            json={
                "name": "本机 Ollama",
                "provider": "ollama",
                "model": "qwen2.5:14b",
                "base_url": "http://127.0.0.1:11434/v1",
                "activate": False,
            },
        )
        assert ollama_resp.status_code == 200
        ollama_id = [
            p["profile_id"]
            for p in ollama_resp.json()["data"]["profiles"]
            if p["provider"] == "ollama"
        ][0]

        mem_resp = client.post("/api/settings/llm/memory-active", json={"profile_id": ollama_id})
        assert mem_resp.status_code == 200
        assert settings.memory_llm_provider == "ollama"
        assert settings.memory_llm_model == "qwen2.5:14b"

        # 5. 编辑中转方案但不填 api_key：应自动保留原密钥
        edited = client.put(
            f"/api/settings/llm/profiles/{relay_id}",
            json={
                "name": "自定义中转 GPT-4.1",
                "provider": "compatible",
                "model": "gpt-4.1",
                "base_url": "https://relay.example.com/v1",
                "api_key": "",
                "activate": True,
            },
        )
        assert edited.status_code == 200
        assert settings.llm_model == "gpt-4.1"
        assert settings.llm_api_key == "sk-relay-abcdef1234"

        # 6. 连通性探测：成功与鉴权失败均返回清晰结果
        ok_probe = client.post("/api/settings/llm/test", json={"profile_id": relay_id}).json()["data"]
        assert ok_probe["ok"] is True
        assert "OK from gpt-4.1" in ok_probe["reply_preview"]
        assert observed_probes[-1]["api_key"] == "sk-relay-abcdef1234"

        bad_probe = client.post(
            "/api/settings/llm/test",
            json={
                "provider": "openai",
                "model": "gpt-4o-mini",
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-bad-key",
            },
        ).json()["data"]
        assert bad_probe["ok"] is False
        assert "鉴权失败" in (bad_probe["error"] or "")

        # 7. 持久化验证：重启新实例从 workspace/llm_config.json 自动恢复多方案与选中状态
        assert (tmp_path / "ws" / "llm_config.json").is_file()
        settings_reloaded = AppSettings(_env_file=None, env="test", workspace_dir=tmp_path / "ws")
        app2 = create_app(
            settings=settings_reloaded,
            deps=RuntimeDependencies(
                checkpointer=MemorySaver(),
                session_store=InMemorySessionStore(),
                audit_store=InMemoryAuditStore(),
                enable_mcp=False,
                enable_skills=False,
                enable_dag=False,
                enable_scheduler_loop=False,
            ),
        )
        with TestClient(app2) as client2:
            reloaded = client2.get("/api/settings/llm").json()["data"]
            assert reloaded["active_model"] == "gpt-4.1"
            assert reloaded["memory_profile_id"] == ollama_id
            assert len(reloaded["profiles"]) == 3

            # 8. 切换回 Ollama 后删除旧中转方案，状态保持一致
            sw = client2.post("/api/settings/llm/active", json={"profile_id": ollama_id})
            assert sw.status_code == 200
            assert settings_reloaded.llm_model == "qwen2.5:14b"
            deleted = client2.delete(f"/api/settings/llm/profiles/{relay_id}")
            assert deleted.status_code == 200
            assert len(deleted.json()["data"]["profiles"]) == 2
