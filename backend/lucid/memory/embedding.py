"""可选 Embedding 客户端（支持 OpenAI 兼容 / Ollama，未配置或网络异常时自动优雅降级）。"""

import logging
from typing import Optional, Protocol

import httpx

from lucid.config import AppSettings

logger = logging.getLogger("lucid.memory.embedding")

_EMBEDDING_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "siliconflow": "https://api.siliconflow.cn/v1",
    "aliyun": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4",
    "glm": "https://open.bigmodel.cn/api/paas/v4",
    "ollama": "http://127.0.0.1:11434/v1",
}


class EmbeddingClient(Protocol):
    """向量生成接口协议。"""

    @property
    def enabled(self) -> bool: ...

    @property
    def model_name(self) -> str: ...

    async def embed_text(self, text: str) -> Optional[list[float]]: ...


class NullEmbeddingClient:
    """未配置 Embedding 时的空实现（自动触发纯词法 + pg_trgm 降级模式）。"""

    @property
    def enabled(self) -> bool:
        return False

    @property
    def model_name(self) -> str:
        return ""

    async def embed_text(self, text: str) -> Optional[list[float]]:
        return None


class OpenAICompatibleEmbeddingClient:
    """基于 OpenAI /embeddings 协议的轻量异步向量客户端（兼容硅基流动 / 阿里云 / Ollama）。"""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str = "",
        dimensions: Optional[int] = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self._model = model.strip()
        self._base_url = base_url.strip().rstrip("/")
        self._api_key = api_key.strip()
        self._dimensions = dimensions
        self._timeout = timeout_sec

    @property
    def enabled(self) -> bool:
        return bool(self._model and self._base_url)

    @property
    def model_name(self) -> str:
        return self._model

    async def embed_text(self, text: str) -> Optional[list[float]]:
        cleaned = text.strip()
        if not cleaned or not self.enabled:
            return None

        url = f"{self._base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict = {"model": self._model, "input": cleaned[:6000]}
        if self._dimensions and "ollama" not in self._base_url.lower():
            payload["dimensions"] = self._dimensions

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()
            data = body.get("data") or []
            if data and isinstance(data[0], dict) and isinstance(data[0].get("embedding"), list):
                return [float(v) for v in data[0]["embedding"]]
        except Exception as exc:
            logger.warning("Embedding 请求失败，本轮自动降级为词法检索: %s", exc)
        return None


def create_embedding_client(settings: AppSettings) -> EmbeddingClient:
    """根据全局配置创建 Embedding 客户端；未配置 embedding_model 时返回 NullEmbeddingClient。"""
    model = settings.embedding_model.strip()
    if not model:
        return NullEmbeddingClient()

    provider = (settings.embedding_provider or settings.llm_provider or "openai").strip().lower()
    base_url = settings.embedding_base_url.strip() or _EMBEDDING_DEFAULT_BASE_URLS.get(provider, "")
    if not base_url:
        base_url = settings.llm_base_url.strip()

    api_key = settings.embedding_api_key.strip() or (
        "" if provider == "ollama" else settings.llm_api_key.strip()
    )
    if not base_url or (provider != "ollama" and not api_key):
        logger.info("Embedding 缺少 base_url 或 API Key，自动降级为无向量词法检索模式。")
        return NullEmbeddingClient()

    return OpenAICompatibleEmbeddingClient(
        model=model,
        base_url=base_url,
        api_key=api_key,
        dimensions=settings.embedding_dimensions,
    )
