"""大模型工厂：统一适配 OpenAI 及国内 OpenAI 兼容模型（DeepSeek / Qwen / GLM / Kimi 等）。"""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from lucid.config import AppSettings

# 常见 OpenAI 兼容提供商的默认 Base URL（用户未显式填写 LUCID_LLM_BASE_URL 时自动回退）
_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "deepseek": "https://api.deepseek.com",
    "aliyun": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4/",
    "glm": "https://open.bigmodel.cn/api/paas/v4/",
    "moonshot": "https://api.moonshot.cn/v1",
    "kimi": "https://api.moonshot.cn/v1",
    "siliconflow": "https://api.siliconflow.cn/v1",
}

_OPENAI_COMPATIBLE_PROVIDERS = {
    "openai",
    "compatible",
    "other",
    *_PROVIDER_DEFAULT_BASE_URLS.keys(),
}


def create_chat_model(settings: AppSettings) -> BaseChatModel:
    """按配置创建支持流式输出的 ChatModel。

    当尚未配置 API Key 时抛出清晰中文提示，而不是在启动阶段直接阻断服务启动。
    """
    provider = settings.llm_provider.strip().lower()
    if provider not in _OPENAI_COMPATIBLE_PROVIDERS:
        raise ValueError(
            f"当前仅启用 OpenAI 兼容模型适配器，不支持的提供商: {settings.llm_provider!r}"
        )
    if not settings.llm_api_key.strip():
        raise ValueError(
            "尚未配置 LUCID_LLM_API_KEY。请在 backend/.env 中填入你的模型 API Key 后再发起对话。"
        )

    base_url = settings.llm_base_url.strip() or _PROVIDER_DEFAULT_BASE_URLS.get(provider, "")
    kwargs: dict = {
        "model": settings.llm_model,
        "api_key": settings.llm_api_key,
        "streaming": True,
    }
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


def create_memory_chat_model(settings: AppSettings) -> BaseChatModel:
    """按配置创建用于滚动摘要与后台记忆提炼的轻量非流式模型（未单独配置时复用主模型）。"""
    provider = (settings.memory_llm_provider or settings.llm_provider).strip().lower()
    model = (settings.memory_llm_model or settings.llm_model).strip()
    api_key = (settings.memory_llm_api_key or settings.llm_api_key).strip()
    base_url = (
        settings.memory_llm_base_url.strip()
        or _PROVIDER_DEFAULT_BASE_URLS.get(provider, "")
        or settings.llm_base_url.strip()
    )

    if provider not in _OPENAI_COMPATIBLE_PROVIDERS:
        raise ValueError(f"记忆模型暂不支持的提供商: {provider!r}")
    if not api_key:
        raise ValueError("尚未配置记忆模型或主模型的 API Key。")

    kwargs: dict = {
        "model": model,
        "api_key": api_key,
        "streaming": False,
        "temperature": 0.1,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)
