"""大模型工厂：统一适配 OpenAI、主流国内兼容提供商、自定义中转端点与本地 Ollama/vLLM。"""

from typing import Optional
from urllib.parse import urlsplit

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from lucid.config import AppSettings
from lucid.schemas import LLMProviderPresetDTO

# 常见 OpenAI 兼容提供商的默认 Base URL（用户未显式填写自定义端点时自动回退）
_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com",
    "aliyun": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "qwen": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "zhipu": "https://open.bigmodel.cn/api/paas/v4/",
    "glm": "https://open.bigmodel.cn/api/paas/v4/",
    "moonshot": "https://api.moonshot.cn/v1",
    "kimi": "https://api.moonshot.cn/v1",
    "siliconflow": "https://api.siliconflow.cn/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}

_LOCAL_KEYLESS_PROVIDERS = frozenset({"ollama", "vllm", "lmstudio"})

_OPENAI_COMPATIBLE_PROVIDERS = {
    "openai",
    "compatible",
    "custom",
    "other",
    "vllm",
    "lmstudio",
    *_PROVIDER_DEFAULT_BASE_URLS.keys(),
}

# 供前端「模型与端点」页签展示的内置快捷预设
LLM_PROVIDER_PRESETS: tuple[LLMProviderPresetDTO, ...] = (
    LLMProviderPresetDTO(
        provider="deepseek",
        label="DeepSeek",
        default_base_url="https://api.deepseek.com",
        default_model="deepseek-chat",
        suggested_models=["deepseek-chat", "deepseek-reasoner"],
        requires_api_key=True,
        description="性价比极高的国产推理与对话模型",
    ),
    LLMProviderPresetDTO(
        provider="openai",
        label="OpenAI",
        default_base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        suggested_models=["gpt-4o", "gpt-4o-mini", "gpt-4.1", "o3-mini"],
        requires_api_key=True,
        description="OpenAI 官方或兼容中转接口",
    ),
    LLMProviderPresetDTO(
        provider="aliyun",
        label="通义千问 (DashScope)",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-plus",
        suggested_models=["qwen-max", "qwen-plus", "qwen-turbo", "qwen2.5-coder-32b-instruct"],
        requires_api_key=True,
        description="阿里云百炼 OpenAI 兼容模式",
    ),
    LLMProviderPresetDTO(
        provider="zhipu",
        label="智谱 GLM",
        default_base_url="https://open.bigmodel.cn/api/paas/v4/",
        default_model="glm-4-plus",
        suggested_models=["glm-4-plus", "glm-4-air", "glm-4-flash"],
        requires_api_key=True,
        description="智谱开放平台 API",
    ),
    LLMProviderPresetDTO(
        provider="moonshot",
        label="Moonshot Kimi",
        default_base_url="https://api.moonshot.cn/v1",
        default_model="moonshot-v1-32k",
        suggested_models=["moonshot-v1-32k", "moonshot-v1-128k"],
        requires_api_key=True,
        description="长上下文对话模型",
    ),
    LLMProviderPresetDTO(
        provider="siliconflow",
        label="硅基流动 SiliconFlow",
        default_base_url="https://api.siliconflow.cn/v1",
        default_model="deepseek-ai/DeepSeek-V3",
        suggested_models=[
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
            "Qwen/Qwen2.5-72B-Instruct",
        ],
        requires_api_key=True,
        description="聚合多款开源大模型的高速推理平台",
    ),
    LLMProviderPresetDTO(
        provider="openrouter",
        label="OpenRouter",
        default_base_url="https://openrouter.ai/api/v1",
        default_model="anthropic/claude-sonnet-4",
        suggested_models=[
            "anthropic/claude-sonnet-4",
            "openai/gpt-4o",
            "google/gemini-2.5-pro",
        ],
        requires_api_key=True,
        description="单 Key 路由 Claude / GPT / Gemini 等主流模型",
    ),
    LLMProviderPresetDTO(
        provider="ollama",
        label="本地 Ollama",
        default_base_url="http://127.0.0.1:11434/v1",
        default_model="qwen2.5:14b",
        suggested_models=["qwen2.5:14b", "qwen2.5-coder:14b", "deepseek-r1:14b", "llama3.1:8b"],
        requires_api_key=False,
        description="本机离线运行，无需 API Key",
    ),
    LLMProviderPresetDTO(
        provider="compatible",
        label="自定义兼容端点",
        default_base_url="",
        default_model="",
        suggested_models=[],
        requires_api_key=True,
        description="任意 OpenAI 协议中转站、OneAPI、NewAPI 或自建 vLLM",
    ),
)


def mask_api_key(raw_key: str) -> str:
    """对 API Key 做安全脱敏展示，严禁完整明文回传前端。"""
    key = (raw_key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return f"{key[:2]}****"
    prefix = key[:4] if key.startswith("sk-") else key[:3]
    return f"{prefix}****{key[-4:]}"


def validate_base_url(base_url: str) -> str:
    """校验并清理自定义请求端点，仅允许 http/https 协议。"""
    cleaned = (base_url or "").strip()
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"请求端点 Base URL 必须以 http:// 或 https:// 开头并包含合法主机名：{cleaned}")
    return cleaned


def resolve_effective_base_url(provider: str, base_url: str = "") -> str:
    """解析实际生效的请求端点：优先使用显式填写的 base_url，否则回退提供商默认值。"""
    explicit = validate_base_url(base_url)
    if explicit:
        return explicit
    return _PROVIDER_DEFAULT_BASE_URLS.get(provider.strip().lower(), "")


def _is_loopback_base_url(base_url: str) -> bool:
    if not base_url:
        return False
    host = (urlsplit(base_url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def build_openai_compatible_chat_model(
    *,
    provider: str,
    model: str,
    api_key: str,
    base_url: str = "",
    streaming: bool = True,
    temperature: Optional[float] = None,
    timeout: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> BaseChatModel:
    """按参数创建 OpenAI 兼容 ChatModel（支持自定义端点与本地免密服务）。"""
    clean_provider = (provider or "compatible").strip().lower()
    if clean_provider not in _OPENAI_COMPATIBLE_PROVIDERS:
        raise ValueError(
            f"当前仅启用 OpenAI 兼容模型适配器，不支持的提供商: {provider!r}"
        )

    clean_model = (model or "").strip()
    if not clean_model:
        raise ValueError("模型名称不能为空，请先填写模型名（如 deepseek-chat / gpt-4o-mini）。")

    resolved_base_url = resolve_effective_base_url(clean_provider, base_url)
    clean_key = (api_key or "").strip()
    allow_keyless = clean_provider in _LOCAL_KEYLESS_PROVIDERS or _is_loopback_base_url(resolved_base_url)
    if not clean_key:
        if allow_keyless:
            clean_key = "ollama"
        else:
            raise ValueError(
                "尚未配置模型 API Key。请在「管家设置 → 模型与端点」中填写 API Key 或在 backend/.env 中配置 LUCID_LLM_API_KEY。"
            )

    kwargs: dict = {
        "model": clean_model,
        "api_key": clean_key,
        "streaming": streaming,
    }
    if streaming:
        kwargs["stream_usage"] = True
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url
    if temperature is not None:
        kwargs["temperature"] = temperature
    if timeout is not None:
        kwargs["timeout"] = timeout
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    return ChatOpenAI(**kwargs)


def create_chat_model(settings: AppSettings) -> BaseChatModel:
    """按全局配置创建支持流式输出的主 ChatModel。"""
    return build_openai_compatible_chat_model(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        streaming=True,
    )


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
    return build_openai_compatible_chat_model(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        streaming=False,
        temperature=0.1,
    )
