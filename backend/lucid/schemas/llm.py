"""大模型多方案配置（API Key / 请求端点 Base URL / 模型名）与连通性测试 DTO 模型。"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class LLMProviderPresetDTO(BaseModel):
    """内置模型提供商快捷预设模板。"""

    provider: str = Field(..., description="提供商标识，如 deepseek / openai / ollama / compatible")
    label: str = Field(..., description="界面展示名称")
    default_base_url: str = Field(default="", description="默认请求端点 Base URL")
    default_model: str = Field(default="", description="推荐默认模型名")
    suggested_models: list[str] = Field(default_factory=list, description="常见推荐模型列表")
    requires_api_key: bool = Field(default=True, description="是否需要 API Key（本地 Ollama 为 False）")
    description: str = Field(default="", description="简短说明")


class LLMProfileDTO(BaseModel):
    """脱敏后的模型方案视图（严禁向前端暴露明文 API Key）。"""

    profile_id: str = Field(..., description="方案唯一标识")
    name: str = Field(..., description="用户自定义方案名称")
    provider: str = Field(..., description="提供商标识")
    model: str = Field(..., description="模型名称")
    base_url: str = Field(default="", description="请求端点 Base URL")
    api_key_masked: str = Field(default="", description="脱敏后的 API Key（如 sk-****1234）")
    has_api_key: bool = Field(default=False, description="是否已配置 API Key")
    is_active: bool = Field(default=False, description="是否为当前生效主对话模型")
    is_memory_active: bool = Field(default=False, description="是否为当前生效记忆提炼专用模型")
    is_env_fallback: bool = Field(default=False, description="是否源自 .env 初始默认配置")
    note: str = Field(default="", description="备注说明")
    updated_at: Optional[datetime] = Field(default=None, description="最近更新时间")


class LLMConfigResponse(BaseModel):
    """多方案模型配置总览响应。"""

    active_profile_id: Optional[str] = Field(default=None, description="当前主模型方案 ID")
    memory_profile_id: Optional[str] = Field(
        default=None, description="后台记忆提炼专用方案 ID（None 表示跟随主模型）"
    )
    active_profile_name: str = Field(default="", description="当前生效方案名称")
    active_provider: str = Field(default="openai", description="当前生效提供商")
    active_model: str = Field(default="", description="当前生效模型名")
    active_base_url: str = Field(default="", description="当前生效请求端点")
    active_has_api_key: bool = Field(default=False, description="当前生效方案是否已配置密钥")
    profiles: list[LLMProfileDTO] = Field(default_factory=list, description="全部已保存方案列表")
    presets: list[LLMProviderPresetDTO] = Field(default_factory=list, description="内置提供商预设列表")
    config_path: str = Field(default="", description="本地持久化配置文件路径")


class LLMProfileUpsertRequest(BaseModel):
    """新增或编辑模型方案请求体。"""

    name: str = Field(..., min_length=1, max_length=80, description="方案名称")
    provider: str = Field(default="compatible", min_length=1, max_length=40, description="提供商标识")
    model: str = Field(..., min_length=1, max_length=160, description="模型名称")
    base_url: str = Field(default="", max_length=500, description="自定义请求端点 Base URL")
    api_key: Optional[str] = Field(
        default=None,
        max_length=500,
        description="API Key（编辑已有方案时传 null 或留空表示保留原 Key）",
    )
    clear_api_key: bool = Field(default=False, description="是否显式清空已保存的 API Key")
    note: str = Field(default="", max_length=240, description="备注说明")
    activate: bool = Field(default=False, description="保存后是否立即设为当前主模型")


class LLMActivateRequest(BaseModel):
    """切换当前生效主模型或记忆模型方案请求体。"""

    profile_id: Optional[str] = Field(
        default=None,
        max_length=80,
        description="目标方案 ID（切换记忆模型时传 null 表示恢复跟随主模型）",
    )


class LLMTestRequest(BaseModel):
    """模型端点连通性测试请求体（支持测试已有方案或未保存草稿）。"""

    profile_id: Optional[str] = Field(
        default=None,
        max_length=80,
        description="可选：引用已保存方案（若同时传草稿字段且未填新 Key，会自动沿用该方案已保存的 Key）",
    )
    provider: Optional[str] = Field(default=None, max_length=40)
    model: Optional[str] = Field(default=None, max_length=160)
    base_url: Optional[str] = Field(default=None, max_length=500)
    api_key: Optional[str] = Field(default=None, max_length=500)


class LLMTestResponse(BaseModel):
    """模型端点连通性测试结果。"""

    ok: bool = Field(..., description="是否连通成功")
    latency_ms: int = Field(default=0, description="探测响应耗时（毫秒）")
    provider: str = Field(default="", description="实际测试的提供商")
    model: str = Field(default="", description="实际测试的模型名")
    base_url: str = Field(default="", description="实际测试的请求端点")
    reply_preview: str = Field(default="", description="模型简短回复内容")
    error: Optional[str] = Field(default=None, description="失败时的清晰中文错误提示")
