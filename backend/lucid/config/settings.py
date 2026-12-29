"""强类型应用配置（类比 Spring Boot 的 @ConfigurationProperties）。"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# backend/lucid/config/settings.py -> 项目根目录 Lucid/
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class AppSettings(BaseSettings):
    """Lucid 全局配置对象，支持从 .env 与环境变量自动读取与校验。"""

    model_config = SettingsConfigDict(
        env_prefix="LUCID_",
        env_file=str(_DEFAULT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 服务基础配置
    app_name: str = Field(default="Lucid", description="应用名称")
    env: Literal["development", "test", "production"] = Field(
        default="development", description="运行环境"
    )
    host: str = Field(default="127.0.0.1", description="监听地址（默认仅本机回环）")
    port: int = Field(default=8765, ge=1, le=65535, description="监听端口")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO", description="日志级别"
    )

    # 本地数据目录
    workspace_dir: Path = Field(
        default=_PROJECT_ROOT / "workspace",
        description="本地运行时数据目录（记忆、状态库、日志、MCP 配置）",
    )

    # 默认大模型配置（Phase 1 启用）
    llm_provider: str = Field(default="openai", description="模型提供商标识")
    llm_model: str = Field(default="gpt-4o-mini", description="默认模型名称")
    llm_api_key: str = Field(default="", description="模型 API Key")
    llm_base_url: str = Field(default="", description="可选自定义 Base URL")

    # 本地前端与桌面客户端 CORS 白名单（支持逗号分隔或 JSON 数组）
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "tauri://localhost",
        ],
        description="允许访问本地后台的前端源列表",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            raw = value.strip()
            if raw.startswith("["):
                return json.loads(raw)
            return [item.strip() for item in raw.split(",") if item.strip()]
        return value

    @field_validator("workspace_dir", mode="after")
    @classmethod
    def _resolve_workspace_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """获取进程级缓存配置单例（测试时可调用 get_settings.cache_clear() 重置）。"""
    return AppSettings()
