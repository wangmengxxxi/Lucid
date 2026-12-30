"""强类型应用配置（类比 Spring Boot 的 @ConfigurationProperties）。"""

from functools import lru_cache
import json
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, field_validator, model_validator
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

    # PostgreSQL 持久化配置
    database_url: str = Field(
        default="postgresql://postgres:postgres@127.0.0.1:5432/lucid",
        description="PostgreSQL 连接字符串（如 postgresql://user:pass@host:5432/lucid）",
    )
    db_pool_min_size: int = Field(default=1, ge=1, le=50, description="连接池最小连接数")
    db_pool_max_size: int = Field(default=10, ge=1, le=100, description="连接池最大连接数")

    # 本地工作区目录（存放本地可读 Markdown 人设/核心画像、MCP 配置与可选日志）
    workspace_dir: Path = Field(
        default=_PROJECT_ROOT / "workspace",
        description="本地配置文件与可读记忆目录",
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

    @field_validator("database_url", mode="after")
    @classmethod
    def _validate_database_url(cls, value: str) -> str:
        raw = value.strip()
        if not (raw.startswith("postgresql://") or raw.startswith("postgres://")):
            raise ValueError("database_url 必须以 postgresql:// 或 postgres:// 开头")
        return raw

    @field_validator("workspace_dir", mode="after")
    @classmethod
    def _resolve_workspace_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @model_validator(mode="after")
    def _validate_pool_bounds(self) -> "AppSettings":
        if self.db_pool_min_size > self.db_pool_max_size:
            raise ValueError("db_pool_min_size 不能大于 db_pool_max_size")
        return self

    def masked_database_url(self) -> str:
        """返回隐藏密码后的数据库连接串，安全用于启动日志与健康检查。"""
        parts = urlsplit(self.database_url)
        if not parts.password:
            return self.database_url
        host_port = parts.hostname or ""
        if parts.port:
            host_port = f"{host_port}:{parts.port}"
        user_part = f"{parts.username}:***@" if parts.username else "***@"
        return urlunsplit((parts.scheme, f"{user_part}{host_port}", parts.path, parts.query, parts.fragment))


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """获取进程级缓存配置单例（测试时可调用 get_settings.cache_clear() 重置）。"""
    return AppSettings()
