"""强类型应用配置（类比 Spring Boot 的 @ConfigurationProperties）。"""

from functools import lru_cache
import json
from pathlib import Path
import re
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
    api_token: str = Field(
        default="",
        description="可选本地 API 访问令牌（配置后所有 REST 与 WebSocket 接口均强制校验 Bearer Token）",
    )
    mcp_allow_shell_commands: bool = Field(
        default=False,
        description="是否允许通过 MCP 配置直接拉起系统 Shell 解释器（默认关闭防命令注入）",
    )

    # 持久化配置（默认嵌入式 SQLite，亦支持切换为 PostgreSQL 服务端模式）
    database_url: str = Field(
        default="sqlite://",
        description="数据库连接串：默认 sqlite:// 自动落在 <workspace_dir>/lucid.db，亦支持 sqlite:///path/to/lucid.db 或 postgresql://user:pass@host:5432/lucid",
    )
    db_pool_min_size: int = Field(default=1, ge=1, le=50, description="PostgreSQL 连接池最小连接数")
    db_pool_max_size: int = Field(default=10, ge=1, le=100, description="PostgreSQL 连接池最大连接数")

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

    # DeepSeek 原生 Tool APIs（/v1/tools/search、/v1/tools/fetch、/v1/tools/ocr）
    deepseek_tools_enabled: bool = Field(
        default=True,
        description="是否启用 DeepSeek 原生内置工具（网页搜索 / 网页抓取 / 文档图片 OCR）",
    )
    deepseek_tools_api_key: str = Field(
        default="",
        description="可选专用 DeepSeek Tool API Key（留空自动复用当前激活或已保存的 DeepSeek API Key）",
    )
    deepseek_tools_base_url: str = Field(
        default="",
        description="可选 DeepSeek Tool API 基础地址（留空自动复用 DeepSeek Base URL 或默认 https://api.deepseek.com）",
    )
    deepseek_tools_timeout_sec: int = Field(
        default=60,
        ge=10,
        le=300,
        description="DeepSeek 搜索与抓取超时时间（秒）；OCR 自动按至少 120 秒上限处理",
    )

    # Phase 3：上下文预算、四级压缩与 Artifact 引用配置
    context_budget_tokens: int = Field(
        default=16000, ge=1024, le=200000, description="单轮工作记忆估算 Token 总预算"
    )
    context_soft_trigger_turns: int = Field(
        default=12, ge=2, le=200, description="L2 软阈值异步摘要触发回合数"
    )
    context_hard_trigger_turns: int = Field(
        default=20, ge=2, le=300, description="L3 硬阈值同步裁剪触发回合数"
    )
    context_keep_turns: int = Field(
        default=8, ge=1, le=100, description="滑动窗口保留的最近完整回合数"
    )
    context_soft_token_ratio: float = Field(
        default=0.70, gt=0.2, lt=0.95, description="L2 异步摘要触发的预算水位比例"
    )
    context_hard_token_ratio: float = Field(
        default=0.90, gt=0.3, le=1.0, description="L3 硬阈值同步兜底的预算水位比例"
    )
    artifact_offload_chars: int = Field(
        default=3000, ge=200, le=100000, description="L0 工具输出自动落盘为 Artifact 引用的字符阈值"
    )
    tool_fold_after_turns: int = Field(
        default=2, ge=1, le=50, description="L1 窗口内超过多少轮的旧 ToolMessage 自动视图折叠"
    )
    tool_fold_min_chars: int = Field(
        default=500, ge=100, le=20000, description="L1 视图折叠触发的最小字符数"
    )

    # Phase 3：可选轻量记忆小模型与 Embedding 配置（留空自动降级，零配置开箱即用）
    memory_llm_provider: str = Field(default="", description="摘要与提炼专用模型提供商（空则复用主模型）")
    memory_llm_model: str = Field(default="", description="摘要与提炼专用模型名称（空则复用主模型）")
    memory_llm_api_key: str = Field(default="", description="摘要与提炼专用模型 API Key（空则复用主模型）")
    memory_llm_base_url: str = Field(default="", description="摘要与提炼专用模型 Base URL（空则复用主模型）")

    embedding_provider: str = Field(
        default="", description="Embedding 提供商（如 openai / siliconflow / aliyun / ollama，空则降级为词法检索）"
    )
    embedding_model: str = Field(default="", description="Embedding 模型名称（空则自动降级为无向量模式）")
    embedding_api_key: str = Field(default="", description="Embedding API Key（空则复用主模型 Key 或本地免密）")
    embedding_base_url: str = Field(default="", description="Embedding 自定义 Base URL")
    embedding_dimensions: int = Field(default=1024, ge=64, le=4096, description="期望向量维度（可选）")

    # Phase 3：记忆召回门控与后台整合配置
    memory_recall_top_k: int = Field(default=5, ge=1, le=20, description="每轮前置召回最多注入条数")
    memory_recall_min_score: float = Field(
        default=0.22, ge=0.0, le=1.0, description="前置召回相关性最低门控阈值"
    )
    memory_auto_consolidate: bool = Field(
        default=True, description="是否在回合结束后自动执行 L2 异步摘要与后台记忆提炼"
    )

    # Phase 4A + 5B：动态 DAG 与后台长任务弹性护栏配置
    agent_max_steps: int = Field(
        default=16, ge=2, le=50, description="主 Agent 单轮最大 ReAct 推理步数上限（超限自动优雅收敛）"
    )
    agent_max_repeat_tool_calls: int = Field(
        default=3, ge=2, le=10, description="同工具同入参重复调用触发死循环（Doom-Loop）熔断阈值"
    )
    agent_max_consecutive_tool_errors: int = Field(
        default=4, ge=2, le=12, description="连续工具报错触发自动熔断阈值"
    )
    agent_max_run_tokens: int = Field(
        default=120000, ge=0, le=2000000, description="单轮累计真实 Token 预算上限（0 表示不限，超限自动收敛）"
    )
    dag_max_nodes: int = Field(default=12, ge=1, le=30, description="单次 DAG 规划允许的最大节点数")
    dag_max_depth: int = Field(default=6, ge=1, le=10, description="单次 DAG 允许的最大拓扑深度")
    dag_max_concurrency: int = Field(default=3, ge=1, le=10, description="DAG 子 Agent 最大并行执行数")
    dag_max_replans: int = Field(default=3, ge=0, le=8, description="单次 DAG 最多允许的局部 Replan 次数")
    dag_node_max_steps: int = Field(default=12, ge=1, le=30, description="单个子 Agent 节点最大 ReAct 轮数")
    dag_node_timeout_sec: int = Field(default=180, ge=5, le=1800, description="单个子 Agent 节点超时时间（秒）")
    dag_max_skills_per_node: int = Field(default=2, ge=1, le=5, description="单个子 Agent 节点最多预装的 Skill 数量")
    long_run_timeout_sec: int = Field(
        default=1800, ge=30, le=7200, description="单个后台长任务总超时上限（秒，默认 30 分钟，最高 2 小时）"
    )
    long_run_heartbeat_sec: int = Field(
        default=5, ge=1, le=60, description="后台长任务心跳持久化间隔（秒）"
    )
    long_run_notify_threshold_sec: int = Field(
        default=25, ge=1, le=600, description="后台任务超过此秒数完成或失败时自动弹出桌面通知"
    )

    # Phase 4B：HITL 风险审批门控、主动心跳调度器与桌面通知配置
    approval_expire_hours: int = Field(
        default=24, ge=1, le=720, description="待审批动作默认过期小时数（防止过时误点）"
    )
    approval_confirm_local_write: bool = Field(
        default=True, description="是否对 local_write 风险工具同样触发人工审批确认"
    )
    scheduler_enabled: bool = Field(
        default=True, description="是否启动后台主动心跳定时调度协程"
    )
    scheduler_poll_interval_sec: int = Field(
        default=15, ge=1, le=3600, description="心跳调度器巡检间隔（秒）"
    )
    scheduler_default_misfire_grace_sec: int = Field(
        default=300, ge=10, le=86400, description="默认离线宽限时间（秒），超出后按 misfire_policy 处理"
    )
    desktop_notifications_enabled: bool = Field(
        default=True, description="是否启用 Windows 原生桌面通知（winotify）"
    )

    # 本地前端与桌面客户端 CORS 白名单（支持逗号分隔或 JSON 数组）
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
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
        allowed = ("sqlite://", "postgresql://", "postgres://")
        if not raw.startswith(allowed):
            raise ValueError("database_url 必须以 sqlite://、postgresql:// 或 postgres:// 开头")
        return raw

    @field_validator("workspace_dir", mode="after")
    @classmethod
    def _resolve_workspace_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @model_validator(mode="after")
    def _validate_pool_bounds(self) -> "AppSettings":
        if self.db_pool_min_size > self.db_pool_max_size:
            raise ValueError("db_pool_min_size 不能大于 db_pool_max_size")
        if self.context_keep_turns > self.context_soft_trigger_turns:
            raise ValueError("context_keep_turns 不能大于 context_soft_trigger_turns")
        if self.context_soft_trigger_turns > self.context_hard_trigger_turns:
            raise ValueError("context_soft_trigger_turns 不能大于 context_hard_trigger_turns")
        if self.context_soft_token_ratio >= self.context_hard_token_ratio:
            raise ValueError("context_soft_token_ratio 必须小于 context_hard_token_ratio")
        return self

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite://")

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql://", "postgres://"))

    def resolved_sqlite_path(self) -> str:
        """解析 SQLite 文件路径；sqlite:// 默认落在 <workspace_dir>/lucid.db。"""
        if not self.is_sqlite:
            raise ValueError("当前 database_url 不是 SQLite 连接串")
        raw = self.database_url.strip()
        if raw in ("sqlite://", "sqlite:///"):
            return str((self.workspace_dir / "lucid.db").resolve())
        if raw == "sqlite:///:memory:":
            return ":memory:"
        # 剥离 sqlite:///（保留绝对路径）或 sqlite:// 相对路径前缀
        if raw.startswith("sqlite:///"):
            path_part = raw[len("sqlite:///") :]
        else:
            path_part = raw[len("sqlite://") :]
        if path_part == ":memory:":
            return ":memory:"
        # 兼容 URL 风格 /C:/path/to/db 与 POSIX /abs/path/to/db
        if re.match(r"^/[A-Za-z]:[\\/]", path_part):
            path_part = path_part[1:]
        candidate = Path(path_part).expanduser()
        if not candidate.is_absolute():
            candidate = self.workspace_dir / candidate
        return str(candidate.resolve())

    def masked_database_url(self) -> str:
        """返回隐藏密码后的数据库连接串，安全用于启动日志与健康检查。"""
        if self.is_sqlite:
            resolved = self.resolved_sqlite_path()
            if resolved == ":memory:":
                return "sqlite:///:memory:"
            return f"sqlite:///{Path(resolved).as_posix()}"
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
