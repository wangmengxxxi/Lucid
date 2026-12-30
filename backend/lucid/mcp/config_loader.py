"""MCP 配置文件加载、原子写盘、占位符解析与严格环境变量清洗（安全隔离第 1 层）。"""

import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Mapping, Optional

from lucid.config import WorkspacePaths
from lucid.schemas import MCPServerConfig, MCPTransport, RiskLevel

logger = logging.getLogger("lucid.mcp.config")

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_ENV_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# 允许 MCP 配置显式引用的 LUCID_* 变量白名单（其余所有 LUCID_* 如 LLM/DB/API Token 严禁插值外泄）
_ALLOWED_LUCID_INTERPOLATION_KEYS = frozenset(
    {
        "LUCID_ALLOWED_CODE_ROOTS",
        "LUCID_SMTP_HOST",
        "LUCID_SMTP_PORT",
        "LUCID_SMTP_USER",
        "LUCID_SMTP_PASSWORD",
        "LUCID_SMTP_FROM",
    }
)
_BLOCKED_INTERPOLATION_EXACT = frozenset(
    {
        "DATABASE_URL",
        "PGPASSWORD",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "ANTHROPIC_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    }
)
_BLOCKED_INTERPOLATION_SUBSTRINGS = (
    "DATABASE_URL",
    "PRIVATE_KEY",
    "SESSION_SECRET",
    "JWT_SECRET",
    "AWS_SECRET",
)
_DISALLOWED_SHELL_COMMANDS = frozenset(
    {
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "wscript",
        "wscript.exe",
        "cscript",
        "cscript.exe",
        "mshta",
        "mshta.exe",
        "rundll32",
        "rundll32.exe",
    }
)


def is_forbidden_interpolation_key(key: str) -> bool:
    """判断某个宿主环境变量名是否属于禁止暴露给 MCP 的核心机密。"""
    upper = key.strip().upper()
    if upper in ("PYTHON", "BACKEND_DIR", "WORKSPACE_DIR"):
        return False
    if upper.startswith("LUCID_") and upper not in _ALLOWED_LUCID_INTERPOLATION_KEYS:
        return True
    if upper in _BLOCKED_INTERPOLATION_EXACT:
        return True
    return any(sub in upper for sub in _BLOCKED_INTERPOLATION_SUBSTRINGS)


def validate_mcp_server_security(
    cfg: MCPServerConfig,
    *,
    allow_shell_commands: bool = False,
) -> None:
    """校验 MCP 服务配置安全性：阻断宿主核心凭据占位符外泄与高危 Shell 解释器直启。"""
    # 1. 检查所有字符串字段中是否存在被禁止的 ${VAR} 占位符
    fields_to_check: list[str] = []
    if cfg.command:
        fields_to_check.append(cfg.command)
    fields_to_check.extend(cfg.args)
    if cfg.cwd:
        fields_to_check.append(cfg.cwd)
    if cfg.url:
        fields_to_check.append(cfg.url)
    fields_to_check.extend(cfg.headers.values())
    fields_to_check.extend(cfg.env.values())

    for raw in fields_to_check:
        for key in _ENV_PLACEHOLDER.findall(raw):
            if is_forbidden_interpolation_key(key):
                raise ValueError(
                    f"安全拦截：MCP 配置禁止引用宿主核心机密环境变量 `${{{key}}}`。"
                )

    # 2. stdio 命令安全校验
    if cfg.transport == MCPTransport.STDIO:
        cmd_raw = (cfg.command or "").strip()
        if any(ch in cmd_raw for ch in ("\r", "\n", "\x00")):
            raise ValueError("安全拦截：MCP command 包含非法控制字符。")
        cmd_basename = Path(cmd_raw).name.lower()
        if not allow_shell_commands and cmd_basename in _DISALLOWED_SHELL_COMMANDS:
            raise ValueError(
                f"安全拦截：默认禁止直接将系统 Shell 解释器 `{cmd_basename}` 配置为 MCP 启动命令。"
            )
    elif cfg.transport == MCPTransport.STREAMABLE_HTTP:
        url_raw = (cfg.url or "").strip().lower()
        if not (url_raw.startswith("http://") or url_raw.startswith("https://")):
            raise ValueError("安全拦截：streamable_http 的 url 必须以 http:// 或 https:// 开头。")

# stdio 子进程必需的最小系统级环境变量（严禁把宿主完整 os.environ 透传给 MCP！）
_MINIMAL_OS_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "PATHEXT",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "LANG",
    "LC_ALL",
)


def _load_dotenv_map() -> dict[str, str]:
    """轻量解析 backend/.env 作为占位符回退源（不修改全局 os.environ，且严格只按 cfg.env 白名单按需注入）。"""
    env_file = _BACKEND_DIR / ".env"
    if not env_file.is_file():
        return {}
    result: dict[str, str] = {}
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if key:
                result[key] = val
    except OSError:
        return {}
    return result


def _effective_host_env(host_env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    if host_env is not None:
        return host_env
    merged = _load_dotenv_map()
    merged.update(os.environ)
    return merged


def default_mcp_configs(paths: WorkspacePaths) -> list[MCPServerConfig]:
    """首次启动时写入 workspace/mcp_servers.json 的开箱即用本地 MCP 配置清单。"""
    return [
        MCPServerConfig(
            name="web_search",
            enabled=True,
            description="联网搜索与网页正文提取（支持 Tavily / 博查 Bocha / Brave Search API 或免密钥回退）",
            transport=MCPTransport.STDIO,
            command="${PYTHON}",
            args=["${BACKEND_DIR}/mcp_servers/web_search_mcp.py"],
            env={
                "TAVILY_API_KEY": "${TAVILY_API_KEY}",
                "BOCHA_API_KEY": "${BOCHA_API_KEY}",
                "BRAVE_API_KEY": "${BRAVE_API_KEY}",
            },
            timeout_sec=30,
            max_result_chars=12000,
            risk_default=RiskLevel.READ_ONLY,
        ),
        MCPServerConfig(
            name="email",
            enabled=True,
            description="个人邮件起草、草稿管理与 SMTP 发送（发送动作标记为外部副作用）",
            transport=MCPTransport.STDIO,
            command="${PYTHON}",
            args=["${BACKEND_DIR}/mcp_servers/email_mcp.py"],
            env={
                "EMAIL_DRAFTS_DIR": "${WORKSPACE_DIR}/drafts",
                "SMTP_HOST": "${LUCID_SMTP_HOST}",
                "SMTP_PORT": "${LUCID_SMTP_PORT}",
                "SMTP_USER": "${LUCID_SMTP_USER}",
                "SMTP_PASSWORD": "${LUCID_SMTP_PASSWORD}",
                "SMTP_FROM": "${LUCID_SMTP_FROM}",
            },
            timeout_sec=30,
            max_result_chars=8000,
            risk_default=RiskLevel.READ_ONLY,
            tool_risks={
                "create_email_draft": RiskLevel.WRITE,
                "send_email": RiskLevel.EXTERNAL_SIDE_EFFECT,
            },
        ),
        MCPServerConfig(
            name="codex",
            enabled=True,
            description="调用本地 Codex CLI 对白名单目录执行只读代码审查与仓库分析",
            transport=MCPTransport.STDIO,
            command="${PYTHON}",
            args=["${BACKEND_DIR}/mcp_servers/codex_review_mcp.py"],
            env={
                "CODEX_ALLOWED_ROOTS": "${LUCID_ALLOWED_CODE_ROOTS}",
                "CODEX_BIN": "${CODEX_BIN}",
            },
            timeout_sec=180,
            max_result_chars=16000,
            risk_default=RiskLevel.READ_ONLY,
        ),
        MCPServerConfig(
            name="claude_code",
            enabled=True,
            description="调用本地 Claude Code CLI 对白名单目录执行只读代码审查与架构分析",
            transport=MCPTransport.STDIO,
            command="${PYTHON}",
            args=["${BACKEND_DIR}/mcp_servers/claude_code_mcp.py"],
            env={
                "CLAUDE_ALLOWED_ROOTS": "${LUCID_ALLOWED_CODE_ROOTS}",
                "CLAUDE_BIN": "${CLAUDE_BIN}",
            },
            timeout_sec=180,
            max_result_chars=16000,
            risk_default=RiskLevel.READ_ONLY,
        ),
        MCPServerConfig(
            name="antigravity",
            enabled=True,
            description="联动本地 Antigravity IDE（定位文件/行号、打开 Diff）及官方 Antigravity SDK 只读代理",
            transport=MCPTransport.STDIO,
            command="${PYTHON}",
            args=["${BACKEND_DIR}/mcp_servers/antigravity_mcp.py"],
            env={
                "ATG_ALLOWED_ROOTS": "${LUCID_ALLOWED_CODE_ROOTS}",
                "ATG_BIN": "${ATG_BIN}",
                "GEMINI_API_KEY": "${GEMINI_API_KEY}",
            },
            timeout_sec=120,
            max_result_chars=12000,
            risk_default=RiskLevel.READ_ONLY,
            tool_risks={
                "atg_open_in_ide": RiskLevel.WRITE,
                "atg_open_diff": RiskLevel.WRITE,
            },
        ),
        MCPServerConfig(
            name="playwright_browser",
            enabled=False,
            description="可选真浏览器自动化 MCP（Chromium / Chrome / Edge），需动态页面交互或真实浏览器搜索时启用",
            transport=MCPTransport.STDIO,
            command="npx",
            args=["-y", "@playwright/mcp@latest"],
            env={},
            timeout_sec=60,
            max_result_chars=12000,
            risk_default=RiskLevel.WRITE,
        ),
    ]


def _interpolate(raw: str, *, paths: WorkspacePaths, host_env: Mapping[str, str]) -> str:
    """解析 ${PYTHON} / ${BACKEND_DIR} / ${WORKSPACE_DIR} 与宿主 ${ENV_VAR} 占位符。"""
    builtins = {
        "PYTHON": sys.executable,
        "BACKEND_DIR": str(_BACKEND_DIR),
        "WORKSPACE_DIR": str(paths.root),
        "LUCID_ALLOWED_CODE_ROOTS": host_env.get("LUCID_ALLOWED_CODE_ROOTS", str(_BACKEND_DIR.parents[1])),
    }

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in builtins:
            return builtins[key]
        if is_forbidden_interpolation_key(key):
            logger.warning("Blocked forbidden host env interpolation in MCP config: ${%s}", key)
            return ""
        return host_env.get(key, "")

    return _ENV_PLACEHOLDER.sub(_replace, raw)


def resolve_command_and_args(
    cfg: MCPServerConfig,
    *,
    paths: WorkspacePaths,
    host_env: Optional[Mapping[str, str]] = None,
) -> tuple[str, list[str], Optional[str]]:
    """解析 stdio 命令、参数与工作目录占位符。"""
    env_src = _effective_host_env(host_env)
    cmd = _interpolate(cfg.command or "", paths=paths, host_env=env_src)
    args = [_interpolate(a, paths=paths, host_env=env_src) for a in cfg.args]
    cwd = _interpolate(cfg.cwd, paths=paths, host_env=env_src) if cfg.cwd else None
    return cmd, args, cwd


def resolve_http_endpoint(
    cfg: MCPServerConfig,
    *,
    paths: WorkspacePaths,
    host_env: Optional[Mapping[str, str]] = None,
) -> tuple[str, dict[str, str]]:
    """解析 streamable_http 的 URL 与请求头占位符。"""
    env_src = _effective_host_env(host_env)
    url = _interpolate(cfg.url or "", paths=paths, host_env=env_src)
    headers = {
        k: _interpolate(v, paths=paths, host_env=env_src)
        for k, v in cfg.headers.items()
    }
    return url, headers


def build_scrubbed_env(
    cfg: MCPServerConfig,
    *,
    paths: WorkspacePaths,
    host_env: Optional[Mapping[str, str]] = None,
) -> tuple[dict[str, str], list[str]]:
    """构建严格白名单清洗后的子进程环境变量。

    绝不透传宿主机的 LUCID_LLM_API_KEY、LUCID_DATABASE_URL 等无关密钥，
    仅保留运行必需的最小 OS 变量与 cfg.env 中显式声明的键。
    """
    env_src = _effective_host_env(host_env)
    scrubbed: dict[str, str] = {}
    for key in _MINIMAL_OS_ENV_KEYS:
        val = env_src.get(key)
        if val is not None:
            scrubbed[key] = val

    # 强制子进程使用 UTF-8 避免 Windows GBK 乱码
    scrubbed["PYTHONUTF8"] = "1"
    scrubbed["PYTHONIOENCODING"] = "utf-8"

    declared_keys: list[str] = []
    for key, raw_val in cfg.env.items():
        resolved = _interpolate(raw_val, paths=paths, host_env=env_src)
        scrubbed[key] = resolved
        declared_keys.append(key)

    return scrubbed, sorted(declared_keys)


class MCPConfigLoader:
    """负责 workspace/mcp_servers.json 的读取、初始化种子写入与原子保存。"""

    def __init__(self, paths: WorkspacePaths) -> None:
        self._paths = paths

    def ensure_default_config(self) -> Path:
        """若 mcp_servers.json 不存在，写入默认四组本地 MCP 配置。"""
        self._paths.ensure_dirs()
        target = self._paths.mcp_config_path
        if not target.exists():
            self.save_configs(default_mcp_configs(self._paths))
        return target

    def load_configs(self) -> list[MCPServerConfig]:
        target = self._paths.mcp_config_path
        if not target.exists():
            return []
        raw_text = target.read_text(encoding="utf-8").strip()
        if not raw_text:
            return []
        data = json.loads(raw_text)
        servers_obj = data.get("servers", data) if isinstance(data, dict) else {}

        configs: list[MCPServerConfig] = []
        if isinstance(servers_obj, dict):
            for name, body in servers_obj.items():
                if not isinstance(body, dict):
                    continue
                merged = {"name": name, **body}
                configs.append(MCPServerConfig.model_validate(merged))
        elif isinstance(servers_obj, list):
            for item in servers_obj:
                configs.append(MCPServerConfig.model_validate(item))
        return configs

    def save_configs(self, configs: list[MCPServerConfig]) -> None:
        """原子写盘，避免写入中断导致配置文件损坏。"""
        self._paths.ensure_dirs()
        target = self._paths.mcp_config_path
        payload = {
            "servers": {
                cfg.name: cfg.model_dump(mode="json", exclude={"name"})
                for cfg in configs
            }
        }
        tmp_name: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=target.name + ".",
                suffix=".tmp",
                delete=False,
            ) as stream:
                tmp_name = stream.name
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_name, target)
        finally:
            if tmp_name and os.path.exists(tmp_name):
                os.unlink(tmp_name)
