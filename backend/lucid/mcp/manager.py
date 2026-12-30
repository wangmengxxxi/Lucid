"""原生 MCP 客户端管理器：多 Server 聚合、故障隔离、超时截断、熔断与热重载。"""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any, Literal, Optional

from langchain_core.tools import BaseTool, StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from pydantic import BaseModel, Field, create_model

from lucid.config import WorkspacePaths
from lucid.schemas import MCPServerConfig, MCPServerStatus, MCPToolSummary, MCPTransport, RiskLevel

from .config_loader import (
    MCPConfigLoader,
    build_scrubbed_env,
    resolve_command_and_args,
    resolve_http_endpoint,
    validate_mcp_server_security,
)
from .loop_thread import DedicatedProactorBridge

logger = logging.getLogger("lucid.mcp")

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]")
_CIRCUIT_BREAKER_THRESHOLD = 3


@dataclass
class ToolDescriptor:
    """统一工具描述体（内置工具、Skill 元工具与 MCP 工具均通过该结构进入 ToolRouter）。"""

    tool: BaseTool
    source: Literal["builtin", "mcp", "skill"] = "builtin"
    server_name: Optional[str] = None
    raw_name: str = ""
    risk_level: RiskLevel = RiskLevel.READ_ONLY
    timeout_sec: int = 30
    max_result_chars: int = 12000
    tags: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.tool.name

    @property
    def description(self) -> str:
        return self.tool.description or ""


def _sanitize_identifier(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", raw).strip("_")
    return cleaned or "tool"


def _json_schema_to_pydantic(model_name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """将 MCP 工具的 JSON Schema 动态转为强类型 Pydantic 模型，保证 DeepSeek/OpenAI 函数调用精准。"""
    properties = schema.get("properties") if isinstance(schema, dict) else {}
    required_set = set(schema.get("required") or []) if isinstance(schema, dict) else set()
    if not isinstance(properties, dict) or not properties:
        return create_model(model_name)

    type_map: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list[Any],
        "object": dict[str, Any],
    }

    fields: dict[str, Any] = {}
    for prop_name, prop_def in properties.items():
        if not isinstance(prop_def, dict):
            prop_def = {}
        raw_type = prop_def.get("type", "string")
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            py_type = type_map.get(non_null[0] if non_null else "string", Any)
        else:
            py_type = type_map.get(raw_type, Any)

        desc = str(prop_def.get("description", ""))
        if prop_name in required_set:
            fields[prop_name] = (py_type, Field(..., description=desc))
        else:
            default_val = prop_def.get("default", None)
            fields[prop_name] = (Optional[py_type], Field(default=default_val, description=desc))

    return create_model(model_name, **fields)


def _format_mcp_content(call_result: Any, max_chars: int) -> str:
    """将 MCP CallToolResult 规整为清晰文本并按上限安全截断。"""
    blocks = getattr(call_result, "content", None) or []
    parts: list[str] = []
    for block in blocks:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(str(text))
        elif hasattr(block, "model_dump"):
            parts.append(json.dumps(block.model_dump(), ensure_ascii=False))
        else:
            parts.append(str(block))

    output = "\n".join(parts).strip()
    if not output:
        output = "(工具执行成功，未返回文本内容)"
    if getattr(call_result, "isError", False):
        output = f"[MCP Tool Error] {output}"
    if len(output) > max_chars:
        output = output[:max_chars] + f"\n... [输出已截断，超出 {max_chars} 字符上限]"
    return output


@dataclass
class _ServerRuntime:
    """单个 MCP Server 的运行时隔离槽位。"""

    config: MCPServerConfig
    status: Literal["connected", "disabled", "failed", "degraded"] = "disabled"
    session: Optional[ClientSession] = None
    exit_stack: Optional[AsyncExitStack] = None
    descriptors: list[ToolDescriptor] = field(default_factory=list)
    tool_summaries: list[MCPToolSummary] = field(default_factory=list)
    consecutive_failures: int = 0
    last_error: Optional[str] = None
    env_keys_passed: list[str] = field(default_factory=list)


class MCPManager:
    """多 MCP Server 统一客户端管理器（支持故障隔离、熔断器、超时与热重载）。"""

    def __init__(
        self,
        paths: WorkspacePaths,
        *,
        seed_defaults: bool = True,
        circuit_breaker_threshold: int = _CIRCUIT_BREAKER_THRESHOLD,
        allow_shell_commands: bool = False,
    ) -> None:
        self._paths = paths
        self._loader = MCPConfigLoader(paths)
        self._seed_defaults = seed_defaults
        self._cb_threshold = circuit_breaker_threshold
        self._allow_shell_commands = allow_shell_commands
        self._bridge = DedicatedProactorBridge()
        self._runtimes: dict[str, _ServerRuntime] = {}
        self._lock = asyncio.Lock()

    async def startup(self) -> None:
        """启动管理器：初始化默认配置并连接所有启用的 MCP Server。"""
        self._bridge.start()
        if self._seed_defaults:
            self._loader.ensure_default_config()
        await self.reload()

    async def shutdown(self) -> None:
        """优雅断开所有 MCP 子进程与 HTTP 会话。"""
        async with self._lock:
            await self._close_all_locked()
        self._bridge.stop()

    async def reload(self) -> list[MCPServerStatus]:
        """热重载 workspace/mcp_servers.json，单 Server 失败隔离不影响其余服务。"""
        async with self._lock:
            await self._close_all_locked()
            configs = self._loader.load_configs()
            for cfg in configs:
                rt = await self._connect_one(cfg)
                self._runtimes[cfg.name] = rt
            return self.list_statuses()

    async def upsert_server(self, cfg: MCPServerConfig) -> MCPServerStatus:
        """新增或更新单个 MCP Server 配置并立即生效（热加载，含安全白名单校验）。"""
        validate_mcp_server_security(cfg, allow_shell_commands=self._allow_shell_commands)
        async with self._lock:
            configs = self._loader.load_configs()
            updated = [c for c in configs if c.name != cfg.name]
            updated.append(cfg)
            self._loader.save_configs(updated)

            old = self._runtimes.pop(cfg.name, None)
            if old is not None:
                await self._close_runtime(old)

            rt = await self._connect_one(cfg)
            self._runtimes[cfg.name] = rt
            return self._to_status(rt)

    async def toggle_server(self, name: str, enabled: bool) -> Optional[MCPServerStatus]:
        """热启停单个 MCP Server。"""
        async with self._lock:
            configs = self._loader.load_configs()
            target_cfg: Optional[MCPServerConfig] = None
            new_configs: list[MCPServerConfig] = []
            for cfg in configs:
                if cfg.name == name:
                    target_cfg = cfg.model_copy(update={"enabled": enabled})
                    new_configs.append(target_cfg)
                else:
                    new_configs.append(cfg)
            if target_cfg is None:
                return None

            self._loader.save_configs(new_configs)
            old = self._runtimes.pop(name, None)
            if old is not None:
                await self._close_runtime(old)

            rt = await self._connect_one(target_cfg)
            self._runtimes[name] = rt
            return self._to_status(rt)

    async def delete_server(self, name: str) -> bool:
        """移除单个 MCP Server 配置并关闭对应连接。"""
        async with self._lock:
            configs = self._loader.load_configs()
            remaining = [c for c in configs if c.name != name]
            if len(remaining) == len(configs):
                return False
            self._loader.save_configs(remaining)
            old = self._runtimes.pop(name, None)
            if old is not None:
                await self._close_runtime(old)
            return True

    def list_statuses(self) -> list[MCPServerStatus]:
        return [self._to_status(rt) for rt in self._runtimes.values()]

    def get_tool_descriptors(self) -> list[ToolDescriptor]:
        """聚合所有健康（connected）MCP Server 暴露的标准工具。"""
        descriptors: list[ToolDescriptor] = []
        for rt in self._runtimes.values():
            if rt.status == "connected":
                descriptors.extend(rt.descriptors)
        return descriptors

    async def _close_all_locked(self) -> None:
        for rt in list(self._runtimes.values()):
            await self._close_runtime(rt)
        self._runtimes.clear()

    async def _close_runtime(self, rt: _ServerRuntime) -> None:
        if rt.exit_stack is None:
            return
        stack = rt.exit_stack
        rt.exit_stack = None
        rt.session = None
        try:
            await self._bridge.run(stack.aclose())
        except Exception:
            logger.debug("Ignoring cleanup error for MCP server '%s'", rt.config.name, exc_info=True)

    async def _connect_one(self, cfg: MCPServerConfig) -> _ServerRuntime:
        rt = _ServerRuntime(config=cfg)
        if not cfg.enabled:
            rt.status = "disabled"
            return rt

        env_keys: list[str] = []
        if cfg.transport == MCPTransport.STDIO:
            scrubbed_env, env_keys = build_scrubbed_env(cfg, paths=self._paths)
            cmd, args, cwd = resolve_command_and_args(cfg, paths=self._paths)
        else:
            scrubbed_env = {}
            cmd, args, cwd = "", [], None

        rt.env_keys_passed = env_keys

        async def _open_session_in_bridge() -> tuple[AsyncExitStack, ClientSession, list[Any]]:
            stack = AsyncExitStack()
            try:
                if cfg.transport == MCPTransport.STDIO:
                    params = StdioServerParameters(
                        command=cmd,
                        args=args,
                        env=scrubbed_env,
                        cwd=cwd,
                    )
                    read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
                else:
                    url, headers = resolve_http_endpoint(cfg, paths=self._paths)
                    read_stream, write_stream, _ = await stack.enter_async_context(
                        streamablehttp_client(url, headers=headers or None)
                    )
                session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                await session.initialize()
                tools_resp = await session.list_tools()
                return stack, session, list(tools_resp.tools)
            except Exception:
                await stack.aclose()
                raise

        try:
            stack, session, raw_tools = await asyncio.wait_for(
                self._bridge.run(_open_session_in_bridge()),
                timeout=min(cfg.timeout_sec, 30),
            )
        except Exception as exc:
            rt.status = "failed"
            rt.last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("MCP server '%s' failed to connect: %s", cfg.name, rt.last_error)
            return rt

        rt.exit_stack = stack
        rt.session = session
        rt.status = "connected"
        rt.last_error = None
        rt.consecutive_failures = 0

        for mcp_tool in raw_tools:
            raw_name = mcp_tool.name
            namespaced = f"mcp__{_sanitize_identifier(cfg.name)}__{_sanitize_identifier(raw_name)}"
            risk = cfg.tool_risks.get(raw_name, cfg.risk_default)
            input_schema = getattr(mcp_tool, "inputSchema", None) or {}
            description = (mcp_tool.description or f"MCP 工具 {cfg.name}/{raw_name}").strip()

            lc_tool = self._build_langchain_tool(
                rt=rt,
                namespaced_name=namespaced,
                raw_name=raw_name,
                description=f"[{cfg.name}] {description}",
                input_schema=input_schema,
            )
            rt.descriptors.append(
                ToolDescriptor(
                    tool=lc_tool,
                    source="mcp",
                    server_name=cfg.name,
                    raw_name=raw_name,
                    risk_level=risk,
                    timeout_sec=cfg.timeout_sec,
                    max_result_chars=cfg.max_result_chars,
                    tags=[cfg.name, raw_name, cfg.description],
                )
            )
            rt.tool_summaries.append(
                MCPToolSummary(
                    namespaced_name=namespaced,
                    raw_name=raw_name,
                    server_name=cfg.name,
                    description=description,
                    risk_level=risk,
                    input_schema=input_schema if isinstance(input_schema, dict) else {},
                )
            )

        logger.info(
            "MCP server '%s' connected | tools=%d | env_keys=%s",
            cfg.name,
            len(rt.descriptors),
            rt.env_keys_passed,
        )
        return rt

    def _build_langchain_tool(
        self,
        *,
        rt: _ServerRuntime,
        namespaced_name: str,
        raw_name: str,
        description: str,
        input_schema: dict[str, Any],
    ) -> StructuredTool:
        args_model = _json_schema_to_pydantic(f"Args_{_sanitize_identifier(namespaced_name)}", input_schema)

        async def _call_remote(**kwargs: Any) -> str:
            if rt.status == "degraded":
                raise RuntimeError(
                    f"MCP 服务 '{rt.config.name}' 已触发连续失败熔断（连续失败 {rt.consecutive_failures} 次），"
                    "请检查服务或通过 /api/mcp/reload 恢复。"
                )
            if rt.session is None:
                raise RuntimeError(f"MCP 服务 '{rt.config.name}' 当前未连接。")

            cleaned_args = {k: v for k, v in kwargs.items() if v is not None}

            async def _invoke_in_bridge() -> Any:
                assert rt.session is not None
                return await rt.session.call_tool(raw_name, arguments=cleaned_args)

            try:
                result = await asyncio.wait_for(
                    self._bridge.run(_invoke_in_bridge()),
                    timeout=rt.config.timeout_sec,
                )
            except Exception as exc:
                rt.consecutive_failures += 1
                rt.last_error = f"{type(exc).__name__}: {exc}"
                if rt.consecutive_failures >= self._cb_threshold:
                    rt.status = "degraded"
                    logger.warning(
                        "MCP server '%s' circuit breaker tripped after %d failures",
                        rt.config.name,
                        rt.consecutive_failures,
                    )
                raise

            rt.consecutive_failures = 0
            rt.last_error = None
            return _format_mcp_content(result, max_chars=rt.config.max_result_chars)

        return StructuredTool.from_function(
            coroutine=_call_remote,
            name=namespaced_name,
            description=description,
            args_schema=args_model,
        )

    @staticmethod
    def _to_status(rt: _ServerRuntime) -> MCPServerStatus:
        return MCPServerStatus(
            name=rt.config.name,
            enabled=rt.config.enabled,
            description=rt.config.description,
            transport=rt.config.transport,
            status=rt.status,
            tool_count=len(rt.tool_summaries),
            tools=list(rt.tool_summaries),
            consecutive_failures=rt.consecutive_failures,
            last_error=rt.last_error,
            env_keys_passed=list(rt.env_keys_passed),
        )
