"""Lucid 内置示例 MCP Server #4：Antigravity（ATG）联动服务（基于官方 FastMCP）。

提供两类能力：
1. 本地 Antigravity IDE 联动（开箱即用，自动调用本机 antigravity.cmd）：
   - atg_open_in_ide: 在 Antigravity IDE 中打开白名单项目目录或精准定位到 file:line
   - atg_open_diff: 在 Antigravity IDE 中打开双文件 Diff 对比视图
2. 官方 Antigravity Python SDK 只读代理（可选，安装 google-antigravity 并配置 GEMINI_API_KEY 后可用）：
   - atg_run_agent: 通过 google.antigravity.Agent 以只读模式执行代码分析任务
"""

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("lucid-antigravity")
_CMD_META_RE = re.compile(r'[\r\n\x00&|<>^%!\"]')


def _allowed_roots() -> list[Path]:
    raw = os.getenv("ATG_ALLOWED_ROOTS", "").strip()
    if not raw:
        return [Path.cwd().resolve()]
    sep = ";" if os.name == "nt" else ":"
    roots: list[Path] = []
    for part in raw.split(sep):
        cleaned = part.strip()
        if cleaned:
            roots.append(Path(cleaned).expanduser().resolve())
    return roots or [Path.cwd().resolve()]


def _validate_path(raw_path: str, *, must_exist: bool = True) -> Path:
    target = Path(raw_path).expanduser().resolve()
    if must_exist and not target.exists():
        raise ValueError(f"目标路径不存在: {raw_path}")
    roots = _allowed_roots()
    if not any(target.is_relative_to(root) for root in roots):
        allowed_str = ", ".join(str(r) for r in roots)
        raise PermissionError(f"越权拦截：路径 {target} 不在 ATG 白名单目录（{allowed_str}）内。")
    return target


def _find_antigravity_cli() -> str | None:
    custom = os.getenv("ATG_BIN", "").strip()
    if custom and Path(custom).is_file():
        return custom
    return shutil.which("antigravity.exe") or shutil.which("antigravity") or shutil.which("antigravity.cmd")


def _check_safe_cmd_args(cli: str, args: list[str]) -> str | None:
    if cli.lower().endswith((".cmd", ".bat")):
        for arg in args:
            if _CMD_META_RE.search(arg):
                return "安全拦截：目标路径包含 Windows 批处理敏感元字符，已拒绝传给 .cmd 启动器。"
    return None


def _has_antigravity_sdk() -> bool:
    try:
        return importlib.util.find_spec("google.antigravity") is not None
    except ModuleNotFoundError:
        return False


@mcp.tool()
def atg_status() -> str:
    """检查本机 Antigravity（ATG）IDE CLI 与官方 Python SDK 的就绪状态及目录白名单。"""
    return json.dumps(
        {
            "ide_cli_installed": _find_antigravity_cli() is not None,
            "ide_cli_path": _find_antigravity_cli() or "(未找到)",
            "python_sdk_installed": _has_antigravity_sdk(),
            "gemini_api_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "allowed_roots": [str(r) for r in _allowed_roots()],
        },
        ensure_ascii=False,
    )


@mcp.tool()
def atg_open_in_ide(path: str, line: int | None = None) -> str:
    """在本地 Antigravity IDE 中打开白名单内的目录或文件，可选精确跳转到指定行号。"""
    cli = _find_antigravity_cli()
    if not cli:
        return "操作失败：未在系统 PATH 中找到 antigravity IDE 命令。"
    try:
        target = _validate_path(path, must_exist=True)
    except Exception as exc:
        return str(exc)

    if target.is_file() and line is not None and line > 0:
        cmd_args = ["--reuse-window", "--goto", f"{target}:{line}"]
    else:
        cmd_args = ["--reuse-window", str(target)]

    blocked = _check_safe_cmd_args(cli, cmd_args)
    if blocked:
        return blocked
    cmd = [cli, *cmd_args]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    if proc.returncode != 0:
        return f"打开 Antigravity IDE 失败：{proc.stderr.strip() or proc.stdout.strip()}"
    loc = f"{target}:{line}" if (target.is_file() and line) else str(target)
    return f"已在 Antigravity IDE 中打开：{loc}"


@mcp.tool()
def atg_open_diff(left_file: str, right_file: str) -> str:
    """在本地 Antigravity IDE 中并排对比两个白名单内的文件（--diff）。"""
    cli = _find_antigravity_cli()
    if not cli:
        return "操作失败：未在系统 PATH 中找到 antigravity IDE 命令。"
    try:
        left = _validate_path(left_file, must_exist=True)
        right = _validate_path(right_file, must_exist=True)
    except Exception as exc:
        return str(exc)

    if not left.is_file() or not right.is_file():
        return "Diff 失败：left_file 和 right_file 都必须是存在的文件。"

    diff_args = ["--reuse-window", "--diff", str(left), str(right)]
    blocked = _check_safe_cmd_args(cli, diff_args)
    if blocked:
        return blocked

    proc = subprocess.run(
        [cli, *diff_args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    if proc.returncode != 0:
        return f"打开 Diff 失败：{proc.stderr.strip() or proc.stdout.strip()}"
    return f"已在 Antigravity IDE 中打开文件对比：{left.name} <-> {right.name}"


@mcp.tool()
async def atg_run_agent(prompt: str, workspace_path: str = "") -> str:
    """调用官方 google-antigravity Python SDK 在只读模式下执行代码分析/问答任务。"""
    if not prompt.strip():
        return "执行失败：prompt 不能为空。"
    if not _has_antigravity_sdk():
        return (
            "未安装官方 Antigravity Python SDK（google-antigravity）。"
            "如需无头代理分析，请在虚拟环境中执行 `pip install google-antigravity` 并配置 GEMINI_API_KEY；"
            "目前可直接使用 atg_open_in_ide / atg_open_diff 联动本机 Antigravity IDE。"
        )
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return "执行失败：尚未在环境变量中配置 GEMINI_API_KEY。"

    validated_workspace: Path | None = None
    if workspace_path.strip():
        try:
            validated_workspace = _validate_path(workspace_path, must_exist=True)
        except Exception as exc:
            return str(exc)

    from google.antigravity import Agent, LocalAgentConfig  # type: ignore[import-not-found]

    sys_instr = "你是受 Lucid 调度的只读 Antigravity 助手，请精准回答或分析代码并输出清晰中文结论。"
    if validated_workspace is not None:
        sys_instr += f"\n当前授权分析工作区路径：{validated_workspace}"
    config = LocalAgentConfig(system_instructions=sys_instr)
    effective_prompt = (
        f"[工作区：{validated_workspace}]\n{prompt.strip()}"
        if validated_workspace is not None
        else prompt.strip()
    )
    chunks: list[str] = []
    async with Agent(config) as agent:
        response = await agent.chat(effective_prompt)
        async for token in response:
            chunks.append(str(token))
    await asyncio.sleep(0)
    return "".join(chunks).strip() or "(Antigravity Agent 已完成，无文本输出)"


if __name__ == "__main__":
    mcp.run(transport="stdio")
