"""Lucid 内置示例 MCP Server #3：受控本地 Codex CLI 代码审查服务（基于官方 FastMCP）。

安全隔离设计：
1. 强制校验目标仓库路径必须位于 CODEX_ALLOWED_ROOTS 白名单根目录内，拒绝路径穿越；
2. 仅调用只读审查（codex review / codex exec --sandbox read-only），绝不自动修改源码；
3. 子进程执行带严格超时与输出长度截断。
"""

import json
import os
from pathlib import Path
import shutil
import subprocess

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("lucid-codex-review")


def _allowed_roots() -> list[Path]:
    raw = os.getenv("CODEX_ALLOWED_ROOTS", "").strip()
    if not raw:
        return [Path.cwd().resolve()]
    sep = ";" if os.name == "nt" else ":"
    roots: list[Path] = []
    for part in raw.split(sep):
        cleaned = part.strip()
        if cleaned:
            roots.append(Path(cleaned).expanduser().resolve())
    return roots or [Path.cwd().resolve()]


def _validate_repo_path(repo_path: str) -> Path:
    target = Path(repo_path).expanduser().resolve()
    if not target.is_dir():
        raise ValueError(f"目标目录不存在: {repo_path}")
    roots = _allowed_roots()
    if not any(target.is_relative_to(root) for root in roots):
        allowed_str = ", ".join(str(r) for r in roots)
        raise PermissionError(f"越权拦截：路径 {target} 不在允许的代码根目录白名单（{allowed_str}）内。")
    return target


def _find_codex_binary() -> str | None:
    custom = os.getenv("CODEX_BIN", "").strip()
    if custom and Path(custom).is_file():
        return custom
    return shutil.which("codex") or shutil.which("codex.cmd") or shutil.which("codex.ps1")


def _run_codex_cmd(args: list[str], cwd: Path, timeout_sec: int = 150) -> str:
    binary = _find_codex_binary()
    if not binary:
        return "执行失败：本机 PATH 中未找到 `codex` CLI，请先安装并登录 OpenAI Codex CLI。"

    if binary.lower().endswith(".ps1"):
        full_cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", binary, *args]
    else:
        full_cmd = [binary, *args]

    proc = subprocess.run(
        full_cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    output = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode != 0:
        detail = err or output or f"exit code {proc.returncode}"
        return f"Codex 执行返回非零状态（{proc.returncode}）：\n{detail[:4000]}"
    return output[:14000] if output else "(Codex 已完成审查，无额外输出)"


@mcp.tool()
def codex_status() -> str:
    """检查本机 Codex CLI 是否可用以及当前允许审查的白名单代码目录。"""
    return json.dumps(
        {
            "codex_installed": _find_codex_binary() is not None,
            "codex_path": _find_codex_binary() or "(未找到)",
            "allowed_roots": [str(r) for r in _allowed_roots()],
        },
        ensure_ascii=False,
    )


@mcp.tool()
def codex_review_git_diff(repo_path: str, focus: str = "") -> str:
    """调用本机 `codex review` 对白名单 Git 仓库当前未提交改动执行只读代码审查。"""
    try:
        target = _validate_repo_path(repo_path)
    except Exception as exc:
        return str(exc)

    args = ["review", "--uncommitted"]
    if focus.strip():
        args.append(focus.strip())
    return _run_codex_cmd(args, cwd=target, timeout_sec=150)


@mcp.tool()
def codex_analyze_repo(repo_path: str, instruction: str) -> str:
    """在只读沙盒模式下调用本机 `codex exec` 对白名单仓库执行指定代码分析任务。"""
    if not instruction.strip():
        return "分析失败：instruction 不能为空。"
    try:
        target = _validate_repo_path(repo_path)
    except Exception as exc:
        return str(exc)

    args = ["exec", "--sandbox", "read-only", instruction.strip()]
    return _run_codex_cmd(args, cwd=target, timeout_sec=150)


if __name__ == "__main__":
    mcp.run(transport="stdio")
