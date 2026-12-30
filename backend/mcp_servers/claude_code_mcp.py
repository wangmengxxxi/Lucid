"""Lucid 内置示例 MCP Server #5：受控本地 Claude Code CLI 只读审查与分析服务（基于官方 FastMCP）。

安全隔离设计：
1. 强制校验目标目录位于 CLAUDE_ALLOWED_ROOTS 白名单内，拒绝路径穿越；
2. 非交互执行（claude -p）并限制仅放行只读工具（Read / Grep / Glob / git 只读命令），绝不自动改写源码；
3. 支持通过可选环境变量 CLAUDE_BIN 指定非 PATH 目录下的可执行文件，跨机器零硬编码。
"""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("lucid-claude-code")

_READONLY_TOOLS = "Read,Grep,Glob,Bash(git status:*),Bash(git diff:*),Bash(git log:*)"
_CMD_META_RE = re.compile(r'[\r\n\x00&|<>^%!\"]')


def _allowed_roots() -> list[Path]:
    raw = os.getenv("CLAUDE_ALLOWED_ROOTS", "").strip()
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


def _find_claude_binary() -> str | None:
    custom = os.getenv("CLAUDE_BIN", "").strip()
    if custom and Path(custom).is_file():
        return custom
    # Windows 优先选择 .exe / .ps1，避免 .cmd 批处理触发 cmd.exe 元字符解析注入
    for name in ("claude.exe", "claude.ps1", "claude", "claude.cmd"):
        found = shutil.which(name)
        if found:
            if found.lower().endswith((".cmd", ".bat")):
                for ext in (".exe", ".ps1"):
                    sibling = Path(found).with_suffix(ext)
                    if sibling.is_file():
                        return str(sibling)
            return found
    return None


def _run_claude_cmd(prompt: str, cwd: Path, timeout_sec: int = 150) -> str:
    binary = _find_claude_binary()
    if not binary:
        return "执行失败：本机 PATH 中未找到 `claude` CLI，请先安装并登录 Claude Code CLI（或配置 CLAUDE_BIN）。"

    # 通过 stdin 传递 prompt（而非拼接在命令行参数里），彻底阻断 CLI 选项注入与 Windows .cmd 批处理注入
    cli_args = ["-p", "--allowedTools", _READONLY_TOOLS]
    low_bin = binary.lower()
    if low_bin.endswith(".ps1"):
        full_cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", binary, *cli_args]
    else:
        full_cmd = [binary, *cli_args]

    proc = subprocess.run(
        full_cmd,
        cwd=str(cwd),
        input=prompt,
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
        return f"Claude Code 执行返回非零状态（{proc.returncode}）：\n{detail[:4000]}"
    return output[:14000] if output else "(Claude Code 已完成分析，无额外输出)"


@mcp.tool()
def claude_status() -> str:
    """检查本机 Claude Code CLI 是否可用以及当前允许分析的白名单目录。"""
    return json.dumps(
        {
            "claude_installed": _find_claude_binary() is not None,
            "claude_path": _find_claude_binary() or "(未找到)",
            "allowed_roots": [str(r) for r in _allowed_roots()],
        },
        ensure_ascii=False,
    )


@mcp.tool()
def claude_review_repo(repo_path: str, focus: str = "") -> str:
    """调用本机 Claude Code CLI 对白名单仓库执行只读代码审查（检查未提交改动与潜在风险）。"""
    try:
        target = _validate_repo_path(repo_path)
    except Exception as exc:
        return str(exc)

    prompt = (
        "请对当前仓库执行只读代码审查（优先检查 git status 与 git diff 的改动），"
        "按【高危缺陷 / 改进建议 / 整体结论】三段式输出简明中文报告，不要修改任何文件。"
    )
    if focus.strip():
        prompt += f"\n重点关注：{focus.strip()}"
    return _run_claude_cmd(prompt, cwd=target, timeout_sec=150)


@mcp.tool()
def claude_analyze_repo(repo_path: str, instruction: str) -> str:
    """在只读模式下调用本机 Claude Code CLI 对白名单仓库执行指定代码问答或架构分析。"""
    if not instruction.strip():
        return "分析失败：instruction 不能为空。"
    try:
        target = _validate_repo_path(repo_path)
    except Exception as exc:
        return str(exc)

    return _run_claude_cmd(
        f"请仅以只读模式分析当前仓库（禁止修改文件），用中文清晰回答：\n{instruction.strip()}",
        cwd=target,
        timeout_sec=150,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
