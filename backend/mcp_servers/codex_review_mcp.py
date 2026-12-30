"""Lucid 内置示例 MCP Server #3：受控本地 Codex CLI 代码审查服务（基于官方 FastMCP）。

安全隔离设计：
1. 强制校验目标仓库路径必须位于 CODEX_ALLOWED_ROOTS 白名单根目录内，拒绝路径穿越；
2. 仅调用只读审查（codex review / codex exec --sandbox read-only），绝不自动修改源码；
3. 子进程执行带严格超时与输出长度截断。
"""

import json
import os
from pathlib import Path
import re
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


_CMD_META_RE = re.compile(r'[\r\n\x00&|<>^%!\"]')


def _find_codex_binary() -> str | None:
    custom = os.getenv("CODEX_BIN", "").strip()
    if custom and Path(custom).is_file():
        return custom
    # Windows 优先选择 .exe / .ps1，避免 .cmd 批处理触发 cmd.exe 元字符解析注入
    for name in ("codex.exe", "codex.ps1", "codex", "codex.cmd"):
        found = shutil.which(name)
        if found:
            if found.lower().endswith((".cmd", ".bat")):
                for ext in (".exe", ".ps1"):
                    sibling = Path(found).with_suffix(ext)
                    if sibling.is_file():
                        return str(sibling)
            return found
    return None


def _run_codex_cmd(
    args: list[str],
    cwd: Path,
    timeout_sec: int = 150,
    *,
    stdin_text: str | None = None,
) -> str:
    binary = _find_codex_binary()
    if not binary:
        return "执行失败：本机 PATH 中未找到 `codex` CLI，请先安装并登录 OpenAI Codex CLI。"

    low_bin = binary.lower()
    if low_bin.endswith((".cmd", ".bat")):
        for arg in args:
            if _CMD_META_RE.search(arg):
                return (
                    "安全拦截：当前仅解析到 Windows 批处理包装器（.cmd/.bat），"
                    "参数中包含批处理高危元字符，已拒绝执行。建议配置 CODEX_BIN 指向 .exe 或 .ps1。"
                )

    if low_bin.endswith(".ps1"):
        full_cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", binary, *args]
    else:
        full_cmd = [binary, *args]

    proc = subprocess.run(
        full_cmd,
        cwd=str(cwd),
        input=stdin_text,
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
    cleaned_focus = focus.strip()
    if cleaned_focus:
        if cleaned_focus.startswith("-"):
            return "安全拦截：focus 参数不能以 `-` 开头，防止 CLI 标志注入。"
        args.extend(["--", cleaned_focus])
    return _run_codex_cmd(args, cwd=target, timeout_sec=150)


@mcp.tool()
def codex_analyze_repo(repo_path: str, instruction: str) -> str:
    """在只读沙盒模式下调用本机 `codex exec` 对白名单仓库执行指定代码分析任务。"""
    cleaned_instr = instruction.strip()
    if not cleaned_instr:
        return "分析失败：instruction 不能为空。"
    try:
        target = _validate_repo_path(repo_path)
    except Exception as exc:
        return str(exc)

    # 通过 stdin (`-`) 传递自由提示词，彻底隔离 CLI 选项注入与 Windows .cmd 批处理参数解析风险
    args = ["exec", "--sandbox", "read-only", "-"]
    return _run_codex_cmd(args, cwd=target, timeout_sec=150, stdin_text=cleaned_instr)


if __name__ == "__main__":
    mcp.run(transport="stdio")
