"""会话级绑定本地工作区文件工具（沙盒限域读目录/读文件/全文检索 + HITL 确认写入）。"""

from __future__ import annotations

import asyncio
import fnmatch
import os
from pathlib import Path
from typing import Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from lucid.mcp import ToolDescriptor
from lucid.schemas import RiskLevel, WorkspaceEntryDTO, WorkspaceFilePreviewDTO, WorkspaceTreeResponse

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "target",
        "dist",
        "build",
        ".next",
        ".nuxt",
        ".idea",
        ".vscode",
    }
)

# 默认禁止 Agent 自动读取的敏感密钥文件名/后缀（.env.example 等模板不受限）
_SENSITIVE_EXACT_NAMES = frozenset(
    {
        ".env",
        ".env.local",
        ".env.production",
        ".env.development",
        ".env.staging",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "credentials.json",
    }
)
_SENSITIVE_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".jks", ".keystore"})
_MAX_READ_FILE_BYTES = 2 * 1024 * 1024  # 2 MB
_MAX_SEARCH_FILE_BYTES = 512 * 1024  # 512 KB


def normalize_workspace_dir(raw_path: Optional[str]) -> Optional[str]:
    """校验并规范化会话绑定的本地工作区根目录。"""
    if raw_path is None:
        return None
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    resolved = Path(cleaned).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise ValueError(f"本地工作区目录不存在或不是有效文件夹：{cleaned}")
    return str(resolved)


def _is_sensitive_file(path: Path) -> bool:
    name_low = path.name.lower()
    if name_low in _SENSITIVE_EXACT_NAMES:
        return True
    if path.suffix.lower() in _SENSITIVE_SUFFIXES:
        return True
    return False


def _resolve_in_workspace(workspace_root: str, relative_path: str, *, allow_root: bool = False) -> tuple[Path, Path]:
    root = Path(workspace_root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"已绑定的工作区目录不可访问：{workspace_root}")
    rel = (relative_path or "").strip()
    if not rel or rel in (".", "./", ".\\"):
        if allow_root:
            return root, root
        raise ValueError("必须提供相对于工作区根目录的文件路径")
    candidate = Path(rel)
    target = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not target.is_relative_to(root):
        raise PermissionError(f"越权拦截：路径 `{relative_path}` 超出当前会话绑定的工作区 `{root}`。")
    return root, target


def list_workspace_directory(
    workspace_root: str,
    *,
    subdir: str = "",
    max_entries: int = 200,
) -> WorkspaceTreeResponse:
    """列出指定工作区子目录的直接子项（目录在前、文件在后，供前端工作区文件树展示）。"""
    root, target_dir = _resolve_in_workspace(workspace_root, subdir, allow_root=True)
    if not target_dir.is_dir():
        raise ValueError(f"目标路径不是文件夹：{subdir or '.'}")

    raw_children = sorted(
        target_dir.iterdir(),
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    entries: list[WorkspaceEntryDTO] = []
    truncated = False
    cap = max(1, min(max_entries, 500))

    for child in raw_children:
        if child.is_dir() and child.name in _IGNORED_DIRS:
            continue
        try:
            resolved = child.resolve()
            if not resolved.is_relative_to(root):
                continue
            rel_posix = resolved.relative_to(root).as_posix()
            is_dir = resolved.is_dir()
            size = None if is_dir else resolved.stat().st_size
        except OSError:
            continue
        entries.append(
            WorkspaceEntryDTO(
                name=child.name,
                relative_path=rel_posix,
                is_dir=is_dir,
                size_bytes=size,
            )
        )
        if len(entries) >= cap:
            truncated = True
            break

    norm_sub = "" if target_dir == root else target_dir.relative_to(root).as_posix()
    return WorkspaceTreeResponse(
        workspace_path=str(root),
        subdir=norm_sub,
        entries=entries,
        truncated=truncated,
    )


def preview_workspace_file(
    workspace_root: str,
    relative_path: str,
    *,
    start_line: int = 1,
    end_line: int = 240,
    max_chars: int = 16000,
) -> WorkspaceFilePreviewDTO:
    """按行号安全读取工作区内文本文件（拦截路径穿越、二进制文件与敏感密钥文件）。"""
    root, target = _resolve_in_workspace(workspace_root, relative_path, allow_root=False)
    if not target.is_file():
        raise FileNotFoundError(f"未在工作区找到文件：{relative_path}")
    if _is_sensitive_file(target):
        raise PermissionError(
            f"安全拦截：为防止凭据泄露，默认禁止直接读取敏感文件 `{target.name}`（可阅读 `.env.example` 等模板文件）。"
        )
    size = target.stat().st_size
    if size > _MAX_READ_FILE_BYTES:
        raise ValueError(f"文件体积过大（{size // 1024} KB，超过 2MB 文本读取上限），请先缩小范围或通过工具处理。")

    raw = target.read_bytes()
    if b"\x00" in raw[:4096]:
        raise ValueError(f"文件 `{target.name}` 属于二进制文件，无法按纯文本预览。")

    text: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    lines = text.splitlines()
    total = len(lines)
    safe_start = max(1, min(start_line, max(1, total)))
    safe_end = max(safe_start, min(end_line, max(1, total)))
    selected = lines[safe_start - 1 : safe_end]
    numbered = [f"{safe_start + idx:>5} | {line}" for idx, line in enumerate(selected)]
    joined = "\n".join(numbered)
    truncated = safe_end < total
    if len(joined) > max_chars:
        joined = joined[:max_chars] + f"\n... [结果已按 {max_chars} 字符上限截断，请缩小行号范围]"
        truncated = True

    return WorkspaceFilePreviewDTO(
        workspace_path=str(root),
        relative_path=target.relative_to(root).as_posix(),
        start_line=safe_start,
        end_line=safe_end,
        total_lines=total,
        content=joined,
        truncated=truncated,
    )


def _walk_workspace_tree(workspace_root: str, subdir: str, max_depth: int, max_entries: int) -> str:
    root, base = _resolve_in_workspace(workspace_root, subdir, allow_root=True)
    if not base.is_dir():
        return f"目录不存在：{subdir}"

    lines = [f"工作区根目录：{root}"]
    if base != root:
        lines.append(f"当前子目录：{base.relative_to(root).as_posix()}")

    count = 0
    truncated = False
    base_parts = len(base.parts)

    for dirpath, dirnames, filenames in os.walk(base):
        cur = Path(dirpath)
        depth = len(cur.parts) - base_parts
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        if depth >= max_depth:
            dirnames[:] = []

        if cur != base:
            rel_dir = cur.relative_to(root).as_posix()
            lines.append(f"{'  ' * depth}[DIR]  {rel_dir}/")
            count += 1
            if count >= max_entries:
                truncated = True
                break

        for fname in sorted(filenames):
            fpath = cur / fname
            rel_file = fpath.relative_to(root).as_posix()
            lines.append(f"{'  ' * (depth + 1)}[FILE] {rel_file}")
            count += 1
            if count >= max_entries:
                truncated = True
                break
        if truncated:
            break

    if truncated:
        lines.append(f"... [已达最大展示条数 {max_entries}，可指定 subdir 缩小范围]")
    return "\n".join(lines)


def _search_in_workspace(
    workspace_root: str,
    query: str,
    subdir: str,
    file_glob: str,
    case_sensitive: bool,
    max_hits: int,
) -> str:
    root, base = _resolve_in_workspace(workspace_root, subdir, allow_root=True)
    if not base.is_dir():
        return f"目录不存在：{subdir}"
    needle = query if case_sensitive else query.lower()
    hits: list[str] = []
    scanned_files = 0
    cap = max(1, min(max_hits, 60))

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if file_glob and not fnmatch.fnmatch(fname, file_glob):
                continue
            fpath = cur / fname
            if _is_sensitive_file(fpath):
                continue
            try:
                resolved = fpath.resolve()
                if not resolved.is_relative_to(root) or not resolved.is_file():
                    continue
                if resolved.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                    continue
                raw = resolved.read_bytes()
                if b"\x00" in raw[:2048]:
                    continue
                text = raw.decode("utf-8", errors="ignore")
            except OSError:
                continue

            scanned_files += 1
            rel_path = resolved.relative_to(root).as_posix()
            for lineno, line in enumerate(text.splitlines(), 1):
                hay = line if case_sensitive else line.lower()
                if needle in hay:
                    hits.append(f"{rel_path}:{lineno}: {line.strip()[:220]}")
                    if len(hits) >= cap:
                        break
            if len(hits) >= cap or scanned_files >= 600:
                break
        if len(hits) >= cap or scanned_files >= 600:
            break

    if not hits:
        return f"在工作区（已扫描 {scanned_files} 个文本文件）中未检索到 `{query}`。"
    header = f"在工作区 `{root}` 共命中 {len(hits)} 处 `{query}`（扫描 {scanned_files} 个文件）："
    return "\n".join([header, *hits])


def _write_file_in_workspace(workspace_root: str, relative_path: str, content: str) -> str:
    root, target = _resolve_in_workspace(workspace_root, relative_path, allow_root=False)
    if _is_sensitive_file(target):
        raise PermissionError(f"安全拦截：禁止通过 Agent 直接覆写敏感密钥文件 `{target.name}`。")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    rel = target.relative_to(root).as_posix()
    lines = content.count("\n") + (1 if content else 0)
    return f"已写入工作区文件 `{rel}`（{len(content)} 字符 / {lines} 行）。"


class _ListWorkspaceArgs(BaseModel):
    subdir: str = Field(default="", description="相对工作区根目录的子目录路径，留空表示根目录")
    max_depth: int = Field(default=3, ge=1, le=6, description="最大递归目录深度")
    max_entries: int = Field(default=120, ge=10, le=300, description="最多返回条目数")


class _ReadWorkspaceFileArgs(BaseModel):
    path: str = Field(..., min_length=1, description="要读取的文件相对路径（例如 'src/App.tsx' 或 'README.md'）")
    start_line: int = Field(default=1, ge=1, description="起始行号（从 1 开始）")
    end_line: int = Field(default=200, ge=1, description="结束行号（建议单次不超过 250 行）")


class _SearchWorkspaceArgs(BaseModel):
    query: str = Field(..., min_length=1, description="要检索的关键字或标识符")
    subdir: str = Field(default="", description="可选：限定检索的子目录")
    file_glob: str = Field(default="", description="可选：文件名通配过滤，例如 '*.py' 或 '*.tsx'")
    case_sensitive: bool = Field(default=False, description="是否区分大小写")
    max_hits: int = Field(default=30, ge=1, le=60, description="最多返回命中条数")


class _WriteWorkspaceFileArgs(BaseModel):
    path: str = Field(..., min_length=1, description="要写入或新建的文件相对路径（严格限定在当前绑定工作区内）")
    content: str = Field(..., description="完整文件内容（UTF-8 编码）")


def _extract_workspace_path(config: Optional[RunnableConfig]) -> Optional[str]:
    configurable = (config or {}).get("configurable", {})
    raw = configurable.get("workspace_path")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


def get_workspace_tool_descriptors() -> list[ToolDescriptor]:
    """返回会话绑定本地工作区的 4 个沙盒文件工具（3 个只读自动放行 + 1 个写入走 HITL 人工审批）。"""

    async def _list_files(
        subdir: str = "",
        max_depth: int = 3,
        max_entries: int = 120,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        ws = _extract_workspace_path(config)
        if not ws:
            return "当前对话尚未绑定本地工作区目录。请先在界面左上角「打开项目」或对话顶栏点击「关联本地目录」选择文件夹。"
        try:
            return await asyncio.to_thread(_walk_workspace_tree, ws, subdir, max_depth, max_entries)
        except Exception as exc:
            return f"浏览工作区失败：{exc}"

    async def _read_file(
        path: str,
        start_line: int = 1,
        end_line: int = 200,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        ws = _extract_workspace_path(config)
        if not ws:
            return "当前对话尚未绑定本地工作区目录。请先在对话顶栏点击「关联本地目录」选择文件夹。"
        try:
            res = await asyncio.to_thread(
                preview_workspace_file,
                ws,
                path,
                start_line=start_line,
                end_line=end_line,
                max_chars=14000,
            )
            return (
                f"===== {res.relative_path}（第 {res.start_line}~{res.end_line} 行 / 共 {res.total_lines} 行）=====\n"
                f"{res.content}"
            )
        except Exception as exc:
            return f"读取工作区文件失败：{exc}"

    async def _search_text(
        query: str,
        subdir: str = "",
        file_glob: str = "",
        case_sensitive: bool = False,
        max_hits: int = 30,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        ws = _extract_workspace_path(config)
        if not ws:
            return "当前对话尚未绑定本地工作区目录。请先在对话顶栏点击「关联本地目录」选择文件夹。"
        try:
            return await asyncio.to_thread(
                _search_in_workspace, ws, query, subdir, file_glob, case_sensitive, max_hits
            )
        except Exception as exc:
            return f"检索工作区失败：{exc}"

    async def _write_file(
        path: str,
        content: str,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        ws = _extract_workspace_path(config)
        if not ws:
            return "写入失败：当前对话尚未绑定本地工作区目录。"
        try:
            return await asyncio.to_thread(_write_file_in_workspace, ws, path, content)
        except Exception as exc:
            return f"写入工作区文件失败：{exc}"

    return [
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_list_files,
                name="list_workspace_files",
                description="列出当前对话所绑定本地工作区目录的文件树（自动跳过 .git / node_modules / .venv 等依赖目录）。",
                args_schema=_ListWorkspaceArgs,
            ),
            source="builtin",
            raw_name="list_workspace_files",
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_read_file,
                name="read_workspace_file",
                description="按行号区间读取当前对话所绑定本地工作区内的代码、Markdown、配置或日志文件原文。",
                args_schema=_ReadWorkspaceFileArgs,
            ),
            source="builtin",
            raw_name="read_workspace_file",
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_search_text,
                name="search_workspace_text",
                description="在当前对话所绑定本地工作区的源码和文档中按关键字快速检索，定位文件名与精确行号。",
                args_schema=_SearchWorkspaceArgs,
            ),
            source="builtin",
            raw_name="search_workspace_text",
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_write_file,
                name="write_workspace_file",
                description="向当前对话所绑定本地工作区新建或修改指定文件（高风险本地写入操作，将触发人工审批确认后执行）。",
                args_schema=_WriteWorkspaceFileArgs,
            ),
            source="builtin",
            raw_name="write_workspace_file",
            risk_level=RiskLevel.WRITE,
        ),
    ]
