"""内置工具统一沙盒文件解析与安全导出辅助模块（兼容会话上传附件与绑定本地工作区）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal, Optional
from uuid import uuid4

from langchain_core.runnables import RunnableConfig

from lucid.config import WorkspacePaths

from .workspace_tools import _is_sensitive_file


def safe_segment(raw: str, fallback: str) -> str:
    """与 file_api.py 保持一致的路径段净化规则。"""
    cleaned = re.sub(r"[^a-zA-Z0-9._\-\u4e00-\u9fff]+", "_", (raw or "").strip())
    cleaned = cleaned.strip("._")
    return cleaned[:64] or fallback


def safe_filename(raw: str, *, default_stem: str = "document", required_ext: str = "") -> str:
    """净化单个文件名并确保带有期望扩展名（不保留路径穿越片段）。"""
    name = Path((raw or "").strip() or default_stem).name
    stem = safe_segment(Path(name).stem, default_stem)
    suffix = re.sub(r"[^a-zA-Z0-9.]+", "", Path(name).suffix.lower())[:16]
    if required_ext:
        ext = required_ext if required_ext.startswith(".") else f".{required_ext}"
        if suffix != ext.lower():
            suffix = ext.lower()
    return f"{stem}{suffix}"


def extract_tool_context(config: Optional[RunnableConfig]) -> tuple[str, Optional[str]]:
    """从 RunnableConfig 中安全提取 (session_id, workspace_path)。"""
    configurable = (config or {}).get("configurable", {})
    raw_sid = configurable.get("display_session_id") or configurable.get("thread_id") or "global"
    session_id = str(raw_sid).strip() or "global"
    raw_ws = configurable.get("workspace_path")
    workspace_path = str(raw_ws).strip() if isinstance(raw_ws, str) and raw_ws.strip() else None
    return session_id, workspace_path


def _allowed_read_roots(
    *,
    paths: WorkspacePaths,
    session_id: str,
    workspace_path: Optional[str],
) -> tuple[Optional[Path], Path, Path]:
    ws_root: Optional[Path] = None
    if workspace_path:
        candidate = Path(workspace_path).expanduser().resolve()
        if candidate.is_dir():
            ws_root = candidate
    safe_sid = safe_segment(session_id, "global")
    session_upload_dir = (paths.uploads_dir / safe_sid).resolve()
    global_upload_dir = (paths.uploads_dir / "global").resolve()
    return ws_root, session_upload_dir, global_upload_dir


def _match_in_upload_dir(upload_dir: Path, filename_hint: str) -> Optional[Path]:
    """在会话上传目录中按完整文件名、原始文件名后缀或 file_id 前缀安全匹配最近上传的文件。"""
    if not upload_dir.is_dir():
        return None
    hint_name = Path(filename_hint).name
    if not hint_name:
        return None

    direct = (upload_dir / hint_name).resolve()
    if direct.is_relative_to(upload_dir) and direct.is_file():
        return direct

    hint_low = hint_name.lower()
    matches: list[Path] = []
    for child in upload_dir.iterdir():
        try:
            resolved = child.resolve()
            if not resolved.is_relative_to(upload_dir) or not resolved.is_file():
                continue
        except OSError:
            continue
        cname_low = child.name.lower()
        if cname_low == hint_low or cname_low.endswith(f"_{hint_low}") or cname_low.startswith(f"{hint_low}_"):
            matches.append(resolved)
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def resolve_readable_file(
    raw_path: str,
    *,
    paths: WorkspacePaths,
    session_id: str,
    workspace_path: Optional[str],
) -> tuple[Path, str]:
    """安全解析可读文件路径（限定在当前会话绑定工作区或当前会话上传附件目录内）。

    返回 `(resolved_path, display_label)`；若越权或命中敏感密钥文件则抛出 `PermissionError`，
    若不存在则抛出 `FileNotFoundError`。
    """
    cleaned = (raw_path or "").strip().strip("'\"")
    if not cleaned:
        raise ValueError("文件路径不能为空。")

    ws_root, session_upload_dir, global_upload_dir = _allowed_read_roots(
        paths=paths,
        session_id=session_id,
        workspace_path=workspace_path,
    )
    uploads_root = paths.uploads_dir.resolve()
    app_ws_root = paths.root.resolve()
    norm_slash = cleaned.replace("\\", "/")

    target: Optional[Path] = None
    display_label = cleaned
    candidate = Path(cleaned)

    # 1. 绝对路径：严格限制必须位于绑定工作区或当前会话上传目录内
    if candidate.is_absolute():
        resolved = candidate.resolve()
        in_ws = ws_root is not None and resolved.is_relative_to(ws_root)
        in_sess_up = resolved.is_relative_to(session_upload_dir)
        in_global_up = resolved.is_relative_to(global_upload_dir)
        if not (in_ws or in_sess_up or in_global_up):
            raise PermissionError(
                f"越权拦截：文件 `{cleaned}` 不在当前会话绑定的本地工作区或当前会话上传附件目录内。"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"未找到指定文件：{cleaned}")
        target = resolved
        if in_ws and ws_root is not None:
            display_label = resolved.relative_to(ws_root).as_posix()
        elif resolved.is_relative_to(app_ws_root):
            display_label = resolved.relative_to(app_ws_root).as_posix()

    # 2. 显式 uploads/... 相对路径（对应前端上传附件消息里的 工作区路径: uploads/<sid>/<file>）
    if target is None and norm_slash.lstrip("./").startswith("uploads/"):
        rel_clean = norm_slash.lstrip("./")
        resolved = (app_ws_root / rel_clean).resolve()
        in_allowed_upload = (
            resolved.is_relative_to(session_upload_dir)
            or resolved.is_relative_to(global_upload_dir)
            or (safe_segment(session_id, "global") == "global" and resolved.is_relative_to(uploads_root))
        )
        if not in_allowed_upload:
            raise PermissionError(
                f"越权拦截：禁止跨会话访问或路径穿越读取 `{cleaned}`。"
            )
        if resolved.is_file():
            target = resolved
            display_label = resolved.relative_to(app_ws_root).as_posix()
        else:
            raise FileNotFoundError(f"未找到上传附件：`{cleaned}`。")

    # 3. 显式 workspace 相对路径（拦截 .. 越出工作区）
    if target is None and ws_root is not None:
        resolved_ws = (ws_root / candidate).resolve()
        if not resolved_ws.is_relative_to(ws_root):
            raise PermissionError(
                f"越权拦截：路径 `{cleaned}` 超出当前会话绑定的本地工作区 `{ws_root}`。"
            )
        if resolved_ws.is_file():
            target = resolved_ws
            display_label = resolved_ws.relative_to(ws_root).as_posix()

    # 4. 在当前会话上传目录（及 global 兜底）中按文件名模糊匹配
    if target is None:
        if ".." in Path(cleaned).parts:
            raise PermissionError(f"越权拦截：路径 `{cleaned}` 包含非法上级目录穿越片段。")
        found_upload = _match_in_upload_dir(session_upload_dir, cleaned) or _match_in_upload_dir(
            global_upload_dir, cleaned
        )
        if found_upload is not None:
            target = found_upload
            display_label = (
                found_upload.relative_to(app_ws_root).as_posix()
                if found_upload.is_relative_to(app_ws_root)
                else found_upload.name
            )

    if target is None:
        scope_hints: list[str] = ["当前会话上传附件目录"]
        if ws_root is not None:
            scope_hints.insert(0, f"已绑定工作区 `{ws_root}`")
        raise FileNotFoundError(
            f"在{' 与 '.join(scope_hints)}中均未找到文件 `{cleaned}`。请确认文件名或先上传/挂载对应目录。"
        )

    if _is_sensitive_file(target):
        raise PermissionError(
            f"安全拦截：为防止凭据泄露，禁止直接读取或上传识别敏感密钥文件 `{target.name}`。"
        )

    return target, display_label


@dataclass(frozen=True)
class OutputLocation:
    """文档生成落盘目标信息。"""

    primary_path: Path
    display_path: str
    storage_scope: Literal["workspace", "session_files"]
    download_url: Optional[str] = None
    mirror_path: Optional[Path] = None


def resolve_output_location(
    filename_or_path: str,
    *,
    required_ext: str,
    output_target: Literal["auto", "workspace", "session_files"],
    paths: WorkspacePaths,
    session_id: str,
    workspace_path: Optional[str],
    create_download_mirror: bool = True,
) -> OutputLocation:
    """安全规划文档生成落盘路径（支持写入绑定本地工作区或当前会话可下载文件目录）。"""
    raw = (filename_or_path or "").strip().strip("'\"")
    if not raw:
        raise ValueError("输出文件名或相对路径不能为空。")

    ext = required_ext if required_ext.startswith(".") else f".{required_ext}"
    ws_root: Optional[Path] = None
    if workspace_path:
        candidate = Path(workspace_path).expanduser().resolve()
        if candidate.is_dir():
            ws_root = candidate

    use_workspace = (output_target == "workspace") or (output_target == "auto" and ws_root is not None)
    safe_sid = safe_segment(session_id, "global")

    if use_workspace:
        if ws_root is None:
            raise ValueError(
                "当前会话尚未绑定本地工作区目录，无法写入 workspace；"
                "请先绑定本地目录或将 output_target 设为 'session_files'。"
            )
        rel_candidate = Path(raw)
        if rel_candidate.suffix.lower() != ext.lower():
            rel_candidate = rel_candidate.with_name(f"{rel_candidate.name}{ext}")
        resolved = (
            rel_candidate.resolve()
            if rel_candidate.is_absolute()
            else (ws_root / rel_candidate).resolve()
        )
        if not resolved.is_relative_to(ws_root):
            raise PermissionError(
                f"越权拦截：输出路径 `{raw}` 超出当前会话绑定的工作区 `{ws_root}`。"
            )
        if _is_sensitive_file(resolved):
            raise PermissionError(f"安全拦截：禁止覆写敏感密钥文件 `{resolved.name}`。")

        mirror_path: Optional[Path] = None
        download_url: Optional[str] = None
        if create_download_mirror:
            paths.ensure_dirs()
            sess_dir = (paths.uploads_dir / safe_sid).resolve()
            sess_dir.mkdir(parents=True, exist_ok=True)
            safe_name = safe_filename(resolved.name, default_stem="document", required_ext=ext)
            stored_name = f"doc_{uuid4().hex[:10]}_{safe_name}"
            mirror_candidate = (sess_dir / stored_name).resolve()
            if mirror_candidate.is_relative_to(paths.uploads_dir.resolve()):
                mirror_path = mirror_candidate
                download_url = f"/api/files/{safe_sid}/{stored_name}"

        return OutputLocation(
            primary_path=resolved,
            display_path=resolved.relative_to(ws_root).as_posix(),
            storage_scope="workspace",
            download_url=download_url,
            mirror_path=mirror_path,
        )

    # 写入当前会话专属文件目录 workspace/uploads/<safe_sid>/，前端可直接通过 /api/files/... 下载
    paths.ensure_dirs()
    sess_dir = (paths.uploads_dir / safe_sid).resolve()
    if not sess_dir.is_relative_to(paths.uploads_dir.resolve()):
        raise PermissionError("非法会话导出目录。")
    sess_dir.mkdir(parents=True, exist_ok=True)

    safe_name = safe_filename(raw, default_stem="document", required_ext=ext)
    stored_name = f"doc_{uuid4().hex[:10]}_{safe_name}"
    target = (sess_dir / stored_name).resolve()
    if not target.is_relative_to(paths.uploads_dir.resolve()):
        raise PermissionError("非法输出文件名路径。")

    display_rel = target.relative_to(paths.root.resolve()).as_posix()
    return OutputLocation(
        primary_path=target,
        display_path=display_rel,
        storage_scope="session_files",
        download_url=f"/api/files/{safe_sid}/{stored_name}",
        mirror_path=None,
    )
