"""会话文件上传与本地附件读取接口（文本/代码自动沉淀为 Artifact，全量落盘 workspace/uploads）。"""

from __future__ import annotations

import mimetypes
from pathlib import Path
import re
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from lucid.config import WorkspacePaths
from lucid.schemas import ApiResponse
from lucid.service import MemoryService

router = APIRouter(prefix="/files", tags=["Files"])

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
INLINE_EXCERPT_LIMIT = 2400

TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env", ".csv", ".tsv",
    ".log", ".html", ".htm", ".css", ".scss", ".less", ".sql", ".sh", ".bash", ".zsh",
    ".ps1", ".bat", ".cmd", ".xml", ".java", ".kt", ".go", ".rs", ".c", ".cpp", ".h",
    ".hpp", ".cs", ".rb", ".php", ".swift", ".r", ".vue", ".svelte", ".dockerfile",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg", ".ico"}


class UploadedFileDTO(BaseModel):
    """已上传附件元数据与上下文注入摘要。"""

    file_id: str = Field(..., description="附件唯一 ID")
    session_id: str = Field(..., description="归属会话 ID")
    filename: str = Field(..., description="原始文件名")
    stored_name: str = Field(..., description="落盘安全文件名")
    relative_path: str = Field(..., description="相对工作区的安全路径（可直接供 read_file 读取）")
    content_type: str = Field(..., description="MIME 类型")
    size_bytes: int = Field(..., ge=0, description="文件字节大小")
    is_text: bool = Field(default=False, description="是否为可读文本/代码文件")
    is_image: bool = Field(default=False, description="是否为图片文件")
    artifact_id: Optional[str] = Field(default=None, description="文本类附件自动归档的 Artifact ID")
    line_count: Optional[int] = Field(default=None, description="文本行数")
    char_count: Optional[int] = Field(default=None, description="文本字符数")
    preview: str = Field(default="", description="供 UI 展示的简短预览")
    inline_excerpt: str = Field(default="", description="适合直接附带给 AI 的精简摘录")
    download_url: str = Field(..., description="附件本地访问/预览地址")


def _safe_segment(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._\-\u4e00-\u9fff]+", "_", raw.strip())
    cleaned = cleaned.strip("._")
    return cleaned[:64] or fallback


def _safe_filename(raw: str) -> tuple[str, str]:
    name = Path(raw or "attachment.bin").name
    stem = _safe_segment(Path(name).stem, "file")
    suffix = re.sub(r"[^a-zA-Z0-9.]+", "", Path(name).suffix.lower())[:16]
    return f"{stem}{suffix}", suffix


def _try_decode_text(data: bytes, suffix: str) -> Optional[str]:
    if not data:
        return ""
    if b"\x00" in data[:4096]:
        return None
    if suffix in IMAGE_EXTENSIONS:
        return None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = data.decode(enc)
            if suffix in TEXT_EXTENSIONS:
                return text
            # 未知扩展名仅当非控制字符占比高时识别为文本
            sample = text[:2048]
            ctrl = sum(1 for ch in sample if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
            if len(sample) == 0 or ctrl / len(sample) < 0.03:
                return text
            return None
        except UnicodeDecodeError:
            continue
    return None


@router.post("/upload", response_model=ApiResponse[UploadedFileDTO], summary="上传附件到当前会话工作区")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form(default="global"),
) -> ApiResponse[UploadedFileDTO]:
    paths: WorkspacePaths = request.app.state.paths
    memory_service: MemoryService = request.app.state.memory_service
    paths.ensure_dirs()

    # F5: 分块流式读取并实时熔断，防止超大文件在校验前撑爆内存
    chunks: list[bytes] = []
    total_size = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"文件体积超过上限（最大支持 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）",
            )
        chunks.append(chunk)
    data = b"".join(chunks)

    safe_sid = _safe_segment(session_id, "global")
    safe_orig, suffix = _safe_filename(file.filename or "attachment")
    file_id = f"file_{uuid4().hex[:10]}"
    stored_name = f"{file_id}_{safe_orig}"

    target_dir = (paths.uploads_dir / safe_sid).resolve()
    if not target_dir.is_relative_to(paths.uploads_dir.resolve()):
        raise HTTPException(status_code=400, detail="非法会话目录")
    target_dir.mkdir(parents=True, exist_ok=True)

    target_path = (target_dir / stored_name).resolve()
    if not target_path.is_relative_to(paths.uploads_dir.resolve()):
        raise HTTPException(status_code=400, detail="非法文件名路径")
    target_path.write_bytes(data)

    rel_path = target_path.relative_to(paths.root.resolve()).as_posix()
    content_type = (
        file.content_type
        or mimetypes.guess_type(safe_orig)[0]
        or "application/octet-stream"
    )
    is_image = suffix in IMAGE_EXTENSIONS or content_type.startswith("image/")

    text_content = _try_decode_text(data, suffix)
    is_text = text_content is not None
    artifact_id: Optional[str] = None
    line_count: Optional[int] = None
    char_count: Optional[int] = None
    preview = ""
    inline_excerpt = ""

    if is_text and text_content is not None:
        char_count = len(text_content)
        line_count = len(text_content.splitlines())
        preview = text_content[:260].strip()
        if char_count > 0:
            meta = await memory_service.save_text_artifact(
                session_id=safe_sid,
                content=text_content,
                source_tool="user_upload",
                title=f"用户上传：{file.filename or safe_orig}",
                content_type=content_type,
            )
            artifact_id = meta.artifact_id
        if char_count <= INLINE_EXCERPT_LIMIT:
            inline_excerpt = text_content
        else:
            inline_excerpt = (
                text_content[:1200].rstrip()
                + f"\n... [其余 {char_count - 1200} 字符已归档，请用 read_artifact 或 read_file 按需读取]"
            )

    dto = UploadedFileDTO(
        file_id=file_id,
        session_id=safe_sid,
        filename=file.filename or safe_orig,
        stored_name=stored_name,
        relative_path=rel_path,
        content_type=content_type,
        size_bytes=len(data),
        is_text=is_text,
        is_image=is_image,
        artifact_id=artifact_id,
        line_count=line_count,
        char_count=char_count,
        preview=preview,
        inline_excerpt=inline_excerpt,
        download_url=f"/api/files/{safe_sid}/{stored_name}",
    )
    return ApiResponse.ok(dto)


@router.get("/{session_id}/{stored_name}", summary="读取或预览已上传的会话附件")
async def download_uploaded_file(
    session_id: str,
    stored_name: str,
    request: Request,
) -> FileResponse:
    paths: WorkspacePaths = request.app.state.paths
    if "/" in session_id or "\\" in session_id or ".." in session_id:
        raise HTTPException(status_code=400, detail="非法路径参数")
    if "/" in stored_name or "\\" in stored_name or ".." in stored_name:
        raise HTTPException(status_code=400, detail="非法文件名参数")

    target = (paths.uploads_dir / session_id / stored_name).resolve()
    if not target.is_relative_to(paths.uploads_dir.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="附件不存在")
    media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    return FileResponse(path=target, media_type=media_type, filename=target.name)
