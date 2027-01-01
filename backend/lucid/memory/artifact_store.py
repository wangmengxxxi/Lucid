"""大信息引用存储（Artifact Handle Store）：原文落盘 workspace/artifacts/，元数据入 PG/内存。"""

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
from typing import Optional, Protocol
from uuid import uuid4

from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, WorkspacePaths, dt_to_iso, iso_to_dt
from lucid.schemas import ArtifactMeta, ArtifactReadResult, ArtifactSearchHit, ArtifactSearchResult

DEFAULT_TTL_DAYS = 30
HEAD_PREVIEW_CHARS = 600
TAIL_PREVIEW_CHARS = 400


def build_artifact_preview(text: str) -> str:
    """提取头尾高信息密度预览（兼顾代码大纲、文档开头与报错栈尾部结论）。"""
    stripped = text.strip()
    if len(stripped) <= HEAD_PREVIEW_CHARS + TAIL_PREVIEW_CHARS + 80:
        return stripped
    head = stripped[:HEAD_PREVIEW_CHARS].rstrip()
    tail = stripped[-TAIL_PREVIEW_CHARS:].lstrip()
    omitted = len(stripped) - len(head) - len(tail)
    return f"{head}\n... [中间省略 {omitted} 字符] ...\n{tail}"


def build_artifact_reference_card(meta: ArtifactMeta) -> str:
    """构建发给 LLM 的高信息密度引用卡片（包含元数据、头尾预览与按需查阅指令）。"""
    return (
        f"[大输出已归档为引用 | artifact_id={meta.artifact_id}]\n"
        f"- 来源: {meta.source_tool} | 标题: {meta.title or '大文本输出'}\n"
        f"- 规模: {meta.char_count} 字符 / {meta.line_count} 行\n"
        f"- 头尾预览:\n{meta.preview}\n"
        f"- 按需查阅: 如需细节，请调用 `search_artifact(artifact_id=\"{meta.artifact_id}\", query=\"关键词\")` "
        f"或 `read_artifact(artifact_id=\"{meta.artifact_id}\", start_line=1, end_line=80)`。"
    )


def _safe_session_folder(root: Path, session_id: str) -> Path:
    safe_sid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in session_id)[:64] or "global"
    folder = (root / safe_sid).resolve()
    if not folder.is_relative_to(root.resolve()):
        raise ValueError("非法会话目录路径")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


class ArtifactStore(Protocol):
    """大信息引用存储协议。"""

    async def save_text(
        self,
        *,
        session_id: str,
        content: str,
        source_tool: str = "unknown",
        title: str = "",
        run_id: Optional[str] = None,
        content_type: str = "text/plain",
        pinned: bool = False,
    ) -> ArtifactMeta: ...

    async def get_meta(self, artifact_id: str) -> Optional[ArtifactMeta]: ...

    async def list_artifacts(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[ArtifactMeta]: ...

    async def read_lines(
        self,
        artifact_id: str,
        *,
        start_line: int = 1,
        end_line: int = 120,
        max_chars: int = 6000,
    ) -> Optional[ArtifactReadResult]: ...

    async def search_content(
        self,
        artifact_id: str,
        *,
        query: str,
        context_lines: int = 2,
        max_hits: int = 8,
    ) -> Optional[ArtifactSearchResult]: ...

    async def set_pinned(self, artifact_id: str, *, pinned: bool) -> Optional[ArtifactMeta]: ...

    async def count_all(self) -> int: ...

    async def delete_by_session(self, session_id: str) -> int: ...


class _BaseFileArtifactMixin:
    """共享的磁盘安全读写、行区间读取与关键词检索实现。"""

    _paths: WorkspacePaths

    def _write_disk_file(self, session_id: str, artifact_id: str, content: str) -> tuple[str, str, int]:
        self._paths.ensure_dirs()
        folder = _safe_session_folder(self._paths.artifacts_dir, session_id)
        file_path = (folder / f"{artifact_id}.txt").resolve()
        if not file_path.is_relative_to(self._paths.artifacts_dir.resolve()):
            raise ValueError("Artifact 路径越界")
        raw = content.encode("utf-8")
        file_path.write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        line_count = content.count("\n") + (1 if content else 0)
        return str(file_path), sha, line_count

    def _read_disk_text(self, meta: ArtifactMeta) -> str:
        path = Path(meta.file_path).resolve()
        if not path.is_relative_to(self._paths.artifacts_dir.resolve()) or not path.is_file():
            raise FileNotFoundError(f"未找到 Artifact 正文文件: {meta.artifact_id}")
        return path.read_text(encoding="utf-8", errors="replace")

    def _delete_disk_file(self, file_path: str) -> None:
        try:
            path = Path(file_path).resolve()
            if path.is_relative_to(self._paths.artifacts_dir.resolve()) and path.is_file():
                path.unlink()
        except Exception:
            pass

    def _slice_lines(
        self,
        meta: ArtifactMeta,
        *,
        start_line: int,
        end_line: int,
        max_chars: int,
    ) -> ArtifactReadResult:
        text = self._read_disk_text(meta)
        lines = text.splitlines()
        total = len(lines)
        safe_start = max(1, min(start_line, max(1, total)))
        safe_end = max(safe_start, min(end_line, max(1, total)))
        selected = lines[safe_start - 1 : safe_end]
        numbered = [f"{safe_start + idx:>5} | {line}" for idx, line in enumerate(selected)]
        joined = "\n".join(numbered)
        truncated = False
        if len(joined) > max_chars:
            joined = joined[:max_chars] + f"\n... [结果已按 {max_chars} 字符上限截断，请缩小行号范围]"
            truncated = True
        return ArtifactReadResult(
            meta=meta,
            start_line=safe_start,
            end_line=safe_end,
            total_lines=total,
            content=joined,
            truncated=truncated,
        )

    def _search_in_text(
        self,
        meta: ArtifactMeta,
        *,
        query: str,
        context_lines: int,
        max_hits: int,
    ) -> ArtifactSearchResult:
        text = self._read_disk_text(meta)
        lines = text.splitlines()
        q_lower = query.strip().lower()
        hits: list[ArtifactSearchHit] = []
        total_hits = 0
        if q_lower:
            for idx, line in enumerate(lines):
                if q_lower in line.lower():
                    total_hits += 1
                    if len(hits) < max(1, min(max_hits, 20)):
                        lo = max(0, idx - context_lines)
                        hi = min(len(lines), idx + context_lines + 1)
                        snippet = "\n".join(f"{n + 1:>5} | {lines[n]}" for n in range(lo, hi))
                        hits.append(ArtifactSearchHit(line_number=idx + 1, snippet=snippet[:1000]))
        return ArtifactSearchResult(
            artifact_id=meta.artifact_id,
            query=query,
            total_hits=total_hits,
            hits=hits,
        )


class PostgresArtifactStore(_BaseFileArtifactMixin):
    """基于 PostgreSQL lucid_artifacts + 本地 workspace/artifacts/ 的大引用存储。"""

    def __init__(self, pool: AsyncConnectionPool, paths: WorkspacePaths) -> None:
        self._pool = pool
        self._paths = paths

    async def save_text(
        self,
        *,
        session_id: str,
        content: str,
        source_tool: str = "unknown",
        title: str = "",
        run_id: Optional[str] = None,
        content_type: str = "text/plain",
        pinned: bool = False,
    ) -> ArtifactMeta:
        artifact_id = f"art_{uuid4().hex[:12]}"
        file_path, sha, line_count = self._write_disk_file(session_id, artifact_id, content)
        now = datetime.now(timezone.utc)
        expires_at = None if pinned else now + timedelta(days=DEFAULT_TTL_DAYS)
        preview = build_artifact_preview(content)
        resolved_title = title.strip() or f"{source_tool} 输出归档"

        sql = """
            INSERT INTO lucid_artifacts (
                artifact_id, session_id, run_id, source_tool, title, content_type,
                char_count, line_count, preview, file_path, sha256, pinned, expires_at, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        async with self._pool.connection() as conn:
            await conn.execute(
                sql,
                (
                    artifact_id,
                    session_id,
                    run_id,
                    source_tool,
                    resolved_title,
                    content_type,
                    len(content),
                    line_count,
                    preview,
                    file_path,
                    sha,
                    pinned,
                    expires_at,
                    now,
                ),
            )
        return ArtifactMeta(
            artifact_id=artifact_id,
            session_id=session_id,
            run_id=run_id,
            source_tool=source_tool,
            title=resolved_title,
            content_type=content_type,
            char_count=len(content),
            line_count=line_count,
            preview=preview,
            file_path=file_path,
            sha256=sha,
            pinned=pinned,
            expires_at=expires_at,
            created_at=now,
        )

    async def get_meta(self, artifact_id: str) -> Optional[ArtifactMeta]:
        sql = "SELECT * FROM lucid_artifacts WHERE artifact_id = %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (artifact_id,))
            row = await cur.fetchone()
        return self._row_to_meta(row) if row else None

    async def list_artifacts(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[ArtifactMeta]:
        capped = max(1, min(limit, 200))
        async with self._pool.connection() as conn:
            if session_id:
                cur = await conn.execute(
                    """
                    SELECT * FROM lucid_artifacts
                    WHERE session_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (session_id, capped),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM lucid_artifacts ORDER BY created_at DESC LIMIT %s",
                    (capped,),
                )
            rows = await cur.fetchall()
        return [self._row_to_meta(r) for r in rows]

    async def read_lines(
        self,
        artifact_id: str,
        *,
        start_line: int = 1,
        end_line: int = 120,
        max_chars: int = 6000,
    ) -> Optional[ArtifactReadResult]:
        meta = await self.get_meta(artifact_id)
        if meta is None:
            return None
        return self._slice_lines(meta, start_line=start_line, end_line=end_line, max_chars=max_chars)

    async def search_content(
        self,
        artifact_id: str,
        *,
        query: str,
        context_lines: int = 2,
        max_hits: int = 8,
    ) -> Optional[ArtifactSearchResult]:
        meta = await self.get_meta(artifact_id)
        if meta is None:
            return None
        return self._search_in_text(meta, query=query, context_lines=context_lines, max_hits=max_hits)

    async def set_pinned(self, artifact_id: str, *, pinned: bool) -> Optional[ArtifactMeta]:
        expires_at = None if pinned else datetime.now(timezone.utc) + timedelta(days=DEFAULT_TTL_DAYS)
        sql = """
            UPDATE lucid_artifacts
            SET pinned = %s, expires_at = %s
            WHERE artifact_id = %s
            RETURNING *
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (pinned, expires_at, artifact_id))
            row = await cur.fetchone()
        return self._row_to_meta(row) if row else None

    async def count_all(self) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT COUNT(*) AS cnt FROM lucid_artifacts")
            row = await cur.fetchone()
        return int(row["cnt"]) if row else 0

    async def delete_by_session(self, session_id: str) -> int:
        items = await self.list_artifacts(session_id=session_id, limit=200)
        for item in items:
            if not item.pinned:
                self._delete_disk_file(item.file_path)
        sql = "DELETE FROM lucid_artifacts WHERE session_id = %s AND pinned = FALSE"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id,))
            return cur.rowcount or 0

    @staticmethod
    def _row_to_meta(row: dict) -> ArtifactMeta:
        return ArtifactMeta(
            artifact_id=row["artifact_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            source_tool=row["source_tool"],
            title=row["title"],
            content_type=row["content_type"],
            char_count=row["char_count"],
            line_count=row["line_count"],
            preview=row["preview"],
            file_path=row["file_path"],
            sha256=row["sha256"],
            pinned=bool(row["pinned"]),
            expires_at=row["expires_at"],
            created_at=row["created_at"],
        )


class InMemoryArtifactStore(_BaseFileArtifactMixin):
    """单元测试用 Artifact 存储（依然真实写盘到临时 workspace/artifacts/ 以完整校验磁盘逻辑）。"""

    def __init__(self, paths: WorkspacePaths) -> None:
        self._paths = paths
        self._items: dict[str, ArtifactMeta] = {}

    async def save_text(
        self,
        *,
        session_id: str,
        content: str,
        source_tool: str = "unknown",
        title: str = "",
        run_id: Optional[str] = None,
        content_type: str = "text/plain",
        pinned: bool = False,
    ) -> ArtifactMeta:
        artifact_id = f"art_{uuid4().hex[:12]}"
        file_path, sha, line_count = self._write_disk_file(session_id, artifact_id, content)
        now = datetime.now(timezone.utc)
        expires_at = None if pinned else now + timedelta(days=DEFAULT_TTL_DAYS)
        meta = ArtifactMeta(
            artifact_id=artifact_id,
            session_id=session_id,
            run_id=run_id,
            source_tool=source_tool,
            title=title.strip() or f"{source_tool} 输出归档",
            content_type=content_type,
            char_count=len(content),
            line_count=line_count,
            preview=build_artifact_preview(content),
            file_path=file_path,
            sha256=sha,
            pinned=pinned,
            expires_at=expires_at,
            created_at=now,
        )
        self._items[artifact_id] = meta
        return meta

    async def get_meta(self, artifact_id: str) -> Optional[ArtifactMeta]:
        return self._items.get(artifact_id)

    async def list_artifacts(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[ArtifactMeta]:
        items = list(self._items.values())
        if session_id:
            items = [i for i in items if i.session_id == session_id]
        items.sort(key=lambda x: x.created_at, reverse=True)
        return items[: max(1, min(limit, 200))]

    async def read_lines(
        self,
        artifact_id: str,
        *,
        start_line: int = 1,
        end_line: int = 120,
        max_chars: int = 6000,
    ) -> Optional[ArtifactReadResult]:
        meta = self._items.get(artifact_id)
        if meta is None:
            return None
        return self._slice_lines(meta, start_line=start_line, end_line=end_line, max_chars=max_chars)

    async def search_content(
        self,
        artifact_id: str,
        *,
        query: str,
        context_lines: int = 2,
        max_hits: int = 8,
    ) -> Optional[ArtifactSearchResult]:
        meta = self._items.get(artifact_id)
        if meta is None:
            return None
        return self._search_in_text(meta, query=query, context_lines=context_lines, max_hits=max_hits)

    async def set_pinned(self, artifact_id: str, *, pinned: bool) -> Optional[ArtifactMeta]:
        meta = self._items.get(artifact_id)
        if meta is None:
            return None
        expires_at = None if pinned else datetime.now(timezone.utc) + timedelta(days=DEFAULT_TTL_DAYS)
        updated = meta.model_copy(update={"pinned": pinned, "expires_at": expires_at})
        self._items[artifact_id] = updated
        return updated

    async def count_all(self) -> int:
        return len(self._items)

    async def delete_by_session(self, session_id: str) -> int:
        to_remove = [k for k, v in self._items.items() if v.session_id == session_id and not v.pinned]
        for key in to_remove:
            self._delete_disk_file(self._items[key].file_path)
            del self._items[key]
        return len(to_remove)


class SqliteArtifactStore(_BaseFileArtifactMixin):
    """基于 SQLite lucid_artifacts + 本地 workspace/artifacts/ 的大引用存储。"""

    def __init__(self, db: SQLiteDatabaseManager, paths: WorkspacePaths) -> None:
        self._db = db
        self._paths = paths

    async def save_text(
        self,
        *,
        session_id: str,
        content: str,
        source_tool: str = "unknown",
        title: str = "",
        run_id: Optional[str] = None,
        content_type: str = "text/plain",
        pinned: bool = False,
    ) -> ArtifactMeta:
        artifact_id = f"art_{uuid4().hex[:12]}"
        file_path, sha, line_count = self._write_disk_file(session_id, artifact_id, content)
        now = datetime.now(timezone.utc)
        expires_at = None if pinned else now + timedelta(days=DEFAULT_TTL_DAYS)
        preview = build_artifact_preview(content)
        resolved_title = title.strip() or f"{source_tool} 输出归档"
        await self._db.execute_write(
            """
            INSERT INTO lucid_artifacts (
                artifact_id, session_id, run_id, source_tool, title, content_type,
                char_count, line_count, preview, file_path, sha256, pinned, expires_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                artifact_id,
                session_id,
                run_id,
                source_tool,
                resolved_title,
                content_type,
                len(content),
                line_count,
                preview,
                file_path,
                sha,
                1 if pinned else 0,
                dt_to_iso(expires_at),
                dt_to_iso(now),
            ),
        )
        return ArtifactMeta(
            artifact_id=artifact_id,
            session_id=session_id,
            run_id=run_id,
            source_tool=source_tool,
            title=resolved_title,
            content_type=content_type,
            char_count=len(content),
            line_count=line_count,
            preview=preview,
            file_path=file_path,
            sha256=sha,
            pinned=pinned,
            expires_at=expires_at,
            created_at=now,
        )

    async def get_meta(self, artifact_id: str) -> Optional[ArtifactMeta]:
        row = await self._db.fetch_one(
            "SELECT * FROM lucid_artifacts WHERE artifact_id = ?", (artifact_id,)
        )
        return self._row_to_meta(row) if row else None

    async def list_artifacts(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[ArtifactMeta]:
        capped = max(1, min(limit, 200))
        if session_id:
            rows = await self._db.fetch_all(
                "SELECT * FROM lucid_artifacts WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, capped),
            )
        else:
            rows = await self._db.fetch_all(
                "SELECT * FROM lucid_artifacts ORDER BY created_at DESC LIMIT ?",
                (capped,),
            )
        return [self._row_to_meta(r) for r in rows]

    async def read_lines(
        self,
        artifact_id: str,
        *,
        start_line: int = 1,
        end_line: int = 120,
        max_chars: int = 6000,
    ) -> Optional[ArtifactReadResult]:
        meta = await self.get_meta(artifact_id)
        if meta is None:
            return None
        return self._slice_lines(meta, start_line=start_line, end_line=end_line, max_chars=max_chars)

    async def search_content(
        self,
        artifact_id: str,
        *,
        query: str,
        context_lines: int = 2,
        max_hits: int = 8,
    ) -> Optional[ArtifactSearchResult]:
        meta = await self.get_meta(artifact_id)
        if meta is None:
            return None
        return self._search_in_text(meta, query=query, context_lines=context_lines, max_hits=max_hits)

    async def set_pinned(self, artifact_id: str, *, pinned: bool) -> Optional[ArtifactMeta]:
        expires_at = None if pinned else datetime.now(timezone.utc) + timedelta(days=DEFAULT_TTL_DAYS)
        row = await self._db.execute_write_returning_one(
            """
            UPDATE lucid_artifacts
            SET pinned = ?, expires_at = ?
            WHERE artifact_id = ?
            RETURNING *
            """,
            (1 if pinned else 0, dt_to_iso(expires_at), artifact_id),
        )
        return self._row_to_meta(row) if row else None

    async def count_all(self) -> int:
        row = await self._db.fetch_one("SELECT COUNT(*) AS cnt FROM lucid_artifacts")
        return int(row["cnt"]) if row else 0

    async def delete_by_session(self, session_id: str) -> int:
        items = await self.list_artifacts(session_id=session_id, limit=200)
        for item in items:
            if not item.pinned:
                self._delete_disk_file(item.file_path)
        return await self._db.execute_write(
            "DELETE FROM lucid_artifacts WHERE session_id = ? AND pinned = 0", (session_id,)
        )

    @staticmethod
    def _row_to_meta(row: dict) -> ArtifactMeta:
        return ArtifactMeta(
            artifact_id=row["artifact_id"],
            session_id=row["session_id"],
            run_id=row["run_id"],
            source_tool=row["source_tool"],
            title=row["title"],
            content_type=row["content_type"],
            char_count=int(row["char_count"]),
            line_count=int(row["line_count"]),
            preview=row["preview"],
            file_path=row["file_path"],
            sha256=row["sha256"],
            pinned=bool(row["pinned"]),
            expires_at=iso_to_dt(row["expires_at"]),
            created_at=iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
        )
