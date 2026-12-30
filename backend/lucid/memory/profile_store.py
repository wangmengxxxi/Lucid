"""L2 核心常驻画像仓储（workspace/memory/profile.md）：SHA-256 缓存、外部修改即时感知与凭据拦截。"""

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Optional

from lucid.config import WorkspacePaths
from lucid.observability import contains_sensitive_secret
from lucid.schemas import ProfileDTO

DEFAULT_PROFILE_CONTENT = """# 用户核心画像（Lucid L2 常驻记忆，建议保持在 800 字以内）

- **沟通风格**：中文交流、简洁直击重点、先给结论再展开细节。
- **工程偏好**：重视清晰分层、强类型校验与可自动化测试。
- **安全与协作红线**：未经用户明确确认，不得执行发邮件、修改外部仓库源码或批量删除等副作用操作。
"""

MAX_RECOMMENDED_PROFILE_CHARS = 800
MAX_HARD_PROFILE_CHARS = 8000


class ProfileStore:
    """管理本地可读核心用户画像 profile.md。"""

    def __init__(self, paths: WorkspacePaths, *, seed_default: bool = True) -> None:
        self._paths = paths
        self._seed_default = seed_default
        self._cached_mtime_ns: Optional[int] = None
        self._cached_dto: Optional[ProfileDTO] = None

    @property
    def profile_path(self) -> Path:
        return self._paths.profile_path

    def ensure_default(self) -> Path:
        """首次启动若不存在 profile.md 则落盘初始模板，人类随时可直接编辑。"""
        self._paths.ensure_dirs()
        target = self.profile_path
        if self._seed_default and not target.exists():
            target.write_text(DEFAULT_PROFILE_CONTENT.strip() + "\n", encoding="utf-8")
        return target

    def load(self) -> ProfileDTO:
        """读取最新画像；按 mtime_ns 缓存，感知用户用本地编辑器直接修改文件。"""
        target = self.profile_path
        if not target.is_file():
            if self._seed_default:
                self.ensure_default()
            else:
                return ProfileDTO(
                    content="",
                    char_count=0,
                    max_recommended_chars=MAX_RECOMMENDED_PROFILE_CHARS,
                    sha256="",
                    updated_at=None,
                )

        stat = target.stat()
        if self._cached_dto is not None and self._cached_mtime_ns == stat.st_mtime_ns:
            return self._cached_dto

        raw_bytes = target.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        updated_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        dto = ProfileDTO(
            content=text,
            char_count=len(text),
            max_recommended_chars=MAX_RECOMMENDED_PROFILE_CHARS,
            sha256=sha,
            updated_at=updated_at,
        )
        self._cached_mtime_ns = stat.st_mtime_ns
        self._cached_dto = dto
        return dto

    def load_text(self) -> str:
        """供 PromptBuilder 直接读取画像正文。"""
        return self.load().content

    def save(self, content: str) -> ProfileDTO:
        """校验脱敏后保存新的核心画像，立即刷新缓存。"""
        cleaned = content.strip()
        if len(cleaned) > MAX_HARD_PROFILE_CHARS:
            raise ValueError(f"核心画像长度不能超过 {MAX_HARD_PROFILE_CHARS} 字符")

        secret_hit = contains_sensitive_secret(cleaned)
        if secret_hit is not None:
            raise ValueError(f"核心画像包含高危敏感凭据（{secret_hit}），已拒绝持久化，请先移除密钥或密码。")

        self._paths.ensure_dirs()
        self.profile_path.write_text(cleaned + ("\n" if cleaned else ""), encoding="utf-8")
        self._cached_mtime_ns = None
        self._cached_dto = None
        return self.load()
