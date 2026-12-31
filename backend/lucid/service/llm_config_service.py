"""多方案大模型配置管理服务（本地 JSON 持久化 + 脱敏视图 + 零重启热切换 + 连通性测试）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Optional
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from lucid.config import AppSettings, WorkspacePaths
from lucid.core.llm_factory import (
    LLM_PROVIDER_PRESETS,
    build_openai_compatible_chat_model,
    mask_api_key,
    resolve_effective_base_url,
    validate_base_url,
)
from lucid.schemas import (
    LLMConfigResponse,
    LLMProfileDTO,
    LLMProfileUpsertRequest,
    LLMTestRequest,
    LLMTestResponse,
)

logger = logging.getLogger("lucid.service.llm_config")

ENV_DEFAULT_PROFILE_ID = "env_default"


@dataclass
class _StoredProfile:
    profile_id: str
    name: str
    provider: str
    model: str
    base_url: str
    api_key: str
    note: str = ""
    updated_at: Optional[datetime] = None
    is_env_fallback: bool = False

    def to_disk_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "name": self.name,
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "note": self.note,
            "updated_at": (self.updated_at or datetime.now(timezone.utc)).isoformat(),
        }

    @classmethod
    def from_disk_dict(cls, raw: dict[str, Any]) -> "_StoredProfile":
        updated_raw = raw.get("updated_at")
        updated_dt: Optional[datetime] = None
        if isinstance(updated_raw, str) and updated_raw.strip():
            try:
                updated_dt = datetime.fromisoformat(updated_raw)
            except ValueError:
                updated_dt = None
        return cls(
            profile_id=str(raw.get("profile_id") or f"prof_{uuid4().hex[:8]}"),
            name=str(raw.get("name") or "未命名方案").strip()[:80],
            provider=str(raw.get("provider") or "compatible").strip().lower()[:40],
            model=str(raw.get("model") or "").strip()[:160],
            base_url=str(raw.get("base_url") or "").strip()[:500],
            api_key=str(raw.get("api_key") or "").strip()[:500],
            note=str(raw.get("note") or "").strip()[:240],
            updated_at=updated_dt,
            is_env_fallback=False,
        )


class LLMConfigService:
    """统一管理多套大模型配置方案（API Key + 请求端点 Base URL + Model），修改后实时热生效。"""

    def __init__(
        self,
        *,
        settings: AppSettings,
        paths: WorkspacePaths,
        on_change: Optional[Callable[[], None]] = None,
        probe_model_factory: Optional[Callable[..., BaseChatModel]] = None,
    ) -> None:
        self._settings = settings
        self._paths = paths
        self._on_change = on_change
        self._probe_model_factory = probe_model_factory or build_openai_compatible_chat_model

        # 记录启动时的 .env 原始配置作为未配置 JSON 时的兜底与回退基线
        self._env_snapshot = {
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "llm_api_key": settings.llm_api_key,
            "llm_base_url": settings.llm_base_url,
            "memory_llm_provider": settings.memory_llm_provider,
            "memory_llm_model": settings.memory_llm_model,
            "memory_llm_api_key": settings.memory_llm_api_key,
            "memory_llm_base_url": settings.memory_llm_base_url,
        }

        self._profiles: list[_StoredProfile] = []
        self._active_profile_id: Optional[str] = None
        self._memory_profile_id: Optional[str] = None
        self._loaded_from_disk: bool = False

        self.load()

    @property
    def config_path(self) -> Path:
        return self._paths.llm_config_path

    # ---------- 加载、持久化与热同步 ----------

    def load(self) -> None:
        """从 workspace/llm_config.json 加载多方案配置；不存在时以 .env 作为初始方案。"""
        path = self.config_path
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                raw_profiles = raw.get("profiles") if isinstance(raw, dict) else []
                profiles = [
                    _StoredProfile.from_disk_dict(item)
                    for item in (raw_profiles or [])
                    if isinstance(item, dict) and str(item.get("model") or "").strip()
                ]
                self._profiles = profiles
                self._active_profile_id = (
                    str(raw.get("active_profile_id")).strip()
                    if isinstance(raw, dict) and raw.get("active_profile_id")
                    else None
                )
                self._memory_profile_id = (
                    str(raw.get("memory_profile_id")).strip()
                    if isinstance(raw, dict) and raw.get("memory_profile_id")
                    else None
                )
                self._loaded_from_disk = True
                self._ensure_valid_selection()
                self._apply_to_settings()
                return
            except Exception as exc:
                logger.warning("读取 %s 失败，回退至 .env 默认配置: %s", path, exc)

        # 未存在磁盘配置时，将 .env 映射为只读回退方案（首次任意保存后写入磁盘）
        self._loaded_from_disk = False
        self._profiles = [self._build_env_fallback_profile()]
        self._active_profile_id = ENV_DEFAULT_PROFILE_ID
        self._memory_profile_id = None
        self._apply_to_settings()

    def _build_env_fallback_profile(self) -> _StoredProfile:
        provider = (self._env_snapshot["llm_provider"] or "openai").strip().lower()
        model = (self._env_snapshot["llm_model"] or "gpt-4o-mini").strip()
        raw_base = (self._env_snapshot["llm_base_url"] or "").strip()
        resolved_base = raw_base or resolve_effective_base_url(provider, "")
        preset_label = next((p.label for p in LLM_PROVIDER_PRESETS if p.provider == provider), provider)
        return _StoredProfile(
            profile_id=ENV_DEFAULT_PROFILE_ID,
            name=f"默认配置（{preset_label}）",
            provider=provider,
            model=model,
            base_url=resolved_base,
            api_key=self._env_snapshot["llm_api_key"],
            note="来自 backend/.env 初始配置",
            updated_at=None,
            is_env_fallback=True,
        )

    def _ensure_valid_selection(self) -> None:
        ids = {p.profile_id for p in self._profiles}
        if not self._profiles:
            self._active_profile_id = None
            self._memory_profile_id = None
            return
        if self._active_profile_id not in ids:
            self._active_profile_id = self._profiles[0].profile_id
        if self._memory_profile_id and self._memory_profile_id not in ids:
            self._memory_profile_id = None

    def _save_to_disk(self) -> None:
        self._paths.ensure_dirs()
        # 持久化时将所有方案转为正式磁盘方案
        for p in self._profiles:
            p.is_env_fallback = False
        payload = {
            "version": 1,
            "active_profile_id": self._active_profile_id,
            "memory_profile_id": self._memory_profile_id,
            "profiles": [p.to_disk_dict() for p in self._profiles],
        }
        target = self.config_path
        tmp_path = target.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, target)
        self._loaded_from_disk = True

    def _find_profile(self, profile_id: Optional[str]) -> Optional[_StoredProfile]:
        if not profile_id:
            return None
        for p in self._profiles:
            if p.profile_id == profile_id:
                return p
        return None

    def resolve_provider_credentials(self, provider: str) -> tuple[str, str]:
        """按提供商标识查找可用的 (api_key, base_url)，优先当前激活方案，其次已保存的同提供商方案。"""
        target = (provider or "").strip().lower()
        if not target:
            return "", ""

        active = self._find_profile(self._active_profile_id)
        if active is not None and active.api_key.strip():
            if active.provider == target or target in (active.base_url or "").lower():
                return active.api_key.strip(), active.base_url.strip()

        for prof in self._profiles:
            if not prof.api_key.strip():
                continue
            if prof.provider == target or target in (prof.base_url or "").lower():
                return prof.api_key.strip(), prof.base_url.strip()
        return "", ""

    def _apply_to_settings(self) -> None:
        """将当前激活方案实时同步回全局 AppSettings 并通知清空模型实例缓存。"""
        active = self._find_profile(self._active_profile_id)
        if active is not None:
            self._settings.llm_provider = active.provider
            self._settings.llm_model = active.model
            self._settings.llm_api_key = active.api_key
            self._settings.llm_base_url = active.base_url
        else:
            self._settings.llm_provider = self._env_snapshot["llm_provider"]
            self._settings.llm_model = self._env_snapshot["llm_model"]
            self._settings.llm_api_key = self._env_snapshot["llm_api_key"]
            self._settings.llm_base_url = self._env_snapshot["llm_base_url"]

        mem = self._find_profile(self._memory_profile_id)
        if mem is not None:
            self._settings.memory_llm_provider = mem.provider
            self._settings.memory_llm_model = mem.model
            self._settings.memory_llm_api_key = mem.api_key
            self._settings.memory_llm_base_url = mem.base_url
        else:
            # 跟随主模型时，清空记忆模型覆盖项（若尚未写盘则保留 .env 原本的独立记忆模型设置）
            if self._loaded_from_disk:
                self._settings.memory_llm_provider = ""
                self._settings.memory_llm_model = ""
                self._settings.memory_llm_api_key = ""
                self._settings.memory_llm_base_url = ""
            else:
                self._settings.memory_llm_provider = self._env_snapshot["memory_llm_provider"]
                self._settings.memory_llm_model = self._env_snapshot["memory_llm_model"]
                self._settings.memory_llm_api_key = self._env_snapshot["memory_llm_api_key"]
                self._settings.memory_llm_base_url = self._env_snapshot["memory_llm_base_url"]

        if self._on_change is not None:
            self._on_change()

    # ---------- 脱敏视图 ----------

    def _to_dto(self, p: _StoredProfile) -> LLMProfileDTO:
        return LLMProfileDTO(
            profile_id=p.profile_id,
            name=p.name,
            provider=p.provider,
            model=p.model,
            base_url=p.base_url,
            api_key_masked=mask_api_key(p.api_key),
            has_api_key=bool(p.api_key.strip()),
            is_active=(p.profile_id == self._active_profile_id),
            is_memory_active=(p.profile_id == self._memory_profile_id),
            is_env_fallback=p.is_env_fallback,
            note=p.note,
            updated_at=p.updated_at,
        )

    def get_config(self) -> LLMConfigResponse:
        active = self._find_profile(self._active_profile_id)
        active_provider = active.provider if active else self._settings.llm_provider
        active_model = active.model if active else self._settings.llm_model
        active_base = (
            resolve_effective_base_url(active.provider, active.base_url)
            if active
            else resolve_effective_base_url(self._settings.llm_provider, self._settings.llm_base_url)
        )
        active_has_key = bool((active.api_key if active else self._settings.llm_api_key).strip())

        return LLMConfigResponse(
            active_profile_id=self._active_profile_id,
            memory_profile_id=self._memory_profile_id,
            active_profile_name=active.name if active else "环境默认配置",
            active_provider=active_provider,
            active_model=active_model,
            active_base_url=active_base,
            active_has_api_key=active_has_key,
            profiles=[self._to_dto(p) for p in self._profiles],
            presets=list(LLM_PROVIDER_PRESETS),
            config_path=str(self.config_path),
        )

    # ---------- 方案 CRUD 与热切换 ----------

    def create_profile(self, req: LLMProfileUpsertRequest) -> LLMConfigResponse:
        provider = req.provider.strip().lower()
        model = req.model.strip()
        if not model:
            raise ValueError("模型名称不能为空")
        base_url = validate_base_url(req.base_url)
        api_key = "" if req.clear_api_key else (req.api_key or "").strip()

        # 校验基本配置合法性（不立即触发网络请求）
        build_openai_compatible_chat_model(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            streaming=True,
        )

        profile = _StoredProfile(
            profile_id=f"prof_{uuid4().hex[:8]}",
            name=req.name.strip(),
            provider=provider,
            model=model,
            base_url=base_url or resolve_effective_base_url(provider, ""),
            api_key=api_key,
            note=req.note.strip(),
            updated_at=datetime.now(timezone.utc),
            is_env_fallback=False,
        )
        self._profiles.append(profile)
        if req.activate or not self._active_profile_id:
            self._active_profile_id = profile.profile_id

        self._ensure_valid_selection()
        self._save_to_disk()
        self._apply_to_settings()
        logger.info(
            "Created LLM profile id=%s name=%s provider=%s model=%s active=%s",
            profile.profile_id,
            profile.name,
            profile.provider,
            profile.model,
            profile.profile_id == self._active_profile_id,
        )
        return self.get_config()

    def update_profile(self, profile_id: str, req: LLMProfileUpsertRequest) -> LLMConfigResponse:
        existing = self._find_profile(profile_id)
        if existing is None:
            raise KeyError(f"未找到模型方案：{profile_id}")

        provider = req.provider.strip().lower()
        model = req.model.strip()
        if not model:
            raise ValueError("模型名称不能为空")
        base_url = validate_base_url(req.base_url)

        if req.clear_api_key:
            next_key = ""
        elif req.api_key is not None and req.api_key.strip():
            next_key = req.api_key.strip()
        else:
            # 编辑时不填 API Key 自动保留原密钥，避免误清空
            next_key = existing.api_key

        build_openai_compatible_chat_model(
            provider=provider,
            model=model,
            api_key=next_key,
            base_url=base_url,
            streaming=True,
        )

        existing.name = req.name.strip()
        existing.provider = provider
        existing.model = model
        existing.base_url = base_url or resolve_effective_base_url(provider, "")
        existing.api_key = next_key
        existing.note = req.note.strip()
        existing.updated_at = datetime.now(timezone.utc)
        existing.is_env_fallback = False

        if req.activate:
            self._active_profile_id = existing.profile_id

        self._ensure_valid_selection()
        self._save_to_disk()
        self._apply_to_settings()
        logger.info(
            "Updated LLM profile id=%s name=%s provider=%s model=%s",
            existing.profile_id,
            existing.name,
            existing.provider,
            existing.model,
        )
        return self.get_config()

    def delete_profile(self, profile_id: str) -> LLMConfigResponse:
        existing = self._find_profile(profile_id)
        if existing is None:
            raise KeyError(f"未找到模型方案：{profile_id}")

        self._profiles = [p for p in self._profiles if p.profile_id != profile_id]
        if self._active_profile_id == profile_id:
            self._active_profile_id = self._profiles[0].profile_id if self._profiles else None
        if self._memory_profile_id == profile_id:
            self._memory_profile_id = None

        self._ensure_valid_selection()
        self._save_to_disk()
        self._apply_to_settings()
        logger.info("Deleted LLM profile id=%s", profile_id)
        return self.get_config()

    def set_active_profile(self, profile_id: str) -> LLMConfigResponse:
        target = self._find_profile(profile_id)
        if target is None:
            raise KeyError(f"未找到模型方案：{profile_id}")
        self._active_profile_id = target.profile_id
        self._save_to_disk()
        self._apply_to_settings()
        logger.info(
            "Switched active LLM profile -> id=%s name=%s model=%s",
            target.profile_id,
            target.name,
            target.model,
        )
        return self.get_config()

    def set_memory_profile(self, profile_id: Optional[str]) -> LLMConfigResponse:
        if profile_id:
            target = self._find_profile(profile_id)
            if target is None:
                raise KeyError(f"未找到模型方案：{profile_id}")
            self._memory_profile_id = target.profile_id
        else:
            self._memory_profile_id = None
        self._save_to_disk()
        self._apply_to_settings()
        logger.info("Switched memory LLM profile -> id=%s", self._memory_profile_id or "follow_main")
        return self.get_config()

    # ---------- 连通性测试 ----------

    async def test_connection(self, req: LLMTestRequest) -> LLMTestResponse:
        base_profile = self._find_profile(req.profile_id) if req.profile_id else None
        if req.profile_id and base_profile is None:
            raise KeyError(f"未找到模型方案：{req.profile_id}")

        provider = (
            req.provider.strip().lower()
            if (req.provider and req.provider.strip())
            else (base_profile.provider if base_profile else self._settings.llm_provider)
        )
        model = (
            req.model.strip()
            if (req.model and req.model.strip())
            else (base_profile.model if base_profile else self._settings.llm_model)
        )
        raw_base = (
            req.base_url.strip()
            if req.base_url is not None
            else (base_profile.base_url if base_profile else self._settings.llm_base_url)
        )
        api_key = (
            req.api_key.strip()
            if (req.api_key is not None and req.api_key.strip())
            else (base_profile.api_key if base_profile else self._settings.llm_api_key)
        )

        try:
            resolved_base = resolve_effective_base_url(provider, raw_base)
            chat_model = self._probe_model_factory(
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=resolved_base,
                streaming=False,
                temperature=0.0,
                timeout=20.0,
                max_tokens=16,
            )
        except ValueError as exc:
            return LLMTestResponse(
                ok=False,
                latency_ms=0,
                provider=provider,
                model=model,
                base_url=raw_base,
                error=str(exc),
            )

        t0 = time.perf_counter()
        try:
            resp = await chat_model.ainvoke([HumanMessage(content="Reply with OK")])
            latency_ms = int((time.perf_counter() - t0) * 1000)
            content = resp.content if isinstance(resp.content, str) else str(resp.content)
            return LLMTestResponse(
                ok=True,
                latency_ms=latency_ms,
                provider=provider,
                model=model,
                base_url=resolved_base,
                reply_preview=content.strip()[:120] or "OK",
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            err_msg = self._format_probe_error(exc)
            return LLMTestResponse(
                ok=False,
                latency_ms=latency_ms,
                provider=provider,
                model=model,
                base_url=resolved_base,
                error=err_msg,
            )

    @staticmethod
    def _format_probe_error(exc: Exception) -> str:
        raw = str(exc).strip() or exc.__class__.__name__
        low = raw.lower()
        if "401" in raw or "unauthorized" in low or "invalid_api_key" in low or "authentication" in low:
            return f"鉴权失败（API Key 无效或未开通权限）：{raw[:200]}"
        if "404" in raw or "not found" in low or "model_not_found" in low:
            return f"请求端点或模型名不存在（请检查 Base URL 与 Model 拼写）：{raw[:200]}"
        if "403" in raw or "forbidden" in low:
            return f"拒绝访问（账户余额不足或无该模型权限）：{raw[:200]}"
        if "429" in raw or "rate limit" in low or "quota" in low:
            return f"触发限流或配额不足：{raw[:200]}"
        if "timeout" in low or "timed out" in low:
            return f"连接超时（请检查网络、代理或 Base URL 是否可达）：{raw[:200]}"
        if "connection" in low or "connect" in low or "dns" in low or "getaddrinfo" in low:
            return f"无法连接至请求端点（请检查域名/端口及本地服务是否启动）：{raw[:200]}"
        return f"连接测试失败：{raw[:240]}"
