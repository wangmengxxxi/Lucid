"""渐进式 Skill（SKILL.md）注册中心：轻量元数据索引、SHA-256 缓存与按需加载。"""

from collections import OrderedDict
import hashlib
from pathlib import Path
import re
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field
import yaml

from lucid.config import WorkspacePaths
from lucid.observability import RunEventRecorder
from lucid.schemas import EventType, SkillDetail, SkillMeta

MAX_SKILL_BYTES = 64 * 1024
_FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", re.DOTALL)

_DEFAULT_SKILLS: dict[str, str] = {
    "daily-code-review": """---
name: daily-code-review
description: 对本地代码仓库或 Git 变更执行结构化代码审查，并按三段式模板汇总风险。当用户要求代码审查、Code Review、检查 diff 或联动 Codex/Antigravity 看代码时使用。
triggers: ["代码审查", "code review", "codex", "diff", "审查代码", "atg"]
recommended_tools: ["codex", "antigravity", "email"]
enabled: true
---
# 每日代码审查 SOP（Lucid Skill）

## 执行步骤
1. 先确认目标仓库路径（若用户未明确说明，向用户确认具体路径）。
2. 调用 `mcp__codex__codex_review_git_diff` 或 `mcp__codex__codex_analyze_repo` 执行只读审查，严禁在未授权情况下修改源码。
3. 将审查发现按以下三段式结构整理输出：
   - **高危缺陷（必须修复）**：并发安全、空指针、注入/越权、数据丢失风险（标明文件与行号）。
   - **改进建议（建议优化）**：可读性、性能、边界校验。
   - **整体结论**：是否适合合并/提交。
4. 如用户要求跳转查看具体问题行，可调用 `mcp__antigravity__atg_open_in_ide` 定位。
5. 如用户要求邮件汇报，先调用 `mcp__email__create_email_draft` 生成草稿并明确告知用户核对，未获明确确认前禁止直接发送。
""",
    "web-research": """---
name: web-research
description: 针对技术方案、新闻或开源版本变化进行多步联网检索与交叉核验。当用户要求搜资料、调研对比、查最新版本或总结网页内容时使用。
triggers: ["搜一下", "搜索", "调研", "查资料", "对比", "最新"]
recommended_tools: ["web_search"]
enabled: true
---
# 联网深度调研 SOP（Lucid Skill）

## 执行步骤
1. 将用户问题拆解为 1~3 个精准检索词，并发调用内置 `web_search`（DeepSeek 原生联网搜索；若未启用可回退 `mcp__web_search__web_search`）获取候选来源。
2. 对最关键的 1~2 条结果调用内置 `web_fetch`（若未启用可回退 `mcp__web_search__fetch_webpage`）读取正文核实细节，避免只看标题下结论。
3. 输出结构化结论：核心答案 → 关键依据与对比 → 参考来源链接。
4. 如检索信息不足或接口不可达，如实告知缺口，禁止编造数据。
""",
}


class _LoadSkillArgs(BaseModel):
    skill_name: str = Field(..., min_length=1, description="要加载完整操作手册（SOP）的技能名称")


class SkillRegistry:
    """管理 workspace/skills/<name>/SKILL.md 的扫描、缓存、在线编辑与按需加载。"""

    def __init__(self, paths: WorkspacePaths, *, seed_defaults: bool = True, cache_size: int = 64) -> None:
        self._paths = paths
        self._seed_defaults = seed_defaults
        self._cache_size = cache_size
        self._metas: dict[str, SkillMeta] = {}
        self._paths_by_name: dict[str, Path] = {}
        self._content_cache: OrderedDict[tuple[str, str], str] = OrderedDict()

    def startup(self) -> list[SkillMeta]:
        self._paths.ensure_dirs()
        if self._seed_defaults and not any(self._paths.skills_dir.iterdir()):
            for folder, content in _DEFAULT_SKILLS.items():
                skill_dir = self._paths.skills_dir / folder
                skill_dir.mkdir(parents=True, exist_ok=True)
                (skill_dir / "SKILL.md").write_text(content.strip() + "\n", encoding="utf-8")
        return self.reload()

    def reload(self) -> list[SkillMeta]:
        """重新扫描 workspace/skills/ 目录并刷新元数据索引。"""
        root = self._paths.skills_dir.resolve()
        new_metas: dict[str, SkillMeta] = {}
        new_paths: dict[str, Path] = {}

        if root.is_dir():
            for folder in sorted(root.iterdir()):
                if not folder.is_dir() or not folder.resolve().is_relative_to(root):
                    continue
                md_file = folder / "SKILL.md"
                if not md_file.is_file():
                    md_file = folder / "README.md"
                if not md_file.is_file() or not md_file.resolve().is_relative_to(root):
                    continue

                raw_bytes = md_file.read_bytes()
                if len(raw_bytes) > MAX_SKILL_BYTES:
                    continue
                text = raw_bytes.decode("utf-8", errors="replace")
                sha = hashlib.sha256(raw_bytes).hexdigest()
                meta = self._parse_meta(folder.name, text, sha=sha, size_bytes=len(raw_bytes))
                new_metas[meta.name] = meta
                new_paths[meta.name] = md_file.resolve()
                self._cache_put(str(md_file.resolve()), sha, text)

        self._metas = new_metas
        self._paths_by_name = new_paths
        return self.list_skills()

    def list_skills(self) -> list[SkillMeta]:
        return list(self._metas.values())

    def get_skill_detail(self, name: str) -> Optional[SkillDetail]:
        path = self._paths_by_name.get(name)
        if path is None or not path.is_file():
            return None
        raw_bytes = path.read_bytes()
        if len(raw_bytes) > MAX_SKILL_BYTES:
            raise ValueError(f"技能文件超过 {MAX_SKILL_BYTES} 字节上限")
        sha = hashlib.sha256(raw_bytes).hexdigest()
        cached = self._content_cache.get((str(path), sha))
        text = cached if cached is not None else raw_bytes.decode("utf-8", errors="replace")
        self._cache_put(str(path), sha, text)
        meta = self._parse_meta(path.parent.name, text, sha=sha, size_bytes=len(raw_bytes))
        self._metas[meta.name] = meta
        return SkillDetail(**meta.model_dump(), content=text)

    def update_skill(
        self,
        name: str,
        *,
        enabled: Optional[bool] = None,
        content: Optional[str] = None,
    ) -> Optional[SkillDetail]:
        """在线修改 Skill 正文或启停状态（修改后立即落盘并刷新缓存）。"""
        detail = self.get_skill_detail(name)
        if detail is None:
            return None
        path = self._paths_by_name[name]
        new_text = content if content is not None else detail.content

        if enabled is not None:
            new_text = self._set_frontmatter_enabled(new_text, enabled)

        encoded = new_text.encode("utf-8")
        if len(encoded) > MAX_SKILL_BYTES:
            raise ValueError(f"技能正文不能超过 {MAX_SKILL_BYTES} 字节")
        path.write_bytes(encoded)
        self.reload()
        return self.get_skill_detail(name)

    def build_skill_index_prompt(self) -> str:
        """生成极简 Skill 目录索引注入 System Prompt（渐进式披露核心）。"""
        enabled_skills = [m for m in self._metas.values() if m.enabled]
        if not enabled_skills:
            return ""
        lines = [
            "【可用技能手册（渐进式加载）】",
            "当用户任务匹配下方任一技能时，请优先调用 `load_skill(skill_name)` 获取完整 SOP 规范，再按规范调用相关 MCP 工具：",
        ]
        for meta in enabled_skills:
            trigger_hint = f"（触发词：{', '.join(meta.triggers[:5])}）" if meta.triggers else ""
            lines.append(f"- `{meta.name}`: {meta.description}{trigger_hint}")
        return "\n".join(lines)

    def create_load_skill_tool(self) -> BaseTool:
        """生成供主 Agent 调用的按需技能加载元工具。"""

        async def _load_skill(skill_name: str, config: RunnableConfig) -> str:
            detail = self.get_skill_detail(skill_name.strip())
            if detail is None:
                available = ", ".join(m.name for m in self._metas.values() if m.enabled) or "无"
                return f"未找到名为 `{skill_name}` 的技能。当前可用技能：{available}"
            if not detail.enabled:
                return f"技能 `{skill_name}` 当前处于禁用状态，无法加载。"

            configurable = (config or {}).get("configurable", {})
            recorder: Optional[RunEventRecorder] = configurable.get("recorder")
            pinned_tools: Optional[set[str]] = configurable.get("pinned_tools")
            if pinned_tools is not None:
                pinned_tools.update(detail.recommended_tools)

            if recorder is not None:
                await recorder.emit(
                    event_type=EventType.SKILL_LOADED,
                    summary=f"加载技能手册 `{detail.name}`（推荐工具：{', '.join(detail.recommended_tools) or '无指定'}）",
                    payload={
                        "skill_name": detail.name,
                        "folder": detail.folder,
                        "sha256": detail.sha256[:12],
                        "size_bytes": detail.size_bytes,
                        "recommended_tools": detail.recommended_tools,
                    },
                )

            return (
                f"===== 技能手册 [{detail.name}] =====\n"
                f"{detail.content}\n"
                f"===== 请严格按上述 SOP 执行 ====="
            )

        return StructuredTool.from_function(
            coroutine=_load_skill,
            name="load_skill",
            description="按需加载指定技能的完整操作手册（SOP），仅当任务匹配技能目录中的某一项时调用。",
            args_schema=_LoadSkillArgs,
        )

    def _cache_put(self, path_str: str, sha: str, content: str) -> None:
        key = (path_str, sha)
        self._content_cache[key] = content
        self._content_cache.move_to_end(key)
        while len(self._content_cache) > self._cache_size:
            self._content_cache.popitem(last=False)

    @staticmethod
    def _parse_meta(folder: str, text: str, *, sha: str, size_bytes: int) -> SkillMeta:
        frontmatter: dict[str, Any] = {}
        match = _FRONTMATTER_RE.match(text)
        if match:
            try:
                loaded = yaml.safe_load(match.group(1))
                if isinstance(loaded, dict):
                    frontmatter = loaded
            except yaml.YAMLError:
                frontmatter = {}

        name = str(frontmatter.get("name") or folder).strip()
        description = str(frontmatter.get("description") or f"提供 {name} 相关操作规范").strip()
        raw_triggers = frontmatter.get("triggers") or []
        triggers = [str(t).strip() for t in raw_triggers if str(t).strip()] if isinstance(raw_triggers, list) else []
        raw_tools = frontmatter.get("recommended_tools") or []
        recommended_tools = (
            [str(t).strip() for t in raw_tools if str(t).strip()] if isinstance(raw_tools, list) else []
        )
        enabled = bool(frontmatter.get("enabled", True))
        return SkillMeta(
            name=name,
            description=description,
            triggers=triggers,
            recommended_tools=recommended_tools,
            enabled=enabled,
            folder=folder,
            sha256=sha,
            size_bytes=size_bytes,
        )

    @staticmethod
    def _set_frontmatter_enabled(text: str, enabled: bool) -> str:
        match = _FRONTMATTER_RE.match(text)
        if match:
            data = yaml.safe_load(match.group(1)) or {}
            if not isinstance(data, dict):
                data = {}
            data["enabled"] = enabled
            dumped = yaml.safe_dump(data, allow_unicode=True, sort_keys=False).strip()
            body = text[match.end() :]
            return f"---\n{dumped}\n---\n{body}"
        return f"---\nenabled: {'true' if enabled else 'false'}\n---\n{text}"
