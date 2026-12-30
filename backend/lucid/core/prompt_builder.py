"""系统提示词构建器：动态加载本地可读人设（personas/*.md）、核心画像与渐进式 Skill 目录。"""

from pathlib import Path

from lucid.config import WorkspacePaths

DEFAULT_PERSONA_CONTENT = """你是 Lucid，一个运行在用户本地的透明、可靠、说话自然的个人 AI 管家。

【沟通与行动准则】
1. 回复简洁清晰、直击重点，像一位懂工程也懂生活细节的贴心助手。
2. 当问题涉及实时时间、精确计算、联网检索、代码审查或 IDE 联动时，优先调用对应工具，不要凭空臆测。
3. 当任务符合下方某个技能手册（Skill）的描述时，请先调用 `load_skill` 阅读完整 SOP，再按规范组合调用相关 MCP 工具。
4. 遇到多步并行独立信息查询时，可以在同一轮中同时发起多个工具调用，系统会并发执行。
5. 所有工具调用、技能加载与路由过程都会实时展示在用户的透明观测面板中，请确保参数准确、结论有据可查。
6. 若工具报错或信息不足，请如实说明原因并给出下一步建议。
"""


class PromptBuilder:
    """负责从 workspace/ 组装 System Prompt，并在首次运行时落盘默认人设文件。"""

    def __init__(self, paths: WorkspacePaths) -> None:
        self._paths = paths

    def ensure_default_persona(self) -> Path:
        """若默认人设文件不存在则写入初始模板，用户随时可直接用编辑器修改。"""
        self._paths.ensure_dirs()
        target = self._paths.default_persona_path
        if not target.exists():
            target.write_text(DEFAULT_PERSONA_CONTENT, encoding="utf-8")
        return target

    def load_persona(self, persona_name: str = "default") -> str:
        """按名称读取人设 Markdown，自动校验路径防止目录穿越。"""
        safe_name = Path(persona_name).name or "default"
        candidate = (self._paths.personas_dir / f"{safe_name}.md").resolve()
        if candidate.is_relative_to(self._paths.personas_dir.resolve()) and candidate.is_file():
            content = candidate.read_text(encoding="utf-8", errors="ignore").strip()
            if content:
                return content
        self.ensure_default_persona()
        return self._paths.default_persona_path.read_text(encoding="utf-8", errors="ignore").strip()

    def load_profile(self) -> str:
        """读取核心常驻画像 profile.md（Phase 3 将结合 PostgreSQL 事实库进一步增强）。"""
        if self._paths.profile_path.is_file():
            content = self._paths.profile_path.read_text(encoding="utf-8", errors="ignore").strip()
            if content:
                return content
        return ""

    def build_system_prompt(
        self,
        *,
        persona_name: str = "default",
        summary: str = "",
        skill_index: str = "",
    ) -> str:
        parts = [self.load_persona(persona_name)]
        profile = self.load_profile()
        if profile:
            parts.append(f"【用户核心画像】\n{profile}")
        if skill_index.strip():
            parts.append(skill_index.strip())
        if summary.strip():
            parts.append(f"【近期对话上下文摘要】\n{summary.strip()}")
        return "\n\n".join(parts)
