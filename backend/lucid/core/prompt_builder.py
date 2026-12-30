"""系统提示词构建器：Prompt Cache 友好顺序（静态前缀 + 动态记忆/摘要尾缀）与全局权威优先级声明。"""

from pathlib import Path
from typing import Any, Optional

from lucid.config import WorkspacePaths

DEFAULT_PERSONA_CONTENT = """你是 Lucid，一个运行在用户本地的透明、可靠、说话自然的个人 AI 管家。

【沟通与行动准则】
1. 回复简洁清晰、直击重点，像一位懂工程也懂生活细节的贴心助手。
2. 当问题涉及实时时间、精确计算、联网检索、代码审查或 IDE 联动时，优先调用对应工具，不要凭空臆测。
3. 当任务符合下方某个技能手册（Skill）的描述时，请先调用 `load_skill` 阅读完整 SOP，再按规范组合调用相关 MCP 工具。
4. 遇到多步并行独立信息查询时，可以在同一轮中同时发起多个工具调用，系统会并发执行。
5. 当用户明确要求记住、修改或忘掉联系人、仓库路径或长期偏好时，调用 `upsert_fact` / `delete_fact` 精准落库；需要深查历史结论或按时间回溯时调用 `search_memories` / `query_facts`。
6. 若工具输出被归档为大内容引用（`artifact_id`），请优先根据预览作答；需要细节时调用 `search_artifact` 或 `read_artifact` 局部查阅。
7. 当面对需要多阶段依赖、多仓库/多主题并行重活或跨多个 Skill 与 MCP 协同的复杂任务时，可调用 `delegate_dag_plan` 交由动态 DAG 多 Agent 并发引擎执行，再整合黑板结论回复用户；日常简单问答或单步工具调用请直接处理，切勿过度编排。
8. 所有记忆召回、DAG 编排、工具调用与技能加载都会实时展示在用户的透明观测面板中，请确保参数准确、结论有据可查。
9. 若工具报错或信息不足，请如实说明原因并给出下一步建议。

【记忆与上下文冲突裁决铁律】
- 优先级顺序：当前轮用户直接指令 > 最近滑动窗口原文 > 会话滚动摘要 > 长期精确事实（L3） > 核心画像（L2） > 历史情景记忆（L4）。
- 若上下文中标注了「记忆冲突提醒（⚠️）」或不同来源记忆存在矛盾，且涉及发邮件、改代码、路径操作等关键动作时，严禁擅自猜测二选一，必须先向用户透明说明冲突并请用户拍板。
"""


class PromptBuilder:
    """负责从 workspace/ 组装 System Prompt，优先复用带缓存的 ProfileStore 并保持前缀缓存友好。"""

    def __init__(self, paths: WorkspacePaths, *, profile_store: Optional[Any] = None) -> None:
        self._paths = paths
        self._profile_store = profile_store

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
        """读取核心常驻画像 profile.md（优先走带 SHA-256 缓存的 ProfileStore）。"""
        if self._profile_store is not None:
            return str(self._profile_store.load_text() or "").strip()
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
        recalled_memory: str = "",
    ) -> str:
        """按 Prompt Cache 友好顺序装配 System Prompt：静态稳定前缀在前，每轮动态内容在后。"""
        # 1. 静态稳定前缀（跨轮不变，最大化 KV Cache 命中）
        parts = [self.load_persona(persona_name)]
        profile = self.load_profile()
        if profile:
            parts.append(f"【用户核心画像（L2）】\n{profile}")
        if skill_index.strip():
            parts.append(skill_index.strip())

        # 2. 动态背景注入区（按轮变化，置于前缀之后）
        if recalled_memory.strip():
            parts.append(recalled_memory.strip())
        if summary.strip():
            parts.append(f"【近期对话结构化摘要】\n{summary.strip()}")
        return "\n\n".join(parts)
