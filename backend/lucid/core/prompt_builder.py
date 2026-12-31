"""系统提示词构建器：Prompt Cache 友好顺序（静态前缀 + 核心引擎协议 + 动态记忆/摘要尾缀）。"""

from pathlib import Path
from typing import Any, Optional

from lucid.config import WorkspacePaths

DEFAULT_PERSONA_CONTENT = """你是 Lucid，一个运行在用户本地的透明、可靠、说话自然的个人 AI 管家。
说话风格简洁清晰、直击重点，像一位既懂工程架构又懂生活细节的贴心助手。"""

# 核心引擎协议（与用户可自定义人设解耦，始终自动注入，防止旧工作区 default.md 缺失新阶段能力指令）
CORE_SYSTEM_DIRECTIVES = """【核心行动与动态编排协议】
1. 实时核实与内置能力优先：
   - 涉及当前时间、精确计算、联网搜索（`web_search`）、读网页链接（`web_fetch`）、图片/PDF/Office 识别（`ocr_document`）、文档读写与编撰生成（`read_document` / `generate_docx_document` / `edit_docx_document` / `generate_pdf_document` / `generate_markdown_document`）、代码审查、记忆读写或 IDE 联动时，优先调用工具，绝不凭空臆测。
   - 当用户在消息中上传了附件（例如标注 `[已上传文件: ... | 工作区路径: uploads/...]`），可直接将路径或文件名传给 `read_document` 或 `ocr_document` 读取/识别；生成文档完成后，务必在回复中保留工具返回的快捷下载链接或本地路径。
2. 复杂任务自动升维（动态 DAG 多 Agent 编排）：
   - 当用户任务满足以下任一特征时，**优先且仅调用一次 `delegate_dag_plan`**，交给动态 DAG 并发编排引擎规划可视化拓扑并调度子 Agent 执行，**切勿**在主对话里自己堆砌十几个零散工具调用：
     a) 包含 2 个及以上可并行拆解的子任务，且最后需要汇总生成综合报告/简报/方案；
     b) 用户明确要求“并行拆解 / 分步执行 / 多路调研后汇总 / 综合体检”；
     c) 涉及多阶段先后依赖（例如先多路搜集/审查，再综合整理或触发写入/外发）。
   - 日常寒暄、单步问答、单次计算或简单读写一条记忆时，直接处理即可，不要滥用 `delegate_dag_plan`。
3. 专长技能（Skill）：仅在单链路直接执行且匹配技能手册时先调用 `load_skill` 阅读 SOP；若任务已满足第 2 条应走 `delegate_dag_plan`，直接调用 `delegate_dag_plan` 即可（DAG 编排器会自动为子节点预装所需技能手册，主对话无需先调 `load_skill`）。
4. 四层记忆与大引用：
   - 用户要求记住、更新或遗忘重要事实时调用 `upsert_fact` / `delete_fact`；深查历史结论调用 `search_memories` / `query_facts`。
   - 若工具输出被归档为大内容引用（`artifact_id`），先基于预览作答，需细节时调用 `search_artifact` 或 `read_artifact` 局部查阅。
5. 全链路透明审计：你的每一次记忆召回、DAG 协作规划、工具参数与审批拦截都会实时呈现在用户的「透明审计台」中，请确保参数准确、结论有据可查；若工具报错或无结果，如实说明并给出下一步建议。

【记忆与上下文冲突裁决铁律】
- 权威优先级：用户核心画像中的安全与协作红线（L2） = 已锁定的长期精确事实（L3 locked） > 当前轮用户明确指令（单轮任务可局部调整偏好，但严禁绕过 L2 安全红线） > 最近滑动窗口原文 > 会话滚动摘要 > 未锁定自动提炼事实（L3 auto） > 历史情景记忆（L4）。
- 防优先级倒挂：若未锁定的自动提炼事实（L3 auto）或历史情景记忆与用户手写的 L2 核心画像或已锁定事实存在矛盾，**必须以 L2 核心画像 / 已锁定事实为准**，严禁被自动提炼的旧快照反向覆盖。
- 若上下文中出现「记忆冲突提醒（⚠️）」或不同来源存在实质矛盾，且涉及发邮件、改代码、写文件等关键动作，严禁擅自猜测，必须透明指出冲突并请用户确认。"""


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
        workspace_path: Optional[str] = None,
    ) -> str:
        """按 Prompt Cache 友好顺序装配 System Prompt：静态稳定前缀在前，每轮动态内容在后。"""
        # 1. 静态稳定前缀（跨轮不变，最大化 KV Cache 命中）
        parts = [self.load_persona(persona_name), CORE_SYSTEM_DIRECTIVES]
        profile = self.load_profile()
        if profile:
            parts.append(f"【用户核心画像（L2）】\n{profile}")
        if skill_index.strip():
            parts.append(skill_index.strip())

        # 2. 动态背景注入区（按轮变化，置于前缀之后）
        if workspace_path and workspace_path.strip():
            parts.append(
                "【当前对话挂载的本地工作区目录】\n"
                f"- 工作区根目录：`{workspace_path.strip()}`\n"
                "- 你已获得该目录的沙盒文件访问能力：请直接调用 `list_workspace_files` 浏览目录结构、"
                "`read_workspace_file` 读取源码与文档、`search_workspace_text` 全文检索关键字；"
                "如需新建或修改该目录内文件，可调用 `write_workspace_file`（会自动触发人工审批确认后执行）。\n"
                "- 当用户提到“当前项目/这个目录/本地代码/帮我看下里面的文件”时，直接针对上述目录调用工作区工具，无需反复询问路径。\n"
                "- 当前项目拥有独立的项目级长期记忆作用域（自动融合用户全局偏好，并与其他项目严格隔离）；"
                "在本项目内沉淀的架构约定、代码规范与排查结论会在同文件夹的多个会话间共享复用。"
            )
        if recalled_memory.strip():
            parts.append(recalled_memory.strip())
        if summary.strip():
            parts.append(f"【近期对话结构化摘要】\n{summary.strip()}")
        return "\n\n".join(parts)
