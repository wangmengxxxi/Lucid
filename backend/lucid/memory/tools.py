"""Phase 3 内置记忆与大信息引用工具（供 Agent 主动按需深查、显式记录与局部读取 Artifact）。"""

from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from lucid.schemas import FactCardinality, FactCategory, FactSource


class _QueryFactsArgs(BaseModel):
    entity: Optional[str] = Field(default=None, description="按主体名筛选，如 '老王'、'Lucid'")
    category: Optional[str] = Field(
        default=None, description="按分类筛选：contact / project / preference / rule / asset / other"
    )
    keyword: Optional[str] = Field(default=None, description="按关键词模糊搜索")


class _SearchMemoriesArgs(BaseModel):
    query: str = Field(..., min_length=1, description="要检索的问题或关键词")
    entity: Optional[str] = Field(default=None, description="可选主体过滤")
    days_back: Optional[int] = Field(default=None, ge=1, le=3650, description="可选：限定最近多少天内的历史记忆")
    include_outdated: bool = Field(default=False, description="是否包含已解决或过时的历史情景")
    limit: int = Field(default=5, ge=1, le=15, description="最多返回条数")


class _UpsertFactArgs(BaseModel):
    entity: str = Field(..., min_length=1, description="事实主体名，如 '老王' 或 'Lucid'")
    key: str = Field(..., min_length=1, description="属性键名，如 'email'、'birthday'、'local_path'")
    value: str = Field(..., min_length=1, description="精确值（禁止写入密码/API Key等凭据）")
    category: str = Field(
        default="other", description="分类：contact / project / preference / rule / asset / other"
    )
    cardinality: str = Field(default="single", description="single（单值覆盖）或 multi（多值共存）")
    note: str = Field(default="", description="可选备注说明")
    force_override: bool = Field(
        default=False,
        description="仅当用户在本轮明确要求覆盖/替换已锁定旧记忆时才置为 true；常规记录必须保持 false，避免误覆写锁定记忆",
    )
    scope_target: str = Field(
        default="auto",
        description="记忆写入作用域：auto（默认：项目文件夹内非联系人事实写入本项目记忆，否则写入全局）/ project / global",
    )


class _DeleteFactArgs(BaseModel):
    fact_id: str = Field(..., min_length=1, description="要删除的精确事实 ID（如 fact_xxxx）")
    reason: str = Field(default="", description="删除原因")


class _ReadArtifactArgs(BaseModel):
    artifact_id: str = Field(..., min_length=1, description="归档大引用的 ID（如 art_xxxx）")
    start_line: int = Field(default=1, ge=1, description="起始行号（从 1 开始）")
    end_line: int = Field(default=100, ge=1, description="结束行号（建议每次不超过 120 行）")


class _SearchArtifactArgs(BaseModel):
    artifact_id: str = Field(..., min_length=1, description="归档大引用的 ID（如 art_xxxx）")
    query: str = Field(..., min_length=1, description="要在大文本中定位的关键词")
    max_hits: int = Field(default=6, ge=1, le=15, description="最多返回命中片段数")


def create_memory_tools(memory_service: Any) -> list[BaseTool]:
    """创建 6 个记忆与大引用内置工具，由主 Agent 主动按需调用。"""

    async def _query_facts(
        entity: Optional[str] = None,
        category: Optional[str] = None,
        keyword: Optional[str] = None,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        cat_enum: Optional[FactCategory] = None
        if category:
            try:
                cat_enum = FactCategory(category.strip().lower())
            except ValueError:
                return f"无效的 category `{category}`，可选值：contact / project / preference / rule / asset / other。"

        configurable = (config or {}).get("configurable", {})
        session_scope = str(configurable.get("memory_scope") or "").strip() or None
        scopes = (
            [session_scope, "global"]
            if (session_scope and session_scope != "global")
            else (["global"] if session_scope == "global" else None)
        )

        facts = await memory_service.list_facts(
            scopes=scopes, entity=entity, category=cat_enum, keyword=keyword, limit=20
        )
        conflicts = await memory_service.list_conflicts(entity=entity, scopes=scopes)
        if not facts and not conflicts:
            return "未在精确事实库中找到匹配记录。"

        lines: list[str] = []
        if facts:
            lines.append(f"共找到 {len(facts)} 条生效精确事实：")
            for f in facts:
                lock = " [已锁定]" if f.locked else ""
                proj = " [项目记忆]" if f.scope != "global" else ""
                lines.append(f"- ({f.fact_id}) [{f.category.value}] {f.entity}.{f.key} = {f.value} (v{f.version}){proj}{lock}")
        if conflicts:
            lines.append(f"\n⚠️ 检测到 {len(conflicts)} 条待确认冲突提案：")
            for c in conflicts[:5]:
                old_val = c.existing.value if c.existing else "无"
                lines.append(
                    f"- 提案 {c.proposal.fact_id}: {c.proposal.entity}.{c.proposal.key} "
                    f"旧值「{old_val}」 vs 提案「{c.proposal.value}」（执行关键动作前请向用户确认）"
                )
        return "\n".join(lines)

    async def _search_memories(
        query: str,
        entity: Optional[str] = None,
        days_back: Optional[int] = None,
        include_outdated: bool = False,
        limit: int = 5,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        date_from: Optional[datetime] = None
        if days_back is not None:
            from datetime import timedelta

            date_from = datetime.now(timezone.utc) - timedelta(days=days_back)

        configurable = (config or {}).get("configurable", {})
        session_scope = str(configurable.get("memory_scope") or "").strip() or None

        result = await memory_service.search_memories(
            query=query,
            scope=session_scope,
            entity=entity,
            date_from=date_from,
            include_outdated=include_outdated,
            limit=limit,
        )
        if not result.facts and not result.episodes:
            return f"未检索到与「{query}」相关的长期记忆。"

        lines = [f"检索模式：{result.retrieval_mode}"]
        if result.facts:
            lines.append("【相关精确事实】")
            for sf in result.facts:
                f = sf.fact
                warn = f" ⚠️ 存在冲突提案「{sf.conflict_proposal.value}」" if sf.conflict_proposal else ""
                lines.append(f"- ({f.fact_id}) {f.entity}.{f.key} = {f.value} (score={sf.score:.2f}){warn}")
        if result.episodes:
            lines.append("【相关历史情景记忆】")
            for se in result.episodes:
                ep = se.episode
                dt = ep.event_time.strftime("%Y-%m-%d")
                lines.append(f"- ({ep.episode_id}) [{dt}][{ep.status.value}] {ep.title}：{ep.summary} (score={se.score:.2f})")
        return "\n".join(lines)

    async def _upsert_fact(
        entity: str,
        key: str,
        value: str,
        category: str = "other",
        cardinality: str = "single",
        note: str = "",
        force_override: bool = False,
        scope_target: str = "auto",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        try:
            cat_enum = FactCategory(category.strip().lower())
        except ValueError:
            cat_enum = FactCategory.OTHER
        card_enum = FactCardinality.MULTI if cardinality.strip().lower() == "multi" else FactCardinality.SINGLE

        configurable = (config or {}).get("configurable", {})
        session_id = configurable.get("thread_id")
        run_id = configurable.get("run_id")
        session_scope = str(configurable.get("memory_scope") or "global").strip() or "global"
        st = (scope_target or "auto").strip().lower()
        if st == "global":
            resolved_scope = "global"
        elif st == "project":
            resolved_scope = session_scope
        else:
            # auto：项目文件夹对话中，除联系人外默认记入当前项目专属记忆；普通会话记入全局
            resolved_scope = (
                session_scope
                if (session_scope != "global" and cat_enum != FactCategory.CONTACT)
                else "global"
            )

        try:
            res = await memory_service.upsert_fact(
                entity=entity,
                key=key,
                value=value,
                category=cat_enum,
                scope=resolved_scope,
                cardinality=card_enum,
                source=FactSource.USER_EXPLICIT,
                note=note,
                source_session_id=session_id,
                source_run_id=run_id,
                force_override=force_override,
            )
        except ValueError as exc:
            return f"写入失败：{exc}"

        scope_label = "项目记忆" if resolved_scope != "global" else "全局记忆"
        if res.action == "conflict_pending":
            old_val = res.previous_fact.value if res.previous_fact else "未知"
            return (
                f"已挂起待审核冲突提案（{res.fact.fact_id}）：{entity}.{key} 当前锁定值为「{old_val}」，"
                f"新值「{value}」需用户在记忆面板或明确确认后生效。"
            )
        return (
            f"{res.message}（{scope_label} · {res.fact.fact_id}）"
            f"{res.fact.entity}.{res.fact.key} = {res.fact.value}（v{res.fact.version}）"
        )

    async def _delete_fact(fact_id: str, reason: str = "") -> str:
        ok = await memory_service.delete_fact(fact_id.strip(), actor="agent", reason=reason or "用户指令删除")
        if not ok:
            return f"未找到可删除的精确事实 `{fact_id}`。"
        return f"已软删除精确事实 `{fact_id}`（修订记录已留痕）。"

    async def _read_artifact(artifact_id: str, start_line: int = 1, end_line: int = 100) -> str:
        res = await memory_service.read_artifact_lines(
            artifact_id.strip(), start_line=start_line, end_line=end_line
        )
        if res is None:
            return f"未找到名为 `{artifact_id}` 的归档大引用。"
        return (
            f"===== Artifact {res.meta.artifact_id}（第 {res.start_line}~{res.end_line} 行 / 共 {res.total_lines} 行）=====\n"
            f"{res.content}"
        )

    async def _search_artifact(artifact_id: str, query: str, max_hits: int = 6) -> str:
        res = await memory_service.search_artifact_content(
            artifact_id.strip(), query=query, max_hits=max_hits
        )
        if res is None:
            return f"未找到名为 `{artifact_id}` 的归档大引用。"
        if not res.hits:
            return f"在 `{artifact_id}` 中未找到包含「{query}」的行。"
        blocks = [f"在 `{artifact_id}` 中共命中 {res.total_hits} 处「{query}」（展示前 {len(res.hits)} 处）："]
        for hit in res.hits:
            blocks.append(f"--- 第 {hit.line_number} 行附近 ---\n{hit.snippet}")
        return "\n\n".join(blocks)

    return [
        StructuredTool.from_function(
            coroutine=_query_facts,
            name="query_facts",
            description="精准查询长期精确事实库（联系人邮箱/生日、本地仓库路径、偏好与规则）。",
            args_schema=_QueryFactsArgs,
        ),
        StructuredTool.from_function(
            coroutine=_search_memories,
            name="search_memories",
            description="按关键词、实体或时间范围深度检索长期记忆（精确事实 + 历史情景结论）。",
            args_schema=_SearchMemoriesArgs,
        ),
        StructuredTool.from_function(
            coroutine=_upsert_fact,
            name="upsert_fact",
            description="当用户明确要求记住、修改或更新某个联系人、仓库路径或偏好事实时调用。",
            args_schema=_UpsertFactArgs,
        ),
        StructuredTool.from_function(
            coroutine=_delete_fact,
            name="delete_fact",
            description="当用户明确要求忘掉或删除某条精确事实时调用（软删除留痕）。",
            args_schema=_DeleteFactArgs,
        ),
        StructuredTool.from_function(
            coroutine=_read_artifact,
            name="read_artifact",
            description="按行号区间局部读取被归档的大输出引用（artifact_id），避免全量加载撑爆上下文。",
            args_schema=_ReadArtifactArgs,
        ),
        StructuredTool.from_function(
            coroutine=_search_artifact,
            name="search_artifact",
            description="在归档的大输出引用（artifact_id）中按关键词精准定位相关行与上下文片段。",
            args_schema=_SearchArtifactArgs,
        ),
    ]
