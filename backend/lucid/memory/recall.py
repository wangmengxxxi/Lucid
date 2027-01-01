"""前置轻量自动召回引擎（意图门控 + 实体快查 + 混合检索 + 冲突警示注入）。"""

import re
from typing import Iterable, Optional

from lucid.schemas import (
    ConflictItem,
    FactCardinality,
    FactCategory,
    FactSource,
    FactStatus,
    MemoryRecallBundle,
    MemoryRecallItem,
    ScoredEpisode,
    ScoredFact,
)

from .embedding import EmbeddingClient
from .memory_store import L2_PROFILE_CONFLICT_REF, MemoryStore
from .tokenizer import detect_time_range_hint, lexical_match_score

# 纯寒暄 / 简短确认词集合（命中时直接跳过前置召回，避免引入上下文噪音）
_SMALL_TALK_EXACT = frozenset(
    {
        "你好",
        "您好",
        "嗨",
        "哈喽",
        "hi",
        "hello",
        "hey",
        "好的",
        "好",
        "好呀",
        "好的收到",
        "好收到",
        "好的谢谢",
        "收到谢谢",
        "ok",
        "okay",
        "收到",
        "明白",
        "明白了",
        "了解",
        "谢谢",
        "谢谢啦",
        "多谢",
        "多谢啦",
        "感谢",
        "辛苦了",
        "thanks",
        "thank you",
        "继续",
        "嗯",
        "嗯嗯",
        "行",
        "可以",
        "没问题",
        "再见",
        "拜拜",
    }
)

_TRANSFORM_ONLY_WORDS = ("翻译成", "翻成", "润色", "精简", "改写", "格式化", "转成json", "转成markdown")
_RECALL_HINT_WORDS = (
    "上次",
    "之前",
    "以前",
    "昨天",
    "前天",
    "前几天",
    "还记得",
    "回顾",
    "历史",
    "结论",
    "邮箱",
    "生日",
    "路径",
    "仓库",
    "代码审查",
    "codex",
    "邮件",
)
_PUNCT_STRIP_RE = re.compile(r"[\s！!？?。.,，~～]+")


class MemoryRecallEngine:
    """结合规则门控、实体快查与混合检索的每轮自动前置召回引擎。"""

    def __init__(
        self,
        *,
        memory_store: MemoryStore,
        embedding_client: EmbeddingClient,
        top_k: int = 5,
        min_score: float = 0.22,
    ) -> None:
        self._store = memory_store
        self._embedding = embedding_client
        self._top_k = max(1, top_k)
        self._min_score = max(0.0, min(1.0, min_score))

    @property
    def retrieval_mode(self) -> str:
        sqlite_vec = bool(getattr(self._store, "sqlite_vec_enabled", False))
        fts5 = bool(getattr(self._store, "fts5_enabled", False))
        pgvec = bool(getattr(self._store, "pgvector_enabled", False))
        pgtrgm = bool(getattr(self._store, "pg_trgm_enabled", False))
        if self._embedding.enabled and sqlite_vec:
            return "hybrid_sqlite_vec_fts5" if fts5 else "hybrid_sqlite_vec"
        if self._embedding.enabled and pgvec:
            return "hybrid_pgvector_trgm" if pgtrgm else "hybrid_pgvector"
        if self._embedding.enabled:
            return "hybrid_memory_vector"
        if fts5:
            return "lexical_sqlite_fts5"
        return "lexical_pg_trgm" if pgtrgm else "lexical_2gram"

    async def recall_for_query(
        self,
        query: str,
        *,
        scope: Optional[str] = None,
        include_global: bool = True,
        recent_recall_ids: Iterable[str] = (),
        force_trigger: bool = False,
    ) -> MemoryRecallBundle:
        """执行单轮前置记忆召回：门控过滤 → 实体/事实快查 → 混合情景召回 → 冲突提醒拼装。

        当传入项目作用域（非 'global'）且 include_global=True 时，自动执行「项目记忆 + 全局记忆」双层融合并隔离其他项目；
        当传入 'global' 时仅查询全局记忆；当传入 None 时不限作用域（兼容全库检索）。
        """
        raw_query = query.strip()
        if not raw_query:
            return MemoryRecallBundle(triggered=False, skip_reason="empty_query", retrieval_mode=self.retrieval_mode)

        normalized_small = _PUNCT_STRIP_RE.sub("", raw_query.lower())
        if not force_trigger and normalized_small in _SMALL_TALK_EXACT:
            return MemoryRecallBundle(triggered=False, skip_reason="small_talk", retrieval_mode=self.retrieval_mode)

        clean_scope = scope.strip() if scope and scope.strip() else None
        effective_scopes: Optional[list[str]] = None
        preferred_scope: Optional[str] = None
        if clean_scope:
            if clean_scope == "global":
                effective_scopes = ["global"]
            else:
                preferred_scope = clean_scope
                effective_scopes = [clean_scope, "global"] if include_global else [clean_scope]

        # 快速检查是否命中已知精确事实实体
        active_entities = await self._store.list_active_entities(scopes=effective_scopes)
        q_lower = raw_query.lower()
        matched_entities = [
            ent for ent in active_entities if len(ent.strip()) >= 2 and ent.strip().lower() in q_lower
        ]

        has_recall_hint = any(word in q_lower for word in _RECALL_HINT_WORDS)
        is_short_transform = (
            len(raw_query) <= 20
            and any(word in q_lower for word in _TRANSFORM_ONLY_WORDS)
            and not matched_entities
            and not has_recall_hint
        )
        if not force_trigger and is_short_transform:
            return MemoryRecallBundle(
                triggered=False, skip_reason="local_text_transform", retrieval_mode=self.retrieval_mode
            )

        # 查出当前可见作用域内未裁决冲突（支持同一原事实挂多条冲突提案，以及 L2 核心画像跨层冲突）
        conflicts = await self._store.list_conflicts(scopes=effective_scopes)
        conflicts_by_existing_id: dict[str, list[ConflictItem]] = {}
        l2_profile_conflicts: list[ConflictItem] = []
        for item in conflicts:
            if item.proposal.conflict_with == L2_PROFILE_CONFLICT_REF:
                l2_profile_conflicts.append(item)
            elif item.existing is not None:
                conflicts_by_existing_id.setdefault(item.existing.fact_id, []).append(item)

        # 1. 检索 L3 精确事实（项目作用域优先于全局，但受全局已锁定记录的权威保护；实体精准命中 + 置顶常驻规则/偏好 + 词法高分事实）
        all_active_facts = await self._store.list_facts(
            scopes=effective_scopes, status=FactStatus.ACTIVE, limit=250
        )
        locked_global_single_keys: set[tuple[str, str, str]] = (
            {
                (f.category.value, f.entity.lower(), f.key.lower())
                for f in all_active_facts
                if f.scope == "global" and f.locked and f.cardinality == FactCardinality.SINGLE
            }
            if preferred_scope
            else set()
        )
        if preferred_scope:
            all_active_facts.sort(
                key=lambda f: (
                    not (
                        f.scope == preferred_scope
                        and not f.locked
                        and f.source == FactSource.AUTO_EXTRACTED
                        and f.cardinality == FactCardinality.SINGLE
                        and (f.category.value, f.entity.lower(), f.key.lower()) in locked_global_single_keys
                    ),
                    f.scope == preferred_scope,
                    f.locked,
                    f.pinned,
                    f.updated_at,
                ),
                reverse=True,
            )
        scored_facts: list[ScoredFact] = []
        seen_single_keys: set[tuple[str, str, str]] = set()
        matched_ent_lower = {e.lower() for e in matched_entities}
        pinned_rule_count = 0
        project_fact_count = 0

        for fact in all_active_facts:
            conflict_list = conflicts_by_existing_id.get(fact.fact_id, [])
            proposals = [c.proposal for c in conflict_list]
            primary_proposal = proposals[0] if proposals else None
            is_project_fact = bool(preferred_scope and fact.scope == preferred_scope)
            scope_boost = 0.04 if is_project_fact else 0.0

            if fact.cardinality == FactCardinality.SINGLE:
                skey = (fact.category.value, fact.entity.lower(), fact.key.lower())
                if skey in seen_single_keys:
                    continue
                # 权威保护：项目内未锁定的后台自动提炼记录，不得静默压过同键已锁定的全局记录
                if (
                    is_project_fact
                    and not fact.locked
                    and fact.source == FactSource.AUTO_EXTRACTED
                    and skey in locked_global_single_keys
                ):
                    continue

            is_pinned_global_rule = fact.pinned and fact.category in (FactCategory.RULE, FactCategory.PREFERENCE)
            is_project_core_rule = is_project_fact and fact.category in (
                FactCategory.RULE,
                FactCategory.PROJECT,
                FactCategory.ASSET,
            )

            if fact.entity.lower() in matched_ent_lower:
                score = min(0.99, round((0.96 if fact.pinned else 0.92) + scope_boost, 4))
                scored_facts.append(
                    ScoredFact(
                        fact=fact,
                        score=score,
                        reason=f"{'项目' if is_project_fact else ''}实体精准命中：{fact.entity}",
                        conflict_proposal=primary_proposal,
                        conflict_proposals=proposals,
                    )
                )
                if fact.cardinality == FactCardinality.SINGLE:
                    seen_single_keys.add((fact.category.value, fact.entity.lower(), fact.key.lower()))
                if is_pinned_global_rule:
                    pinned_rule_count += 1
                continue

            if is_pinned_global_rule and pinned_rule_count < 5:
                scored_facts.append(
                    ScoredFact(
                        fact=fact,
                        score=min(0.98, round(0.88 + scope_boost, 4)),
                        reason="项目置顶规则" if is_project_fact else "置顶常驻规则/偏好",
                        conflict_proposal=primary_proposal,
                        conflict_proposals=proposals,
                    )
                )
                if fact.cardinality == FactCardinality.SINGLE:
                    seen_single_keys.add((fact.category.value, fact.entity.lower(), fact.key.lower()))
                pinned_rule_count += 1
                continue

            lex = lexical_match_score(
                raw_query,
                f"{fact.entity} {fact.key} {fact.value} {fact.category.value} {fact.note}",
                entities=(fact.entity,),
            )
            if lex >= max(self._min_score, 0.30):
                scored_facts.append(
                    ScoredFact(
                        fact=fact,
                        score=min(0.96, round(lex + (0.08 if fact.pinned else 0.0) + scope_boost, 4)),
                        reason="项目记忆匹配精确事实" if is_project_fact else "关键词匹配精确事实",
                        conflict_proposal=primary_proposal,
                        conflict_proposals=proposals,
                    )
                )
                if fact.cardinality == FactCardinality.SINGLE:
                    seen_single_keys.add((fact.category.value, fact.entity.lower(), fact.key.lower()))
                continue

            # 当前项目专属的规则/架构事实（最多 3 条）在项目会话中作为轻量项目背景注入
            if is_project_core_rule and project_fact_count < 3:
                scored_facts.append(
                    ScoredFact(
                        fact=fact,
                        score=0.78,
                        reason="当前项目专属记忆",
                        conflict_proposal=primary_proposal,
                        conflict_proposals=proposals,
                    )
                )
                if fact.cardinality == FactCardinality.SINGLE:
                    seen_single_keys.add((fact.category.value, fact.entity.lower(), fact.key.lower()))
                project_fact_count += 1

        # 排序并保留置顶常驻规则与高分召回事实，避免互相挤出 Top-K
        scored_facts.sort(
            key=lambda s: (
                s.score,
                bool(preferred_scope and s.fact.scope == preferred_scope),
                s.fact.pinned,
                s.fact.locked,
                s.fact.version,
            ),
            reverse=True,
        )
        fact_limit = max(2, self._top_k) + min(3, pinned_rule_count + project_fact_count)
        chosen_facts = scored_facts[:fact_limit]

        # 2. 检索 L4 情景历史记忆（支持相对时间线索与可选 pgvector 混合检索）
        time_hint = detect_time_range_hint(raw_query)
        date_from = time_hint[0] if time_hint else None
        date_to = time_hint[1] if time_hint else None
        query_embedding = await self._embedding.embed_text(raw_query) if self._embedding.enabled else None

        raw_episodes = await self._store.search_episodes(
            query=raw_query,
            scopes=effective_scopes,
            preferred_scope=preferred_scope,
            date_from=date_from,
            date_to=date_to,
            limit=self._top_k + 3,
            query_embedding=query_embedding,
        )
        # 若带时间过滤没搜到，且有回溯意图，则放宽时间范围重试一次
        if not raw_episodes and time_hint is not None:
            raw_episodes = await self._store.search_episodes(
                query=raw_query,
                scopes=effective_scopes,
                preferred_scope=preferred_scope,
                limit=self._top_k + 3,
                query_embedding=query_embedding,
            )

        effective_min_score = max(0.15, self._min_score - 0.05) if has_recall_hint else self._min_score
        recent_set = set(recent_recall_ids)
        chosen_episodes: list[ScoredEpisode] = []
        for item in raw_episodes:
            if item.score < effective_min_score:
                continue
            # 若上一轮刚注入过且本轮并非强命中（< 0.65），跳过减少重复刷屏
            if item.episode.episode_id in recent_set and item.score < 0.65 and not has_recall_hint:
                continue
            chosen_episodes.append(item)
            if len(chosen_episodes) >= self._top_k:
                break

        if chosen_episodes:
            await self._store.record_episode_access([e.episode.episode_id for e in chosen_episodes])

        # 3. 汇总透明引用项与冲突警示
        recall_items: list[MemoryRecallItem] = []
        conflict_warnings: list[str] = []

        for sf in chosen_facts:
            f = sf.fact
            proposals = sf.conflict_proposals or ([sf.conflict_proposal] if sf.conflict_proposal else [])
            has_conf = bool(proposals)
            hint: Optional[str] = None
            if proposals:
                per_hints: list[str] = []
                for prop in proposals[:3]:
                    item_hint = (
                        f"{f.entity}.{f.key} 当前生效值为「{f.value}」（{f.source.value}），"
                        f"但存在待审核冲突提案「{prop.value}」（proposal_id={prop.fact_id}）"
                    )
                    conflict_warnings.append(item_hint)
                    per_hints.append(item_hint)
                hint = "；".join(per_hints)
            scope_badge = "[项目记忆] " if f.scope != "global" else ""
            recall_items.append(
                MemoryRecallItem(
                    memory_id=f.fact_id,
                    source="fact",
                    snippet=f"[{f.category.value}] {scope_badge}{f.entity}.{f.key} = {f.value}",
                    score=sf.score,
                    entity=f.entity,
                    has_conflict=has_conf,
                    conflict_hint=hint,
                )
            )

        # 注入与 L2 核心画像（profile.md）存在待裁决冲突的提案提醒（以 L2 画像为准）
        for l2_conf in l2_profile_conflicts[:2]:
            prop = l2_conf.proposal
            conflict_warnings.append(
                f"L2 核心画像（profile.md）与待审核提案 {prop.entity}.{prop.key}=「{prop.value}」存在冲突"
                f"（proposal_id={prop.fact_id}），请严格以 L2 核心画像为准，必要时先向用户确认"
            )

        for se in chosen_episodes:
            ep = se.episode
            date_str = ep.event_time.strftime("%Y-%m-%d")
            scope_badge = "[项目记忆] " if ep.scope != "global" else ""
            recall_items.append(
                MemoryRecallItem(
                    memory_id=ep.episode_id,
                    source="episode",
                    snippet=f"[{date_str}] {scope_badge}{ep.title}：{ep.summary[:120]}",
                    score=se.score,
                    entity=ep.entities[0] if ep.entities else None,
                    has_conflict=False,
                )
            )

        prompt_block = self._render_prompt_block(chosen_facts, chosen_episodes, conflict_warnings)
        return MemoryRecallBundle(
            triggered=True,
            retrieval_mode=self.retrieval_mode,
            facts=chosen_facts,
            episodes=chosen_episodes,
            recall_items=recall_items,
            conflict_warnings=conflict_warnings,
            prompt_block=prompt_block,
        )

    @staticmethod
    def _render_prompt_block(
        facts: list[ScoredFact],
        episodes: list[ScoredEpisode],
        conflict_warnings: list[str],
    ) -> str:
        if not facts and not episodes and not conflict_warnings:
            return ""
        lines: list[str] = []
        if facts:
            lines.append("【本轮召回的精确事实（L3 Facts）】")
            for sf in facts:
                f = sf.fact
                tags: list[str] = []
                if f.scope != "global":
                    tags.append("项目记忆")
                if f.locked:
                    tags.append("已锁定")
                if f.pinned and f.category in (FactCategory.RULE, FactCategory.PREFERENCE):
                    tags.append("置顶常驻")
                if f.source == FactSource.AUTO_EXTRACTED and not f.locked:
                    tags.append("自动提炼·低权威")
                tag_str = f" [{' · '.join(tags)}]" if tags else ""
                lines.append(f"- ({f.fact_id}) [{f.category.value}] {f.entity}.{f.key} = {f.value}{tag_str}")
        if episodes:
            lines.append("【本轮召回的历史情景记忆（L4 Episodes，附发生时间）】")
            for se in episodes:
                ep = se.episode
                date_str = ep.event_time.strftime("%Y-%m-%d")
                scope_tag = " [项目记忆]" if ep.scope != "global" else ""
                status_tag = "" if ep.status.value == "active" else f" [{ep.status.value}]"
                lines.append(f"- ({ep.episode_id}) [{date_str}]{scope_tag}{status_tag} {ep.title}：{ep.summary}")
        if conflict_warnings:
            lines.append("【记忆冲突提醒（执行关键动作前务必先向用户确认，严禁盲猜）】")
            for warning in conflict_warnings:
                lines.append(f"- ⚠️ {warning}")
        return "\n".join(lines)
