"""前置轻量自动召回引擎（意图门控 + 实体快查 + 混合检索 + 冲突警示注入）。"""

import re
from typing import Iterable, Optional

from lucid.schemas import (
    ConflictItem,
    FactStatus,
    MemoryRecallBundle,
    MemoryRecallItem,
    ScoredEpisode,
    ScoredFact,
)

from .embedding import EmbeddingClient
from .memory_store import MemoryStore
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
        "ok",
        "okay",
        "收到",
        "明白",
        "明白了",
        "了解",
        "谢谢",
        "多谢",
        "感谢",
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
        pgvec = bool(getattr(self._store, "pgvector_enabled", False))
        pgtrgm = bool(getattr(self._store, "pg_trgm_enabled", False))
        if self._embedding.enabled and pgvec:
            return "hybrid_pgvector_trgm" if pgtrgm else "hybrid_pgvector"
        if self._embedding.enabled:
            return "hybrid_memory_vector"
        return "lexical_pg_trgm" if pgtrgm else "lexical_2gram"

    async def recall_for_query(
        self,
        query: str,
        *,
        scope: Optional[str] = None,
        recent_recall_ids: Iterable[str] = (),
        force_trigger: bool = False,
    ) -> MemoryRecallBundle:
        """执行单轮前置记忆召回：门控过滤 → 实体/事实快查 → 混合情景召回 → 冲突提醒拼装。"""
        raw_query = query.strip()
        if not raw_query:
            return MemoryRecallBundle(triggered=False, skip_reason="empty_query", retrieval_mode=self.retrieval_mode)

        normalized_small = _PUNCT_STRIP_RE.sub("", raw_query.lower())
        if not force_trigger and normalized_small in _SMALL_TALK_EXACT:
            return MemoryRecallBundle(triggered=False, skip_reason="small_talk", retrieval_mode=self.retrieval_mode)

        # 快速检查是否命中已知精确事实实体
        active_entities = await self._store.list_active_entities(scope=scope)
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

        # 查出所有未裁决冲突，便于在命中对应实体时注入高危冲突警示
        conflicts = await self._store.list_conflicts()
        conflict_by_existing_id: dict[str, ConflictItem] = {}
        for item in conflicts:
            if item.existing is not None:
                conflict_by_existing_id[item.existing.fact_id] = item

        # 1. 检索 L3 精确事实（实体精准命中 + 置顶关键事实 + 词法高分事实）
        all_active_facts = await self._store.list_facts(scope=scope, status=FactStatus.ACTIVE, limit=200)
        scored_facts: list[ScoredFact] = []
        seen_fact_ids: set[str] = set()
        matched_ent_lower = {e.lower() for e in matched_entities}

        for fact in all_active_facts:
            conflict_item = conflict_by_existing_id.get(fact.fact_id)
            proposal = conflict_item.proposal if conflict_item else None

            if fact.entity.lower() in matched_ent_lower:
                score = 0.96 if fact.pinned else 0.92
                scored_facts.append(
                    ScoredFact(
                        fact=fact,
                        score=score,
                        reason=f"实体精准命中：{fact.entity}",
                        conflict_proposal=proposal,
                    )
                )
                seen_fact_ids.add(fact.fact_id)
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
                        score=min(0.90, round(lex + (0.08 if fact.pinned else 0.0), 4)),
                        reason="关键词匹配精确事实",
                        conflict_proposal=proposal,
                    )
                )
                seen_fact_ids.add(fact.fact_id)

        # 去重：同一 (scope, category, entity, key) 单值只保留最高版本，多值可并存
        scored_facts.sort(key=lambda s: (s.score, s.fact.pinned, s.fact.version), reverse=True)
        fact_limit = max(2, self._top_k)
        chosen_facts = scored_facts[:fact_limit]

        # 2. 检索 L4 情景历史记忆（支持相对时间线索与可选 pgvector 混合检索）
        time_hint = detect_time_range_hint(raw_query)
        date_from = time_hint[0] if time_hint else None
        date_to = time_hint[1] if time_hint else None
        query_embedding = await self._embedding.embed_text(raw_query) if self._embedding.enabled else None

        raw_episodes = await self._store.search_episodes(
            query=raw_query,
            scope=scope,
            date_from=date_from,
            date_to=date_to,
            limit=self._top_k + 3,
            query_embedding=query_embedding,
        )
        # 若带时间过滤没搜到，且有回溯意图，则放宽时间范围重试一次
        if not raw_episodes and time_hint is not None:
            raw_episodes = await self._store.search_episodes(
                query=raw_query,
                scope=scope,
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
            has_conf = sf.conflict_proposal is not None
            hint: Optional[str] = None
            if sf.conflict_proposal is not None:
                prop = sf.conflict_proposal
                hint = (
                    f"{f.entity}.{f.key} 当前生效值为「{f.value}」（{f.source.value}），"
                    f"但存在待审核冲突提案「{prop.value}」（proposal_id={prop.fact_id}）"
                )
                conflict_warnings.append(hint)
            recall_items.append(
                MemoryRecallItem(
                    memory_id=f.fact_id,
                    source="fact",
                    snippet=f"[{f.category.value}] {f.entity}.{f.key} = {f.value}",
                    score=sf.score,
                    entity=f.entity,
                    has_conflict=has_conf,
                    conflict_hint=hint,
                )
            )

        for se in chosen_episodes:
            ep = se.episode
            date_str = ep.event_time.strftime("%Y-%m-%d")
            recall_items.append(
                MemoryRecallItem(
                    memory_id=ep.episode_id,
                    source="episode",
                    snippet=f"[{date_str}] {ep.title}：{ep.summary[:120]}",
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
                lock_tag = " [已锁定]" if f.locked else ""
                lines.append(f"- ({f.fact_id}) [{f.category.value}] {f.entity}.{f.key} = {f.value}{lock_tag}")
        if episodes:
            lines.append("【本轮召回的历史情景记忆（L4 Episodes，附发生时间）】")
            for se in episodes:
                ep = se.episode
                date_str = ep.event_time.strftime("%Y-%m-%d")
                status_tag = "" if ep.status.value == "active" else f" [{ep.status.value}]"
                lines.append(f"- ({ep.episode_id}) [{date_str}]{status_tag} {ep.title}：{ep.summary}")
        if conflict_warnings:
            lines.append("【记忆冲突提醒（执行关键动作前务必先向用户确认，严禁盲猜）】")
            for warning in conflict_warnings:
                lines.append(f"- ⚠️ {warning}")
        return "\n".join(lines)
