"""L3 精确事实（Facts）、L4 情景历史记忆（Episodes）与修订历史仓储（PostgreSQL + InMemory 双实现）。

核心特性：
- 4 级权威裁决矩阵 + locked 防覆写锁 + 单值互斥部分唯一约束 + pending_review 冲突挂起与三选一裁决；
- 双时间轴（valid_from / valid_to）与 supersede 版本链，不物理丢失历史；
- 情景记忆支持 event_time、过时演进链、词法 2-gram / pg_trgm 与可选 pgvector 混合检索及优雅降级；
- 全链路写入前敏感凭据拦截 + lucid_memory_revisions 修订审计。
"""

from datetime import datetime, timezone
import logging
from typing import Any, Literal, Optional, Protocol, Sequence
from uuid import uuid4

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from lucid.observability import contains_sensitive_secret
from lucid.schemas import (
    ConflictAction,
    ConflictItem,
    EpisodeItem,
    EpisodeSourceType,
    EpisodeStatus,
    FactCardinality,
    FactCategory,
    FactItem,
    FactSource,
    FactStatus,
    FactUpsertResult,
    MemoryRevisionItem,
    ScoredEpisode,
)

from .tokenizer import (
    build_search_tokens_text,
    cosine_similarity,
    format_pgvector_literal,
    lexical_match_score,
    parse_pgvector_literal,
    recency_decay_score,
    rrf_fuse_ranks,
)

logger = logging.getLogger("lucid.memory.store")

L2_PROFILE_CONFLICT_REF = "__l2_profile__"

_SOURCE_AUTHORITY: dict[FactSource, int] = {
    FactSource.USER_MANUAL: 4,
    FactSource.USER_EXPLICIT: 3,
    FactSource.TOOL_VERIFIED: 2,
    FactSource.AUTO_EXTRACTED: 1,
}


def _validate_no_secret(*texts: str, label: str = "记忆内容") -> None:
    for text in texts:
        hit = contains_sensitive_secret(text)
        if hit is not None:
            raise ValueError(f"{label}包含敏感凭据（{hit}），已拦截持久化。")


def _decide_single_conflict(
    existing: FactItem,
    incoming_source: FactSource,
    *,
    force_override: bool = False,
) -> Literal["supersede", "conflict"]:
    """针对单值互斥事实的新旧值不一致，按 4 级权威与锁定状态做出确定性裁决。"""
    if incoming_source == FactSource.USER_MANUAL:
        return "supersede"
    if existing.locked:
        if incoming_source == FactSource.USER_EXPLICIT and force_override:
            return "supersede"
        return "conflict"

    in_rank = _SOURCE_AUTHORITY[incoming_source]
    old_rank = _SOURCE_AUTHORITY[existing.source]
    if in_rank > old_rank:
        return "supersede"
    if in_rank == old_rank and incoming_source in (FactSource.USER_EXPLICIT, FactSource.TOOL_VERIFIED):
        return "supersede"
    return "conflict"


def _normalize_scopes(
    scope: Optional[str] = None,
    scopes: Optional[Sequence[str]] = None,
) -> Optional[list[str]]:
    """归一化单/多作用域筛选条件；返回 None 表示不限作用域。"""
    if scopes is not None:
        cleaned = list(dict.fromkeys(s.strip() for s in scopes if s and s.strip()))
        return cleaned if cleaned else None
    if scope and scope.strip():
        return [scope.strip()]
    return None


def _score_episode_candidates(
    candidates: list[tuple[EpisodeItem, Optional[list[float]]]],
    *,
    query: str,
    query_embedding: Optional[list[float]] = None,
    target_entities: Sequence[str] = (),
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    include_outdated: bool = False,
    limit: int = 10,
    preferred_scope: Optional[str] = None,
) -> list[ScoredEpisode]:
    """统一情景记忆混合打分与排序（词法 + 可选向量 RRF + 实体加成 + 时间衰减 + 状态降权）。"""
    q_norm = query.strip()
    ent_set = {e.strip().lower() for e in target_entities if e and e.strip()}

    filtered: list[tuple[EpisodeItem, float, float, float]] = []
    for ep, ep_vec in candidates:
        if ep.status == EpisodeStatus.DELETED:
            continue
        if not include_outdated and ep.status in (EpisodeStatus.OUTDATED, EpisodeStatus.RESOLVED):
            # 允许显式追溯；常规检索大幅降权而非完全不可搜，交由外层分数门控过滤
            pass
        ev_time = ep.event_time
        if ev_time.tzinfo is None:
            ev_time = ev_time.replace(tzinfo=timezone.utc)
        if date_from is not None:
            df = date_from if date_from.tzinfo else date_from.replace(tzinfo=timezone.utc)
            if ev_time < df:
                continue
        if date_to is not None:
            dt = date_to if date_to.tzinfo else date_to.replace(tzinfo=timezone.utc)
            if ev_time > dt:
                continue

        if ent_set:
            ep_ents = {e.strip().lower() for e in ep.entities}
            ep_text_low = f"{ep.title} {ep.summary}".lower()
            if not (ep_ents & ent_set) and not any(e in ep_text_low for e in ent_set):
                continue

        combined_text = f"{ep.title} {ep.summary} {' '.join(ep.entities)} {' '.join(ep.tags)}"
        lex = lexical_match_score(q_norm, combined_text, entities=ep.entities) if q_norm else 0.5
        vec = cosine_similarity(query_embedding, ep_vec) if (query_embedding and ep_vec) else 0.0
        rec = recency_decay_score(ev_time)
        filtered.append((ep, lex, vec, rec))

    if not filtered:
        return []

    # 演进链多跳主题继承：若新活跃情景沿 supersedes_id 链路取代了 1 跳或多跳前的高匹配旧情景，
    # 则按 0.92^hop 衰减继承整条祖先链的最高主题相关性，保证询问早期症状时最新定型结论稳居 Top 1
    rel_by_id: dict[str, tuple[float, float]] = {ep.episode_id: (lex, vec) for ep, lex, vec, _ in filtered}
    parent_by_id: dict[str, Optional[str]] = {ep.episode_id: ep.supersedes_id for ep, _, _, _ in filtered}
    boosted_filtered: list[tuple[EpisodeItem, float, float, float]] = []
    for ep, lex, vec, rec in filtered:
        if ep.status == EpisodeStatus.ACTIVE and ep.supersedes_id:
            cur_anc = ep.supersedes_id
            visited: set[str] = {ep.episode_id}
            decay = 0.92
            hop = 0
            while cur_anc and cur_anc not in visited and hop < 10:
                visited.add(cur_anc)
                if cur_anc in rel_by_id:
                    anc_lex, anc_vec = rel_by_id[cur_anc]
                    lex = max(lex, round(anc_lex * decay, 4))
                    vec = max(vec, round(anc_vec * decay, 4))
                cur_anc = parent_by_id.get(cur_anc)
                decay *= 0.92
                hop += 1
        boosted_filtered.append((ep, lex, vec, rec))
    filtered = boosted_filtered

    # 计算词法与向量各自排名，用于 RRF 融合加权
    lex_order = sorted(
        [(idx, item[1]) for idx, item in enumerate(filtered) if item[1] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    lex_ranks = {idx: rank for rank, (idx, _) in enumerate(lex_order, start=1)}

    vec_order = sorted(
        [(idx, item[2]) for idx, item in enumerate(filtered) if item[2] > 0],
        key=lambda x: x[1],
        reverse=True,
    )
    vec_ranks = {idx: rank for rank, (idx, _) in enumerate(vec_order, start=1)}

    scored: list[ScoredEpisode] = []
    for idx, (ep, lex, vec, rec) in enumerate(filtered):
        base_rel = max(lex, vec) if q_norm else 0.5
        if q_norm and base_rel <= 0.0:
            continue

        rrf = rrf_fuse_ranks(lex_ranks.get(idx), vec_ranks.get(idx))
        fused_rel = 0.70 * base_rel + 0.30 * (rrf * base_rel)
        if lex > 0.15 and vec > 0.35:
            fused_rel = min(1.0, fused_rel + 0.10 * min(lex, vec))

        recency_weight = 0.78 + 0.22 * rec
        imp_weight = 0.88 + 0.04 * ep.importance
        status_weight = 1.0 if ep.status == EpisodeStatus.ACTIVE else (0.72 if include_outdated else 0.45)

        final_score = round(min(1.0, fused_rel * recency_weight * imp_weight * status_weight), 4)
        if preferred_scope and preferred_scope != "global" and ep.scope == preferred_scope:
            final_score = round(min(1.0, final_score + 0.05), 4)
        scored.append(
            ScoredEpisode(
                episode=ep,
                score=final_score,
                lexical_score=round(lex, 4),
                vector_score=round(vec, 4),
                recency_score=round(rec, 4),
            )
        )

    scored.sort(key=lambda item: (item.score, item.episode.event_time), reverse=True)
    return scored[: max(1, min(limit, 50))]


class MemoryStore(Protocol):
    """L3 精确事实 + L4 情景记忆 + 修订审计仓储协议。"""

    # ---------- Facts ----------

    async def upsert_fact(
        self,
        *,
        entity: str,
        key: str,
        value: str,
        category: FactCategory = FactCategory.OTHER,
        scope: str = "global",
        cardinality: FactCardinality = FactCardinality.SINGLE,
        source: FactSource = FactSource.USER_EXPLICIT,
        locked: Optional[bool] = None,
        pinned: bool = False,
        confidence: float = 1.0,
        note: str = "",
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        force_override: bool = False,
    ) -> FactUpsertResult: ...

    async def get_fact(self, fact_id: str) -> Optional[FactItem]: ...

    async def list_facts(
        self,
        *,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        category: Optional[FactCategory] = None,
        entity: Optional[str] = None,
        keyword: Optional[str] = None,
        status: Optional[FactStatus] = FactStatus.ACTIVE,
        limit: int = 100,
    ) -> list[FactItem]: ...

    async def update_fact(
        self,
        fact_id: str,
        *,
        value: Optional[str] = None,
        category: Optional[FactCategory] = None,
        cardinality: Optional[FactCardinality] = None,
        locked: Optional[bool] = None,
        pinned: Optional[bool] = None,
        note: Optional[str] = None,
        actor: str = "user",
    ) -> Optional[FactItem]: ...

    async def delete_fact(self, fact_id: str, *, actor: str = "user", reason: str = "") -> bool: ...

    async def list_active_entities(
        self, *, scope: Optional[str] = None, scopes: Optional[Sequence[str]] = None
    ) -> list[str]: ...

    # ---------- Conflicts ----------

    async def list_conflicts(
        self,
        *,
        entity: Optional[str] = None,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
    ) -> list[ConflictItem]: ...

    async def create_conflict_proposal(
        self,
        *,
        entity: str,
        key: str,
        value: str,
        category: FactCategory = FactCategory.OTHER,
        scope: str = "global",
        source: FactSource = FactSource.AUTO_EXTRACTED,
        confidence: float = 0.8,
        conflict_with: Optional[str] = None,
        note: str = "",
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
    ) -> FactUpsertResult: ...

    async def resolve_conflict(
        self,
        proposal_fact_id: str,
        *,
        action: ConflictAction,
        reason: str = "",
    ) -> Optional[FactItem]: ...

    # ---------- Episodes ----------

    async def create_episode(
        self,
        *,
        title: str,
        summary: str,
        scope: str = "global",
        entities: Sequence[str] = (),
        tags: Sequence[str] = (),
        importance: int = 3,
        source_type: EpisodeSourceType = EpisodeSourceType.CHAT,
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        supersedes_id: Optional[str] = None,
        event_time: Optional[datetime] = None,
        embedding: Optional[list[float]] = None,
    ) -> EpisodeItem: ...

    async def get_episode(self, episode_id: str) -> Optional[EpisodeItem]: ...

    async def list_episodes(
        self,
        *,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        status: Optional[EpisodeStatus] = EpisodeStatus.ACTIVE,
        entity: Optional[str] = None,
        limit: int = 50,
    ) -> list[EpisodeItem]: ...

    async def update_episode(
        self,
        episode_id: str,
        *,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        entities: Optional[list[str]] = None,
        tags: Optional[list[str]] = None,
        importance: Optional[int] = None,
        status: Optional[EpisodeStatus] = None,
        event_time: Optional[datetime] = None,
        embedding: Optional[list[float]] = None,
        actor: str = "user",
    ) -> Optional[EpisodeItem]: ...

    async def delete_episode(self, episode_id: str, *, actor: str = "user", reason: str = "") -> bool: ...

    async def search_episodes(
        self,
        *,
        query: str = "",
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        preferred_scope: Optional[str] = None,
        entities: Sequence[str] = (),
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        include_outdated: bool = False,
        limit: int = 10,
        query_embedding: Optional[list[float]] = None,
    ) -> list[ScoredEpisode]: ...

    async def record_episode_access(self, episode_ids: Sequence[str]) -> None: ...

    # ---------- Revisions & Counts ----------

    async def list_revisions(
        self,
        *,
        memory_type: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[MemoryRevisionItem]: ...

    async def get_counts(self) -> dict[str, int]: ...


# ============================================================================
# PostgreSQL 16 实现（支持部分唯一约束、pg_trgm 索引与可选 pgvector 向量检索）
# ============================================================================


class PostgresMemoryStore:
    """基于 PostgreSQL lucid_facts / lucid_episodes / lucid_memory_revisions 的持久化仓储。"""

    def __init__(
        self,
        pool: AsyncConnectionPool,
        *,
        pg_trgm_enabled: bool = False,
        pgvector_enabled: bool = False,
    ) -> None:
        self._pool = pool
        self.pg_trgm_enabled = pg_trgm_enabled
        self.pgvector_enabled = pgvector_enabled

    async def upsert_fact(
        self,
        *,
        entity: str,
        key: str,
        value: str,
        category: FactCategory = FactCategory.OTHER,
        scope: str = "global",
        cardinality: FactCardinality = FactCardinality.SINGLE,
        source: FactSource = FactSource.USER_EXPLICIT,
        locked: Optional[bool] = None,
        pinned: bool = False,
        confidence: float = 1.0,
        note: str = "",
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        force_override: bool = False,
    ) -> FactUpsertResult:
        clean_entity = entity.strip()
        clean_key = key.strip()
        clean_value = value.strip()
        clean_scope = scope.strip() or "global"
        clean_note = note.strip()
        if not clean_entity or not clean_key or not clean_value:
            raise ValueError("entity、key 与 value 均不能为空")
        _validate_no_secret(clean_value, clean_note, label="精确事实")

        resolved_locked = (source == FactSource.USER_MANUAL) if locked is None else bool(locked)
        now = datetime.now(timezone.utc)

        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    """
                    SELECT * FROM lucid_facts
                    WHERE scope = %s AND category = %s
                      AND LOWER(entity) = LOWER(%s) AND LOWER(key) = LOWER(%s)
                      AND status = 'active'
                    ORDER BY version DESC, updated_at DESC
                    """,
                    (clean_scope, category.value, clean_entity, clean_key),
                )
                active_rows = await cur.fetchall()
                active_items = [self._row_to_fact(r) for r in active_rows]
                if active_items:
                    # 统一沿用已有记录的主体/键名大小写，防止 Lucid vs lucid 大小写漂移
                    clean_entity = active_items[0].entity
                    clean_key = active_items[0].key

                # 多值共存模式（或既有数据已是多值共存）
                effective_card = cardinality
                if any(item.cardinality == FactCardinality.MULTI for item in active_items):
                    effective_card = FactCardinality.MULTI

                if effective_card == FactCardinality.MULTI:
                    for item in active_items:
                        if item.value == clean_value:
                            return FactUpsertResult(
                                action="unchanged",
                                fact=item,
                                message="相同多值事实已存在，无需重复写入",
                            )
                    new_fact = await self._insert_fact_tx(
                        conn,
                        scope=clean_scope,
                        category=category,
                        entity=clean_entity,
                        key=clean_key,
                        value=clean_value,
                        cardinality=FactCardinality.MULTI,
                        status=FactStatus.ACTIVE,
                        source=source,
                        locked=resolved_locked,
                        pinned=pinned,
                        confidence=confidence,
                        version=1,
                        superseded_by=None,
                        conflict_with=None,
                        valid_from=now,
                        valid_to=None,
                        source_session_id=source_session_id,
                        source_run_id=source_run_id,
                        note=clean_note,
                        now=now,
                    )
                    await self._insert_revision_tx(
                        conn,
                        memory_type="fact",
                        memory_id=new_fact.fact_id,
                        action="append",
                        before=None,
                        after=new_fact.model_dump(mode="json"),
                        actor=source.value,
                        reason=f"追加多值事实 {clean_entity}.{clean_key}",
                    )
                    return FactUpsertResult(
                        action="appended",
                        fact=new_fact,
                        message="已追加多值事实",
                    )

                # 单值互斥模式：尚无活跃事实 → 直接新建
                if not active_items:
                    new_fact = await self._insert_fact_tx(
                        conn,
                        scope=clean_scope,
                        category=category,
                        entity=clean_entity,
                        key=clean_key,
                        value=clean_value,
                        cardinality=FactCardinality.SINGLE,
                        status=FactStatus.ACTIVE,
                        source=source,
                        locked=resolved_locked,
                        pinned=pinned,
                        confidence=confidence,
                        version=1,
                        superseded_by=None,
                        conflict_with=None,
                        valid_from=now,
                        valid_to=None,
                        source_session_id=source_session_id,
                        source_run_id=source_run_id,
                        note=clean_note,
                        now=now,
                    )
                    await self._insert_revision_tx(
                        conn,
                        memory_type="fact",
                        memory_id=new_fact.fact_id,
                        action="create",
                        before=None,
                        after=new_fact.model_dump(mode="json"),
                        actor=source.value,
                        reason=f"新建精确事实 {clean_entity}.{clean_key}",
                    )
                    return FactUpsertResult(action="created", fact=new_fact, message="已创建精确事实")

                existing = active_items[0]
                if existing.value == clean_value:
                    need_lock = existing.locked or resolved_locked
                    need_pin = existing.pinned or pinned
                    higher_auth = _SOURCE_AUTHORITY[source] > _SOURCE_AUTHORITY[existing.source]
                    if need_lock != existing.locked or need_pin != existing.pinned or higher_auth:
                        new_source = source if higher_auth else existing.source
                        cur = await conn.execute(
                            """
                            UPDATE lucid_facts
                            SET locked = %s, pinned = %s, source = %s, updated_at = %s
                            WHERE fact_id = %s
                            RETURNING *
                            """,
                            (need_lock, need_pin, new_source.value, now, existing.fact_id),
                        )
                        updated = self._row_to_fact(await cur.fetchone())
                        return FactUpsertResult(
                            action="unchanged",
                            fact=updated,
                            message="值未变化，已同步锁定/权威标记",
                        )
                    return FactUpsertResult(action="unchanged", fact=existing, message="事实未变化")

                decision = _decide_single_conflict(existing, source, force_override=force_override)
                if decision == "conflict":
                    # 检查是否已存在相同提案避免刷屏重复挂起
                    cur = await conn.execute(
                        """
                        SELECT * FROM lucid_facts
                        WHERE status = 'pending_review' AND conflict_with = %s AND value = %s
                        LIMIT 1
                        """,
                        (existing.fact_id, clean_value),
                    )
                    dup_row = await cur.fetchone()
                    if dup_row:
                        dup_item = self._row_to_fact(dup_row)
                        return FactUpsertResult(
                            action="conflict_pending",
                            fact=dup_item,
                            previous_fact=existing,
                            message="已存在相同的待审核冲突提案",
                        )
                    proposal = await self._insert_fact_tx(
                        conn,
                        scope=clean_scope,
                        category=category,
                        entity=clean_entity,
                        key=clean_key,
                        value=clean_value,
                        cardinality=FactCardinality.SINGLE,
                        status=FactStatus.PENDING_REVIEW,
                        source=source,
                        locked=False,
                        pinned=False,
                        confidence=confidence,
                        version=existing.version + 1,
                        superseded_by=None,
                        conflict_with=existing.fact_id,
                        valid_from=now,
                        valid_to=None,
                        source_session_id=source_session_id,
                        source_run_id=source_run_id,
                        note=clean_note or f"与已生效事实 {existing.fact_id} 冲突，待人工确认",
                        now=now,
                    )
                    await self._insert_revision_tx(
                        conn,
                        memory_type="fact",
                        memory_id=proposal.fact_id,
                        action="conflict_pending",
                        before=existing.model_dump(mode="json"),
                        after=proposal.model_dump(mode="json"),
                        actor=source.value,
                        reason=f"命中锁定或高权威防覆写保护：{existing.value} vs {clean_value}",
                    )
                    return FactUpsertResult(
                        action="conflict_pending",
                        fact=proposal,
                        previous_fact=existing,
                        message="检测到与已锁定或更高权威事实冲突，已挂起为待审核提案",
                    )

                # 执行原子演进（先将旧记录置为 superseded，再插入新 active 记录，满足部分唯一约束）
                new_id = f"fact_{uuid4().hex[:12]}"
                await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET status = 'superseded', valid_to = %s, superseded_by = %s, updated_at = %s
                    WHERE fact_id = %s
                    """,
                    (now, new_id, now, existing.fact_id),
                )
                keep_locked = resolved_locked or (existing.locked and source == FactSource.USER_EXPLICIT)
                new_fact = await self._insert_fact_tx(
                    conn,
                    fact_id=new_id,
                    scope=clean_scope,
                    category=category,
                    entity=clean_entity,
                    key=clean_key,
                    value=clean_value,
                    cardinality=FactCardinality.SINGLE,
                    status=FactStatus.ACTIVE,
                    source=source,
                    locked=keep_locked,
                    pinned=pinned or existing.pinned,
                    confidence=confidence,
                    version=existing.version + 1,
                    superseded_by=None,
                    conflict_with=None,
                    valid_from=now,
                    valid_to=None,
                    source_session_id=source_session_id,
                    source_run_id=source_run_id,
                    note=clean_note,
                    now=now,
                )
                old_snapshot = existing.model_dump(mode="json")
                await self._insert_revision_tx(
                    conn,
                    memory_type="fact",
                    memory_id=new_fact.fact_id,
                    action="supersede",
                    before=old_snapshot,
                    after=new_fact.model_dump(mode="json"),
                    actor=source.value,
                    reason=f"事实演进更新（v{existing.version} → v{new_fact.version}）",
                )
                return FactUpsertResult(
                    action="updated",
                    fact=new_fact,
                    previous_fact=existing.model_copy(
                        update={"status": FactStatus.SUPERSEDED, "valid_to": now, "superseded_by": new_id}
                    ),
                    message=f"已演进更新至 v{new_fact.version}，旧版本已归档留痕",
                )

    async def get_fact(self, fact_id: str) -> Optional[FactItem]:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM lucid_facts WHERE fact_id = %s", (fact_id,))
            row = await cur.fetchone()
        return self._row_to_fact(row) if row else None

    async def list_facts(
        self,
        *,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        category: Optional[FactCategory] = None,
        entity: Optional[str] = None,
        keyword: Optional[str] = None,
        status: Optional[FactStatus] = FactStatus.ACTIVE,
        limit: int = 100,
    ) -> list[FactItem]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = %s")
            params.append(status.value)
        else:
            clauses.append("status <> 'deleted'")
        scope_list = _normalize_scopes(scope, scopes)
        if scope_list:
            if len(scope_list) == 1:
                clauses.append("scope = %s")
                params.append(scope_list[0])
            else:
                clauses.append("scope = ANY(%s)")
                params.append(scope_list)
        if category is not None:
            clauses.append("category = %s")
            params.append(category.value)
        if entity:
            clauses.append("entity ILIKE %s")
            params.append(f"%{entity.strip()}%")
        if keyword:
            like = f"%{keyword.strip()}%"
            clauses.append("(entity ILIKE %s OR key ILIKE %s OR value ILIKE %s OR note ILIKE %s)")
            params.extend([like, like, like, like])

        where_sql = " AND ".join(clauses) if clauses else "TRUE"
        params.append(max(1, min(limit, 500)))
        sql = f"""
            SELECT * FROM lucid_facts
            WHERE {where_sql}
            ORDER BY pinned DESC, updated_at DESC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, tuple(params))
            rows = await cur.fetchall()
        return [self._row_to_fact(r) for r in rows]

    async def update_fact(
        self,
        fact_id: str,
        *,
        value: Optional[str] = None,
        category: Optional[FactCategory] = None,
        cardinality: Optional[FactCardinality] = None,
        locked: Optional[bool] = None,
        pinned: Optional[bool] = None,
        note: Optional[str] = None,
        actor: str = "user",
    ) -> Optional[FactItem]:
        existing = await self.get_fact(fact_id)
        if existing is None or existing.status == FactStatus.DELETED:
            return None

        if value is not None:
            _validate_no_secret(value, label="精确事实")
        if note is not None:
            _validate_no_secret(note, label="精确事实备注")

        now = datetime.now(timezone.utc)
        new_value = value.strip() if value is not None else existing.value
        new_cat = category if category is not None else existing.category
        new_card = cardinality if cardinality is not None else existing.cardinality
        # 用户手动修改值默认自动加锁防覆写（除非显式传入 locked=False）
        new_locked = locked if locked is not None else (True if (value is not None and actor == "user") else existing.locked)
        new_pinned = pinned if pinned is not None else existing.pinned
        new_note = note.strip() if note is not None else existing.note
        new_source = FactSource.USER_MANUAL if (value is not None and actor == "user") else existing.source

        async with self._pool.connection() as conn:
            async with conn.transaction():
                cur = await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET value = %s, category = %s, cardinality = %s,
                        locked = %s, pinned = %s, note = %s, source = %s, updated_at = %s
                    WHERE fact_id = %s
                    RETURNING *
                    """,
                    (
                        new_value,
                        new_cat.value,
                        new_card.value,
                        new_locked,
                        new_pinned,
                        new_note,
                        new_source.value,
                        now,
                        fact_id,
                    ),
                )
                updated = self._row_to_fact(await cur.fetchone())
                await self._insert_revision_tx(
                    conn,
                    memory_type="fact",
                    memory_id=fact_id,
                    action="manual_update",
                    before=existing.model_dump(mode="json"),
                    after=updated.model_dump(mode="json"),
                    actor=actor,
                    reason="用户手动编辑精确事实",
                )
        return updated

    async def delete_fact(self, fact_id: str, *, actor: str = "user", reason: str = "") -> bool:
        existing = await self.get_fact(fact_id)
        if existing is None or existing.status == FactStatus.DELETED:
            return False
        now = datetime.now(timezone.utc)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET status = 'deleted', valid_to = %s, updated_at = %s
                    WHERE fact_id = %s
                    """,
                    (now, now, fact_id),
                )
                # 级联关闭关联此原事实的待裁决冲突提案，避免残留孤儿冲突卡片
                await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET status = 'deleted', valid_to = %s, updated_at = %s,
                        note = CASE
                            WHEN note = '' THEN '关联原事实已删除，自动关闭待裁决冲突'
                            ELSE note || '（关联原事实已删除，自动关闭）'
                        END
                    WHERE status = 'pending_review' AND conflict_with = %s
                    """,
                    (now, now, fact_id),
                )
                await self._insert_revision_tx(
                    conn,
                    memory_type="fact",
                    memory_id=fact_id,
                    action="soft_delete",
                    before=existing.model_dump(mode="json"),
                    after=None,
                    actor=actor,
                    reason=reason or "软删除精确事实",
                )
        return True

    async def list_active_entities(
        self, *, scope: Optional[str] = None, scopes: Optional[Sequence[str]] = None
    ) -> list[str]:
        scope_list = _normalize_scopes(scope, scopes)
        async with self._pool.connection() as conn:
            if scope_list:
                if len(scope_list) == 1:
                    cur = await conn.execute(
                        "SELECT DISTINCT entity FROM lucid_facts WHERE status = 'active' AND scope = %s",
                        (scope_list[0],),
                    )
                else:
                    cur = await conn.execute(
                        "SELECT DISTINCT entity FROM lucid_facts WHERE status = 'active' AND scope = ANY(%s)",
                        (scope_list,),
                    )
            else:
                cur = await conn.execute("SELECT DISTINCT entity FROM lucid_facts WHERE status = 'active'")
            rows = await cur.fetchall()
        return [str(r["entity"]) for r in rows if r.get("entity")]

    async def list_conflicts(
        self,
        *,
        entity: Optional[str] = None,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
    ) -> list[ConflictItem]:
        clauses = ["status = 'pending_review'"]
        params: list[Any] = []
        if entity:
            clauses.append("entity ILIKE %s")
            params.append(f"%{entity.strip()}%")
        scope_list = _normalize_scopes(scope, scopes)
        if scope_list:
            if len(scope_list) == 1:
                clauses.append("scope = %s")
                params.append(scope_list[0])
            else:
                clauses.append("scope = ANY(%s)")
                params.append(scope_list)
        where_sql = " AND ".join(clauses)
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"SELECT * FROM lucid_facts WHERE {where_sql} ORDER BY created_at DESC",
                tuple(params),
            )
            proposals = [self._row_to_fact(r) for r in await cur.fetchall()]

            result: list[ConflictItem] = []
            for prop in proposals:
                existing: Optional[FactItem] = None
                if prop.conflict_with and prop.conflict_with != L2_PROFILE_CONFLICT_REF:
                    cur2 = await conn.execute("SELECT * FROM lucid_facts WHERE fact_id = %s", (prop.conflict_with,))
                    row2 = await cur2.fetchone()
                    if row2:
                        existing = self._row_to_fact(row2)
                if existing is not None and existing.status == FactStatus.DELETED:
                    continue
                result.append(ConflictItem(proposal=prop, existing=existing))
        return result

    async def create_conflict_proposal(
        self,
        *,
        entity: str,
        key: str,
        value: str,
        category: FactCategory = FactCategory.OTHER,
        scope: str = "global",
        source: FactSource = FactSource.AUTO_EXTRACTED,
        confidence: float = 0.8,
        conflict_with: Optional[str] = None,
        note: str = "",
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
    ) -> FactUpsertResult:
        """直接挂起一条跨键或跨 L2 核心画像的待审核冲突提案（自动去重）。"""
        clean_entity = entity.strip()
        clean_key = key.strip()
        clean_value = value.strip()
        clean_scope = scope.strip() or "global"
        clean_note = note.strip()
        if not clean_entity or not clean_key or not clean_value:
            raise ValueError("entity、key 与 value 均不能为空")
        _validate_no_secret(clean_value, clean_note, label="冲突提案")

        now = datetime.now(timezone.utc)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                existing: Optional[FactItem] = None
                if conflict_with and conflict_with != L2_PROFILE_CONFLICT_REF:
                    cur_ex = await conn.execute("SELECT * FROM lucid_facts WHERE fact_id = %s", (conflict_with,))
                    row_ex = await cur_ex.fetchone()
                    if row_ex:
                        existing = self._row_to_fact(row_ex)

                cur_dup = await conn.execute(
                    """
                    SELECT * FROM lucid_facts
                    WHERE status = 'pending_review'
                      AND scope = %s
                      AND COALESCE(conflict_with, '') = COALESCE(%s, '')
                      AND LOWER(entity) = LOWER(%s) AND LOWER(key) = LOWER(%s) AND value = %s
                    LIMIT 1
                    """,
                    (clean_scope, conflict_with, clean_entity, clean_key, clean_value),
                )
                dup_row = await cur_dup.fetchone()
                if dup_row:
                    dup_item = self._row_to_fact(dup_row)
                    return FactUpsertResult(
                        action="conflict_pending",
                        fact=dup_item,
                        previous_fact=existing,
                        message="已存在相同的待审核冲突提案",
                    )

                proposal = await self._insert_fact_tx(
                    conn,
                    scope=clean_scope,
                    category=category,
                    entity=clean_entity,
                    key=clean_key,
                    value=clean_value,
                    cardinality=FactCardinality.SINGLE,
                    status=FactStatus.PENDING_REVIEW,
                    source=source,
                    locked=False,
                    pinned=False,
                    confidence=confidence,
                    version=(existing.version + 1) if existing else 1,
                    superseded_by=None,
                    conflict_with=conflict_with,
                    valid_from=now,
                    valid_to=None,
                    source_session_id=source_session_id,
                    source_run_id=source_run_id,
                    note=clean_note or "检测到跨规则或跨画像潜在冲突，待人工确认",
                    now=now,
                )
                await self._insert_revision_tx(
                    conn,
                    memory_type="fact",
                    memory_id=proposal.fact_id,
                    action="conflict_pending",
                    before=existing.model_dump(mode="json") if existing else None,
                    after=proposal.model_dump(mode="json"),
                    actor=source.value,
                    reason=clean_note or "检测到跨规则或跨画像冲突",
                )
                return FactUpsertResult(
                    action="conflict_pending",
                    fact=proposal,
                    previous_fact=existing,
                    message="检测到与已有规则或核心画像冲突，已挂起为待审核提案",
                )

    async def resolve_conflict(
        self,
        proposal_fact_id: str,
        *,
        action: ConflictAction,
        reason: str = "",
    ) -> Optional[FactItem]:
        proposal = await self.get_fact(proposal_fact_id)
        if proposal is None or proposal.status != FactStatus.PENDING_REVIEW:
            return None

        now = datetime.now(timezone.utc)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                existing: Optional[FactItem] = None
                if proposal.conflict_with and proposal.conflict_with != L2_PROFILE_CONFLICT_REF:
                    cur = await conn.execute("SELECT * FROM lucid_facts WHERE fact_id = %s", (proposal.conflict_with,))
                    row = await cur.fetchone()
                    if row:
                        existing = self._row_to_fact(row)

                if action == ConflictAction.KEEP_OLD:
                    cur = await conn.execute(
                        """
                        UPDATE lucid_facts
                        SET status = 'deleted', updated_at = %s, note = %s
                        WHERE fact_id = %s
                        RETURNING *
                        """,
                        (now, reason or "冲突裁决：保留旧值", proposal_fact_id),
                    )
                    await cur.fetchone()
                    await self._insert_revision_tx(
                        conn,
                        memory_type="fact",
                        memory_id=proposal_fact_id,
                        action="conflict_keep_old",
                        before=proposal.model_dump(mode="json"),
                        after=existing.model_dump(mode="json") if existing else None,
                        actor="user",
                        reason=reason or "裁决保留旧值",
                    )
                    return existing or proposal.model_copy(update={"status": FactStatus.DELETED})

                if action == ConflictAction.ACCEPT_NEW:
                    # 1. 将同一单值键下（忽略大小写）所有当前 active 记录置为 superseded
                    await conn.execute(
                        """
                        UPDATE lucid_facts
                        SET status = 'superseded', valid_to = %s, superseded_by = %s, updated_at = %s
                        WHERE scope = %s AND category = %s
                          AND LOWER(entity) = LOWER(%s) AND LOWER(key) = LOWER(%s)
                          AND status = 'active' AND cardinality = 'single'
                        """,
                        (
                            now,
                            proposal_fact_id,
                            now,
                            proposal.scope,
                            proposal.category.value,
                            proposal.entity,
                            proposal.key,
                        ),
                    )
                    # 2. 若属于跨 Key 冲突，也同步将 conflict_with 指向的原活跃单值事实置为 superseded
                    if existing is not None and existing.status == FactStatus.ACTIVE and existing.cardinality == FactCardinality.SINGLE:
                        await conn.execute(
                            """
                            UPDATE lucid_facts
                            SET status = 'superseded', valid_to = %s, superseded_by = %s, updated_at = %s
                            WHERE fact_id = %s AND status = 'active'
                            """,
                            (now, proposal_fact_id, now, existing.fact_id),
                        )
                    # 3. 自动关闭挂在旧事实名下的其他兄弟待裁决提案，避免残留孤儿冲突
                    if existing is not None:
                        await conn.execute(
                            """
                            UPDATE lucid_facts
                            SET status = 'deleted', valid_to = %s, updated_at = %s,
                                note = CASE
                                    WHEN note = '' THEN '原事实已被其他裁决取代，自动关闭旧提案'
                                    ELSE note || '（原事实已被其他裁决取代，自动关闭）'
                                END
                            WHERE status = 'pending_review' AND conflict_with = %s AND fact_id <> %s
                            """,
                            (now, now, existing.fact_id, proposal_fact_id),
                        )
                    new_version = (existing.version + 1) if existing else proposal.version
                    cur = await conn.execute(
                        """
                        UPDATE lucid_facts
                        SET status = 'active', source = 'user_manual', locked = TRUE,
                            conflict_with = NULL, version = %s, valid_from = %s, updated_at = %s
                        WHERE fact_id = %s
                        RETURNING *
                        """,
                        (new_version, now, now, proposal_fact_id),
                    )
                    accepted = self._row_to_fact(await cur.fetchone())
                    await self._insert_revision_tx(
                        conn,
                        memory_type="fact",
                        memory_id=accepted.fact_id,
                        action="conflict_accept_new",
                        before=existing.model_dump(mode="json") if existing else None,
                        after=accepted.model_dump(mode="json"),
                        actor="user",
                        reason=reason or "裁决采纳新值并锁定",
                    )
                    return accepted

                # ConflictAction.KEEP_BOTH：转为多值共存
                if existing is not None:
                    await conn.execute(
                        "UPDATE lucid_facts SET cardinality = 'multi', updated_at = %s WHERE fact_id = %s",
                        (now, existing.fact_id),
                    )
                cur = await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET cardinality = 'multi', status = 'active', source = 'user_manual',
                        locked = TRUE, conflict_with = NULL, valid_from = %s, updated_at = %s
                    WHERE fact_id = %s
                    RETURNING *
                    """,
                    (now, now, proposal_fact_id),
                )
                kept_both = self._row_to_fact(await cur.fetchone())
                await self._insert_revision_tx(
                    conn,
                    memory_type="fact",
                    memory_id=kept_both.fact_id,
                    action="conflict_keep_both",
                    before=existing.model_dump(mode="json") if existing else None,
                    after=kept_both.model_dump(mode="json"),
                    actor="user",
                    reason=reason or "裁决改为多值共存",
                )
                return kept_both

    # ---------- Episodes ----------

    async def create_episode(
        self,
        *,
        title: str,
        summary: str,
        scope: str = "global",
        entities: Sequence[str] = (),
        tags: Sequence[str] = (),
        importance: int = 3,
        source_type: EpisodeSourceType = EpisodeSourceType.CHAT,
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        supersedes_id: Optional[str] = None,
        event_time: Optional[datetime] = None,
        embedding: Optional[list[float]] = None,
    ) -> EpisodeItem:
        clean_title = title.strip()
        clean_summary = summary.strip()
        if not clean_title or not clean_summary:
            raise ValueError("情景记忆的 title 和 summary 不能为空")
        _validate_no_secret(clean_title, clean_summary, label="情景记忆")

        clean_entities = list(dict.fromkeys(e.strip() for e in entities if e and e.strip()))
        clean_tags = list(dict.fromkeys(t.strip() for t in tags if t and t.strip()))
        clean_scope = scope.strip() or "global"
        now = datetime.now(timezone.utc)
        ev_time = event_time or now
        episode_id = f"ep_{uuid4().hex[:12]}"
        search_tokens = build_search_tokens_text(clean_title, clean_summary, " ".join(clean_entities), " ".join(clean_tags))

        async with self._pool.connection() as conn:
            async with conn.transaction():
                if supersedes_id:
                    await conn.execute(
                        "UPDATE lucid_episodes SET status = 'outdated', updated_at = %s WHERE episode_id = %s",
                        (now, supersedes_id),
                    )
                if self.pgvector_enabled and embedding:
                    vec_lit = format_pgvector_literal(embedding)
                    cur = await conn.execute(
                        """
                        INSERT INTO lucid_episodes (
                            episode_id, scope, title, summary, entities, tags, importance, status,
                            source_type, source_session_id, source_run_id, supersedes_id,
                            event_time, search_tokens, embedding, created_at, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, 'active', %s, %s, %s, %s, %s, %s, %s::vector, %s, %s)
                        RETURNING *
                        """,
                        (
                            episode_id,
                            clean_scope,
                            clean_title,
                            clean_summary,
                            clean_entities,
                            clean_tags,
                            max(1, min(importance, 5)),
                            source_type.value,
                            source_session_id,
                            source_run_id,
                            supersedes_id,
                            ev_time,
                            search_tokens,
                            vec_lit,
                            now,
                            now,
                        ),
                    )
                else:
                    cur = await conn.execute(
                        """
                        INSERT INTO lucid_episodes (
                            episode_id, scope, title, summary, entities, tags, importance, status,
                            source_type, source_session_id, source_run_id, supersedes_id,
                            event_time, search_tokens, created_at, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, 'active', %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING *
                        """,
                        (
                            episode_id,
                            clean_scope,
                            clean_title,
                            clean_summary,
                            clean_entities,
                            clean_tags,
                            max(1, min(importance, 5)),
                            source_type.value,
                            source_session_id,
                            source_run_id,
                            supersedes_id,
                            ev_time,
                            search_tokens,
                            now,
                            now,
                        ),
                    )
                created = self._row_to_episode(await cur.fetchone())
                await self._insert_revision_tx(
                    conn,
                    memory_type="episode",
                    memory_id=created.episode_id,
                    action="create",
                    before=None,
                    after=created.model_dump(mode="json"),
                    actor=source_type.value,
                    reason=f"新增情景记忆：{clean_title[:60]}",
                )
        return created

    async def get_episode(self, episode_id: str) -> Optional[EpisodeItem]:
        async with self._pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM lucid_episodes WHERE episode_id = %s", (episode_id,))
            row = await cur.fetchone()
        return self._row_to_episode(row) if row else None

    async def list_episodes(
        self,
        *,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        status: Optional[EpisodeStatus] = EpisodeStatus.ACTIVE,
        entity: Optional[str] = None,
        limit: int = 50,
    ) -> list[EpisodeItem]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = %s")
            params.append(status.value)
        else:
            clauses.append("status <> 'deleted'")
        scope_list = _normalize_scopes(scope, scopes)
        if scope_list:
            if len(scope_list) == 1:
                clauses.append("scope = %s")
                params.append(scope_list[0])
            else:
                clauses.append("scope = ANY(%s)")
                params.append(scope_list)
        if entity:
            clauses.append("(%s = ANY(entities) OR title ILIKE %s OR summary ILIKE %s)")
            params.extend([entity.strip(), f"%{entity.strip()}%", f"%{entity.strip()}%"])

        where_sql = " AND ".join(clauses) if clauses else "TRUE"
        params.append(max(1, min(limit, 200)))
        sql = f"SELECT * FROM lucid_episodes WHERE {where_sql} ORDER BY event_time DESC LIMIT %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, tuple(params))
            rows = await cur.fetchall()
        return [self._row_to_episode(r) for r in rows]

    async def update_episode(
        self,
        episode_id: str,
        *,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        entities: Optional[list[str]] = None,
        tags: Optional[list[str]] = None,
        importance: Optional[int] = None,
        status: Optional[EpisodeStatus] = None,
        event_time: Optional[datetime] = None,
        embedding: Optional[list[float]] = None,
        actor: str = "user",
    ) -> Optional[EpisodeItem]:
        existing = await self.get_episode(episode_id)
        if existing is None or existing.status == EpisodeStatus.DELETED:
            return None

        new_title = title.strip() if title is not None else existing.title
        new_summary = summary.strip() if summary is not None else existing.summary
        _validate_no_secret(new_title, new_summary, label="情景记忆")

        new_entities = (
            list(dict.fromkeys(e.strip() for e in entities if e and e.strip()))
            if entities is not None
            else existing.entities
        )
        new_tags = (
            list(dict.fromkeys(t.strip() for t in tags if t and t.strip()))
            if tags is not None
            else existing.tags
        )
        new_importance = max(1, min(importance, 5)) if importance is not None else existing.importance
        new_status = status if status is not None else existing.status
        new_event_time = event_time if event_time is not None else existing.event_time
        search_tokens = build_search_tokens_text(new_title, new_summary, " ".join(new_entities), " ".join(new_tags))
        now = datetime.now(timezone.utc)

        async with self._pool.connection() as conn:
            async with conn.transaction():
                if self.pgvector_enabled and embedding is not None:
                    cur = await conn.execute(
                        """
                        UPDATE lucid_episodes
                        SET title = %s, summary = %s, entities = %s, tags = %s,
                            importance = %s, status = %s, event_time = %s,
                            search_tokens = %s, embedding = %s::vector, updated_at = %s
                        WHERE episode_id = %s
                        RETURNING *
                        """,
                        (
                            new_title,
                            new_summary,
                            new_entities,
                            new_tags,
                            new_importance,
                            new_status.value,
                            new_event_time,
                            search_tokens,
                            format_pgvector_literal(embedding),
                            now,
                            episode_id,
                        ),
                    )
                else:
                    cur = await conn.execute(
                        """
                        UPDATE lucid_episodes
                        SET title = %s, summary = %s, entities = %s, tags = %s,
                            importance = %s, status = %s, event_time = %s,
                            search_tokens = %s, updated_at = %s
                        WHERE episode_id = %s
                        RETURNING *
                        """,
                        (
                            new_title,
                            new_summary,
                            new_entities,
                            new_tags,
                            new_importance,
                            new_status.value,
                            new_event_time,
                            search_tokens,
                            now,
                            episode_id,
                        ),
                    )
                updated = self._row_to_episode(await cur.fetchone())
                await self._insert_revision_tx(
                    conn,
                    memory_type="episode",
                    memory_id=episode_id,
                    action="update",
                    before=existing.model_dump(mode="json"),
                    after=updated.model_dump(mode="json"),
                    actor=actor,
                    reason="更新情景记忆并同步刷新检索索引",
                )
        return updated

    async def delete_episode(self, episode_id: str, *, actor: str = "user", reason: str = "") -> bool:
        existing = await self.get_episode(episode_id)
        if existing is None or existing.status == EpisodeStatus.DELETED:
            return False
        now = datetime.now(timezone.utc)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    "UPDATE lucid_episodes SET status = 'deleted', updated_at = %s WHERE episode_id = %s",
                    (now, episode_id),
                )
                await self._insert_revision_tx(
                    conn,
                    memory_type="episode",
                    memory_id=episode_id,
                    action="soft_delete",
                    before=existing.model_dump(mode="json"),
                    after=None,
                    actor=actor,
                    reason=reason or "软删除情景记忆",
                )
        return True

    async def search_episodes(
        self,
        *,
        query: str = "",
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        preferred_scope: Optional[str] = None,
        entities: Sequence[str] = (),
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        include_outdated: bool = False,
        limit: int = 10,
        query_embedding: Optional[list[float]] = None,
    ) -> list[ScoredEpisode]:
        clauses = ["status <> 'deleted'"]
        params: list[Any] = []
        scope_list = _normalize_scopes(scope, scopes)
        if scope_list:
            if len(scope_list) == 1:
                clauses.append("scope = %s")
                params.append(scope_list[0])
            else:
                clauses.append("scope = ANY(%s)")
                params.append(scope_list)
        if date_from is not None:
            clauses.append("event_time >= %s")
            params.append(date_from)
        if date_to is not None:
            clauses.append("event_time <= %s")
            params.append(date_to)

        where_sql = " AND ".join(clauses)
        candidate_rows: dict[str, dict] = {}
        async with self._pool.connection() as conn:
            # 1. 拉取最新与词法/trigram 候选集（个人本地库规模下 150 条候选兼顾毫秒级延迟与高召回）
            if self.pg_trgm_enabled and query.strip():
                q_tokens = build_search_tokens_text(query)
                cur = await conn.execute(
                    f"""
                    SELECT * FROM lucid_episodes
                    WHERE {where_sql}
                    ORDER BY similarity(search_tokens, %s) DESC, event_time DESC
                    LIMIT 120
                    """,
                    (*params, q_tokens[:500]),
                )
            else:
                cur = await conn.execute(
                    f"""
                    SELECT * FROM lucid_episodes
                    WHERE {where_sql}
                    ORDER BY event_time DESC
                    LIMIT 150
                    """,
                    tuple(params),
                )
            for row in await cur.fetchall():
                candidate_rows[row["episode_id"]] = row

            # 2. 若启用 pgvector 且有查询向量，追加向量近邻 Top-40 候选集
            if self.pgvector_enabled and query_embedding:
                vec_lit = format_pgvector_literal(query_embedding)
                try:
                    cur_vec = await conn.execute(
                        f"""
                        SELECT * FROM lucid_episodes
                        WHERE {where_sql} AND embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector ASC
                        LIMIT 40
                        """,
                        (*params, vec_lit),
                    )
                    for row in await cur_vec.fetchall():
                        candidate_rows[row["episode_id"]] = row
                except Exception as exc:
                    logger.warning("pgvector 向量检索降级回词法模式（可能是维度变更）: %s", exc)

        candidates = [
            (self._row_to_episode(row), parse_pgvector_literal(row.get("embedding")))
            for row in candidate_rows.values()
        ]
        return _score_episode_candidates(
            candidates,
            query=query,
            query_embedding=query_embedding,
            target_entities=entities,
            date_from=date_from,
            date_to=date_to,
            include_outdated=include_outdated,
            limit=limit,
            preferred_scope=preferred_scope,
        )

    async def record_episode_access(self, episode_ids: Sequence[str]) -> None:
        clean_ids = [eid for eid in episode_ids if eid]
        if not clean_ids:
            return
        now = datetime.now(timezone.utc)
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                UPDATE lucid_episodes
                SET access_count = access_count + 1, last_accessed_at = %s
                WHERE episode_id = ANY(%s)
                """,
                (now, clean_ids),
            )

    async def list_revisions(
        self,
        *,
        memory_type: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[MemoryRevisionItem]:
        clauses: list[str] = []
        params: list[Any] = []
        if memory_type:
            clauses.append("memory_type = %s")
            params.append(memory_type)
        if memory_id:
            clauses.append("memory_id = %s")
            params.append(memory_id)
        where_sql = " AND ".join(clauses) if clauses else "TRUE"
        params.append(max(1, min(limit, 200)))
        sql = f"""
            SELECT * FROM lucid_memory_revisions
            WHERE {where_sql}
            ORDER BY created_at DESC
            LIMIT %s
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, tuple(params))
            rows = await cur.fetchall()
        return [
            MemoryRevisionItem(
                revision_id=r["revision_id"],
                memory_type=r["memory_type"],
                memory_id=r["memory_id"],
                action=r["action"],
                before_snapshot=r["before_snapshot"],
                after_snapshot=r["after_snapshot"],
                actor=r["actor"],
                reason=r["reason"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def get_counts(self) -> dict[str, int]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM lucid_facts WHERE status = 'active') AS active_facts,
                    (SELECT COUNT(*) FROM lucid_facts WHERE status = 'active' AND locked = TRUE) AS locked_facts,
                    (
                        SELECT COUNT(*) FROM lucid_facts p
                        LEFT JOIN lucid_facts e ON p.conflict_with = e.fact_id
                        WHERE p.status = 'pending_review'
                          AND (e.fact_id IS NULL OR e.status <> 'deleted')
                    ) AS pending_conflicts,
                    (SELECT COUNT(*) FROM lucid_episodes WHERE status = 'active') AS active_episodes
                """
            )
            row = await cur.fetchone()
        return {
            "active_facts": int(row["active_facts"]) if row else 0,
            "locked_facts": int(row["locked_facts"]) if row else 0,
            "pending_conflicts": int(row["pending_conflicts"]) if row else 0,
            "active_episodes": int(row["active_episodes"]) if row else 0,
        }

    # ---------- 内部事务辅助 ----------

    async def _insert_fact_tx(
        self,
        conn: Any,
        *,
        fact_id: Optional[str] = None,
        scope: str,
        category: FactCategory,
        entity: str,
        key: str,
        value: str,
        cardinality: FactCardinality,
        status: FactStatus,
        source: FactSource,
        locked: bool,
        pinned: bool,
        confidence: float,
        version: int,
        superseded_by: Optional[str],
        conflict_with: Optional[str],
        valid_from: datetime,
        valid_to: Optional[datetime],
        source_session_id: Optional[str],
        source_run_id: Optional[str],
        note: str,
        now: datetime,
    ) -> FactItem:
        fid = fact_id or f"fact_{uuid4().hex[:12]}"
        cur = await conn.execute(
            """
            INSERT INTO lucid_facts (
                fact_id, scope, category, entity, key, value, cardinality, status, source,
                locked, pinned, confidence, version, superseded_by, conflict_with,
                valid_from, valid_to, source_session_id, source_run_id, note, created_at, updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s
            )
            RETURNING *
            """,
            (
                fid,
                scope,
                category.value,
                entity,
                key,
                value,
                cardinality.value,
                status.value,
                source.value,
                locked,
                pinned,
                confidence,
                version,
                superseded_by,
                conflict_with,
                valid_from,
                valid_to,
                source_session_id,
                source_run_id,
                note,
                now,
                now,
            ),
        )
        return self._row_to_fact(await cur.fetchone())

    @staticmethod
    async def _insert_revision_tx(
        conn: Any,
        *,
        memory_type: str,
        memory_id: str,
        action: str,
        before: Optional[dict[str, Any]],
        after: Optional[dict[str, Any]],
        actor: str,
        reason: str,
    ) -> None:
        await conn.execute(
            """
            INSERT INTO lucid_memory_revisions (
                revision_id, memory_type, memory_id, action,
                before_snapshot, after_snapshot, actor, reason, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                f"rev_{uuid4().hex[:12]}",
                memory_type,
                memory_id,
                action,
                Jsonb(before) if before is not None else None,
                Jsonb(after) if after is not None else None,
                actor,
                reason,
                datetime.now(timezone.utc),
            ),
        )

    @staticmethod
    def _row_to_fact(row: dict) -> FactItem:
        return FactItem(
            fact_id=row["fact_id"],
            scope=row["scope"],
            category=FactCategory(row["category"]),
            entity=row["entity"],
            key=row["key"],
            value=row["value"],
            cardinality=FactCardinality(row["cardinality"]),
            status=FactStatus(row["status"]),
            source=FactSource(row["source"]),
            locked=bool(row["locked"]),
            pinned=bool(row["pinned"]),
            confidence=float(row["confidence"]),
            version=int(row["version"]),
            superseded_by=row["superseded_by"],
            conflict_with=row["conflict_with"],
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            source_session_id=row["source_session_id"],
            source_run_id=row["source_run_id"],
            note=row["note"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_episode(row: dict) -> EpisodeItem:
        return EpisodeItem(
            episode_id=row["episode_id"],
            scope=row["scope"],
            title=row["title"],
            summary=row["summary"],
            entities=list(row["entities"] or []),
            tags=list(row["tags"] or []),
            importance=int(row["importance"]),
            status=EpisodeStatus(row["status"]),
            source_type=EpisodeSourceType(row["source_type"]),
            source_session_id=row["source_session_id"],
            source_run_id=row["source_run_id"],
            supersedes_id=row["supersedes_id"],
            event_time=row["event_time"],
            access_count=int(row["access_count"] or 0),
            last_accessed_at=row["last_accessed_at"],
            has_embedding=row.get("embedding") is not None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


# ============================================================================
# 内存态实现（单元测试专用，与 PostgresMemoryStore 保持 100% 行为一致）
# ============================================================================


class InMemoryMemoryStore:
    """单元测试专用内存态四层记忆仓储（零外部依赖，毫秒级执行）。"""

    def __init__(self) -> None:
        self._facts: dict[str, FactItem] = {}
        self._episodes: dict[str, EpisodeItem] = {}
        self._episode_embeddings: dict[str, list[float]] = {}
        self._revisions: list[MemoryRevisionItem] = []

    def _record_rev(
        self,
        *,
        memory_type: str,
        memory_id: str,
        action: str,
        before: Optional[dict[str, Any]],
        after: Optional[dict[str, Any]],
        actor: str,
        reason: str,
    ) -> None:
        self._revisions.append(
            MemoryRevisionItem(
                revision_id=f"rev_{uuid4().hex[:12]}",
                memory_type=memory_type,
                memory_id=memory_id,
                action=action,
                before_snapshot=before,
                after_snapshot=after,
                actor=actor,
                reason=reason,
                created_at=datetime.now(timezone.utc),
            )
        )

    async def upsert_fact(
        self,
        *,
        entity: str,
        key: str,
        value: str,
        category: FactCategory = FactCategory.OTHER,
        scope: str = "global",
        cardinality: FactCardinality = FactCardinality.SINGLE,
        source: FactSource = FactSource.USER_EXPLICIT,
        locked: Optional[bool] = None,
        pinned: bool = False,
        confidence: float = 1.0,
        note: str = "",
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        force_override: bool = False,
    ) -> FactUpsertResult:
        clean_entity = entity.strip()
        clean_key = key.strip()
        clean_value = value.strip()
        clean_scope = scope.strip() or "global"
        clean_note = note.strip()
        if not clean_entity or not clean_key or not clean_value:
            raise ValueError("entity、key 与 value 均不能为空")
        _validate_no_secret(clean_value, clean_note, label="精确事实")

        resolved_locked = (source == FactSource.USER_MANUAL) if locked is None else bool(locked)
        now = datetime.now(timezone.utc)

        active_items = [
            f
            for f in self._facts.values()
            if f.scope == clean_scope
            and f.category == category
            and f.entity.lower() == clean_entity.lower()
            and f.key.lower() == clean_key.lower()
            and f.status == FactStatus.ACTIVE
        ]
        active_items.sort(key=lambda x: (x.version, x.updated_at), reverse=True)
        if active_items:
            clean_entity = active_items[0].entity
            clean_key = active_items[0].key

        effective_card = cardinality
        if any(item.cardinality == FactCardinality.MULTI for item in active_items):
            effective_card = FactCardinality.MULTI

        if effective_card == FactCardinality.MULTI:
            for item in active_items:
                if item.value == clean_value:
                    return FactUpsertResult(action="unchanged", fact=item, message="相同多值事实已存在")
            new_fact = FactItem(
                fact_id=f"fact_{uuid4().hex[:12]}",
                scope=clean_scope,
                category=category,
                entity=clean_entity,
                key=clean_key,
                value=clean_value,
                cardinality=FactCardinality.MULTI,
                status=FactStatus.ACTIVE,
                source=source,
                locked=resolved_locked,
                pinned=pinned,
                confidence=confidence,
                version=1,
                valid_from=now,
                source_session_id=source_session_id,
                source_run_id=source_run_id,
                note=clean_note,
                created_at=now,
                updated_at=now,
            )
            self._facts[new_fact.fact_id] = new_fact
            self._record_rev(
                memory_type="fact",
                memory_id=new_fact.fact_id,
                action="append",
                before=None,
                after=new_fact.model_dump(mode="json"),
                actor=source.value,
                reason=f"追加多值事实 {clean_entity}.{clean_key}",
            )
            return FactUpsertResult(action="appended", fact=new_fact, message="已追加多值事实")

        if not active_items:
            new_fact = FactItem(
                fact_id=f"fact_{uuid4().hex[:12]}",
                scope=clean_scope,
                category=category,
                entity=clean_entity,
                key=clean_key,
                value=clean_value,
                cardinality=FactCardinality.SINGLE,
                status=FactStatus.ACTIVE,
                source=source,
                locked=resolved_locked,
                pinned=pinned,
                confidence=confidence,
                version=1,
                valid_from=now,
                source_session_id=source_session_id,
                source_run_id=source_run_id,
                note=clean_note,
                created_at=now,
                updated_at=now,
            )
            self._facts[new_fact.fact_id] = new_fact
            self._record_rev(
                memory_type="fact",
                memory_id=new_fact.fact_id,
                action="create",
                before=None,
                after=new_fact.model_dump(mode="json"),
                actor=source.value,
                reason=f"新建精确事实 {clean_entity}.{clean_key}",
            )
            return FactUpsertResult(action="created", fact=new_fact, message="已创建精确事实")

        existing = active_items[0]
        if existing.value == clean_value:
            need_lock = existing.locked or resolved_locked
            need_pin = existing.pinned or pinned
            higher_auth = _SOURCE_AUTHORITY[source] > _SOURCE_AUTHORITY[existing.source]
            if need_lock != existing.locked or need_pin != existing.pinned or higher_auth:
                updated = existing.model_copy(
                    update={
                        "locked": need_lock,
                        "pinned": need_pin,
                        "source": source if higher_auth else existing.source,
                        "updated_at": now,
                    }
                )
                self._facts[existing.fact_id] = updated
                return FactUpsertResult(action="unchanged", fact=updated, message="值未变化，已同步锁定/权威标记")
            return FactUpsertResult(action="unchanged", fact=existing, message="事实未变化")

        decision = _decide_single_conflict(existing, source, force_override=force_override)
        if decision == "conflict":
            for item in self._facts.values():
                if (
                    item.status == FactStatus.PENDING_REVIEW
                    and item.conflict_with == existing.fact_id
                    and item.value == clean_value
                ):
                    return FactUpsertResult(
                        action="conflict_pending",
                        fact=item,
                        previous_fact=existing,
                        message="已存在相同的待审核冲突提案",
                    )
            proposal = FactItem(
                fact_id=f"fact_{uuid4().hex[:12]}",
                scope=clean_scope,
                category=category,
                entity=clean_entity,
                key=clean_key,
                value=clean_value,
                cardinality=FactCardinality.SINGLE,
                status=FactStatus.PENDING_REVIEW,
                source=source,
                locked=False,
                pinned=False,
                confidence=confidence,
                version=existing.version + 1,
                conflict_with=existing.fact_id,
                valid_from=now,
                source_session_id=source_session_id,
                source_run_id=source_run_id,
                note=clean_note or f"与已生效事实 {existing.fact_id} 冲突，待人工确认",
                created_at=now,
                updated_at=now,
            )
            self._facts[proposal.fact_id] = proposal
            self._record_rev(
                memory_type="fact",
                memory_id=proposal.fact_id,
                action="conflict_pending",
                before=existing.model_dump(mode="json"),
                after=proposal.model_dump(mode="json"),
                actor=source.value,
                reason=f"命中锁定或高权威防覆写保护：{existing.value} vs {clean_value}",
            )
            return FactUpsertResult(
                action="conflict_pending",
                fact=proposal,
                previous_fact=existing,
                message="检测到与已锁定或更高权威事实冲突，已挂起为待审核提案",
            )

        new_id = f"fact_{uuid4().hex[:12]}"
        old_superseded = existing.model_copy(
            update={
                "status": FactStatus.SUPERSEDED,
                "valid_to": now,
                "superseded_by": new_id,
                "updated_at": now,
            }
        )
        self._facts[existing.fact_id] = old_superseded
        keep_locked = resolved_locked or (existing.locked and source == FactSource.USER_EXPLICIT)
        new_fact = FactItem(
            fact_id=new_id,
            scope=clean_scope,
            category=category,
            entity=clean_entity,
            key=clean_key,
            value=clean_value,
            cardinality=FactCardinality.SINGLE,
            status=FactStatus.ACTIVE,
            source=source,
            locked=keep_locked,
            pinned=pinned or existing.pinned,
            confidence=confidence,
            version=existing.version + 1,
            valid_from=now,
            source_session_id=source_session_id,
            source_run_id=source_run_id,
            note=clean_note,
            created_at=now,
            updated_at=now,
        )
        self._facts[new_id] = new_fact
        self._record_rev(
            memory_type="fact",
            memory_id=new_id,
            action="supersede",
            before=existing.model_dump(mode="json"),
            after=new_fact.model_dump(mode="json"),
            actor=source.value,
            reason=f"事实演进更新（v{existing.version} → v{new_fact.version}）",
        )
        return FactUpsertResult(
            action="updated",
            fact=new_fact,
            previous_fact=old_superseded,
            message=f"已演进更新至 v{new_fact.version}，旧版本已归档留痕",
        )

    async def get_fact(self, fact_id: str) -> Optional[FactItem]:
        return self._facts.get(fact_id)

    async def list_facts(
        self,
        *,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        category: Optional[FactCategory] = None,
        entity: Optional[str] = None,
        keyword: Optional[str] = None,
        status: Optional[FactStatus] = FactStatus.ACTIVE,
        limit: int = 100,
    ) -> list[FactItem]:
        out: list[FactItem] = []
        ent_q = entity.strip().lower() if entity else ""
        kw_q = keyword.strip().lower() if keyword else ""
        scope_list = _normalize_scopes(scope, scopes)
        scope_set = set(scope_list) if scope_list else None
        for item in self._facts.values():
            if status is not None:
                if item.status != status:
                    continue
            elif item.status == FactStatus.DELETED:
                continue
            if scope_set is not None and item.scope not in scope_set:
                continue
            if category is not None and item.category != category:
                continue
            if ent_q and ent_q not in item.entity.lower():
                continue
            if kw_q:
                hay = f"{item.entity} {item.key} {item.value} {item.note}".lower()
                if kw_q not in hay:
                    continue
            out.append(item)
        out.sort(key=lambda x: (x.pinned, x.updated_at), reverse=True)
        return out[: max(1, min(limit, 500))]

    async def update_fact(
        self,
        fact_id: str,
        *,
        value: Optional[str] = None,
        category: Optional[FactCategory] = None,
        cardinality: Optional[FactCardinality] = None,
        locked: Optional[bool] = None,
        pinned: Optional[bool] = None,
        note: Optional[str] = None,
        actor: str = "user",
    ) -> Optional[FactItem]:
        existing = self._facts.get(fact_id)
        if existing is None or existing.status == FactStatus.DELETED:
            return None
        if value is not None:
            _validate_no_secret(value, label="精确事实")
        if note is not None:
            _validate_no_secret(note, label="精确事实备注")

        now = datetime.now(timezone.utc)
        updated = existing.model_copy(
            update={
                "value": value.strip() if value is not None else existing.value,
                "category": category if category is not None else existing.category,
                "cardinality": cardinality if cardinality is not None else existing.cardinality,
                "locked": locked if locked is not None else (True if (value is not None and actor == "user") else existing.locked),
                "pinned": pinned if pinned is not None else existing.pinned,
                "note": note.strip() if note is not None else existing.note,
                "source": FactSource.USER_MANUAL if (value is not None and actor == "user") else existing.source,
                "updated_at": now,
            }
        )
        self._facts[fact_id] = updated
        self._record_rev(
            memory_type="fact",
            memory_id=fact_id,
            action="manual_update",
            before=existing.model_dump(mode="json"),
            after=updated.model_dump(mode="json"),
            actor=actor,
            reason="用户手动编辑精确事实",
        )
        return updated

    async def delete_fact(self, fact_id: str, *, actor: str = "user", reason: str = "") -> bool:
        existing = self._facts.get(fact_id)
        if existing is None or existing.status == FactStatus.DELETED:
            return False
        now = datetime.now(timezone.utc)
        self._facts[fact_id] = existing.model_copy(
            update={"status": FactStatus.DELETED, "valid_to": now, "updated_at": now}
        )
        # 级联关闭关联此原事实的待裁决冲突提案，避免残留孤儿冲突卡片
        for fid, item in list(self._facts.items()):
            if item.status == FactStatus.PENDING_REVIEW and item.conflict_with == fact_id:
                suffix = "关联原事实已删除，自动关闭待裁决冲突"
                next_note = f"{item.note}（{suffix}）" if item.note else suffix
                self._facts[fid] = item.model_copy(
                    update={"status": FactStatus.DELETED, "valid_to": now, "updated_at": now, "note": next_note}
                )
        self._record_rev(
            memory_type="fact",
            memory_id=fact_id,
            action="soft_delete",
            before=existing.model_dump(mode="json"),
            after=None,
            actor=actor,
            reason=reason or "软删除精确事实",
        )
        return True

    async def list_active_entities(
        self, *, scope: Optional[str] = None, scopes: Optional[Sequence[str]] = None
    ) -> list[str]:
        scope_list = _normalize_scopes(scope, scopes)
        scope_set = set(scope_list) if scope_list else None
        entities = {
            f.entity
            for f in self._facts.values()
            if f.status == FactStatus.ACTIVE and (scope_set is None or f.scope in scope_set)
        }
        return sorted(entities)

    async def list_conflicts(
        self,
        *,
        entity: Optional[str] = None,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
    ) -> list[ConflictItem]:
        ent_q = entity.strip().lower() if entity else ""
        scope_list = _normalize_scopes(scope, scopes)
        scope_set = set(scope_list) if scope_list else None
        proposals = [
            f
            for f in self._facts.values()
            if f.status == FactStatus.PENDING_REVIEW
            and (not ent_q or ent_q in f.entity.lower())
            and (scope_set is None or f.scope in scope_set)
        ]
        proposals.sort(key=lambda x: x.created_at, reverse=True)
        out: list[ConflictItem] = []
        for p in proposals:
            ex = (
                self._facts.get(p.conflict_with)
                if (p.conflict_with and p.conflict_with != L2_PROFILE_CONFLICT_REF)
                else None
            )
            if ex is not None and ex.status == FactStatus.DELETED:
                continue
            out.append(ConflictItem(proposal=p, existing=ex))
        return out

    async def create_conflict_proposal(
        self,
        *,
        entity: str,
        key: str,
        value: str,
        category: FactCategory = FactCategory.OTHER,
        scope: str = "global",
        source: FactSource = FactSource.AUTO_EXTRACTED,
        confidence: float = 0.8,
        conflict_with: Optional[str] = None,
        note: str = "",
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
    ) -> FactUpsertResult:
        clean_entity = entity.strip()
        clean_key = key.strip()
        clean_value = value.strip()
        clean_scope = scope.strip() or "global"
        clean_note = note.strip()
        if not clean_entity or not clean_key or not clean_value:
            raise ValueError("entity、key 与 value 均不能为空")
        _validate_no_secret(clean_value, clean_note, label="冲突提案")

        existing = (
            self._facts.get(conflict_with)
            if (conflict_with and conflict_with != L2_PROFILE_CONFLICT_REF)
            else None
        )
        for item in self._facts.values():
            if (
                item.status == FactStatus.PENDING_REVIEW
                and item.scope == clean_scope
                and (item.conflict_with or "") == (conflict_with or "")
                and item.entity.lower() == clean_entity.lower()
                and item.key.lower() == clean_key.lower()
                and item.value == clean_value
            ):
                return FactUpsertResult(
                    action="conflict_pending",
                    fact=item,
                    previous_fact=existing,
                    message="已存在相同的待审核冲突提案",
                )

        now = datetime.now(timezone.utc)
        proposal = FactItem(
            fact_id=f"fact_{uuid4().hex[:12]}",
            scope=clean_scope,
            category=category,
            entity=clean_entity,
            key=clean_key,
            value=clean_value,
            cardinality=FactCardinality.SINGLE,
            status=FactStatus.PENDING_REVIEW,
            source=source,
            locked=False,
            pinned=False,
            confidence=confidence,
            version=(existing.version + 1) if existing else 1,
            conflict_with=conflict_with,
            valid_from=now,
            source_session_id=source_session_id,
            source_run_id=source_run_id,
            note=clean_note or "检测到跨规则或跨画像潜在冲突，待人工确认",
            created_at=now,
            updated_at=now,
        )
        self._facts[proposal.fact_id] = proposal
        self._record_rev(
            memory_type="fact",
            memory_id=proposal.fact_id,
            action="conflict_pending",
            before=existing.model_dump(mode="json") if existing else None,
            after=proposal.model_dump(mode="json"),
            actor=source.value,
            reason=clean_note or "检测到跨规则或跨画像冲突",
        )
        return FactUpsertResult(
            action="conflict_pending",
            fact=proposal,
            previous_fact=existing,
            message="检测到与已有规则或核心画像冲突，已挂起为待审核提案",
        )

    async def resolve_conflict(
        self,
        proposal_fact_id: str,
        *,
        action: ConflictAction,
        reason: str = "",
    ) -> Optional[FactItem]:
        proposal = self._facts.get(proposal_fact_id)
        if proposal is None or proposal.status != FactStatus.PENDING_REVIEW:
            return None
        existing = (
            self._facts.get(proposal.conflict_with)
            if (proposal.conflict_with and proposal.conflict_with != L2_PROFILE_CONFLICT_REF)
            else None
        )
        now = datetime.now(timezone.utc)

        if action == ConflictAction.KEEP_OLD:
            self._facts[proposal_fact_id] = proposal.model_copy(
                update={"status": FactStatus.DELETED, "updated_at": now, "note": reason or "冲突裁决：保留旧值"}
            )
            self._record_rev(
                memory_type="fact",
                memory_id=proposal_fact_id,
                action="conflict_keep_old",
                before=proposal.model_dump(mode="json"),
                after=existing.model_dump(mode="json") if existing else None,
                actor="user",
                reason=reason or "裁决保留旧值",
            )
            return existing or self._facts[proposal_fact_id]

        if action == ConflictAction.ACCEPT_NEW:
            for fid, item in list(self._facts.items()):
                if (
                    item.scope == proposal.scope
                    and item.category == proposal.category
                    and item.entity.lower() == proposal.entity.lower()
                    and item.key.lower() == proposal.key.lower()
                    and item.status == FactStatus.ACTIVE
                    and item.cardinality == FactCardinality.SINGLE
                ):
                    self._facts[fid] = item.model_copy(
                        update={
                            "status": FactStatus.SUPERSEDED,
                            "valid_to": now,
                            "superseded_by": proposal_fact_id,
                            "updated_at": now,
                        }
                    )
            if (
                existing is not None
                and existing.fact_id in self._facts
                and self._facts[existing.fact_id].status == FactStatus.ACTIVE
                and self._facts[existing.fact_id].cardinality == FactCardinality.SINGLE
            ):
                self._facts[existing.fact_id] = self._facts[existing.fact_id].model_copy(
                    update={
                        "status": FactStatus.SUPERSEDED,
                        "valid_to": now,
                        "superseded_by": proposal_fact_id,
                        "updated_at": now,
                    }
                )
            if existing is not None:
                for fid, item in list(self._facts.items()):
                    if (
                        fid != proposal_fact_id
                        and item.status == FactStatus.PENDING_REVIEW
                        and item.conflict_with == existing.fact_id
                    ):
                        suffix = "原事实已被其他裁决取代，自动关闭旧提案"
                        next_note = f"{item.note}（{suffix}）" if item.note else suffix
                        self._facts[fid] = item.model_copy(
                            update={"status": FactStatus.DELETED, "valid_to": now, "updated_at": now, "note": next_note}
                        )
            accepted = proposal.model_copy(
                update={
                    "status": FactStatus.ACTIVE,
                    "source": FactSource.USER_MANUAL,
                    "locked": True,
                    "conflict_with": None,
                    "version": (existing.version + 1) if existing else proposal.version,
                    "valid_from": now,
                    "updated_at": now,
                }
            )
            self._facts[proposal_fact_id] = accepted
            self._record_rev(
                memory_type="fact",
                memory_id=accepted.fact_id,
                action="conflict_accept_new",
                before=existing.model_dump(mode="json") if existing else None,
                after=accepted.model_dump(mode="json"),
                actor="user",
                reason=reason or "裁决采纳新值并锁定",
            )
            return accepted

        if existing is not None:
            self._facts[existing.fact_id] = existing.model_copy(
                update={"cardinality": FactCardinality.MULTI, "updated_at": now}
            )
        kept_both = proposal.model_copy(
            update={
                "cardinality": FactCardinality.MULTI,
                "status": FactStatus.ACTIVE,
                "source": FactSource.USER_MANUAL,
                "locked": True,
                "conflict_with": None,
                "valid_from": now,
                "updated_at": now,
            }
        )
        self._facts[proposal_fact_id] = kept_both
        self._record_rev(
            memory_type="fact",
            memory_id=kept_both.fact_id,
            action="conflict_keep_both",
            before=existing.model_dump(mode="json") if existing else None,
            after=kept_both.model_dump(mode="json"),
            actor="user",
            reason=reason or "裁决改为多值共存",
        )
        return kept_both

    async def create_episode(
        self,
        *,
        title: str,
        summary: str,
        scope: str = "global",
        entities: Sequence[str] = (),
        tags: Sequence[str] = (),
        importance: int = 3,
        source_type: EpisodeSourceType = EpisodeSourceType.CHAT,
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        supersedes_id: Optional[str] = None,
        event_time: Optional[datetime] = None,
        embedding: Optional[list[float]] = None,
    ) -> EpisodeItem:
        clean_title = title.strip()
        clean_summary = summary.strip()
        if not clean_title or not clean_summary:
            raise ValueError("情景记忆的 title 和 summary 不能为空")
        _validate_no_secret(clean_title, clean_summary, label="情景记忆")

        now = datetime.now(timezone.utc)
        if supersedes_id and supersedes_id in self._episodes:
            old_ep = self._episodes[supersedes_id]
            self._episodes[supersedes_id] = old_ep.model_copy(
                update={"status": EpisodeStatus.OUTDATED, "updated_at": now}
            )

        ep = EpisodeItem(
            episode_id=f"ep_{uuid4().hex[:12]}",
            scope=scope.strip() or "global",
            title=clean_title,
            summary=clean_summary,
            entities=list(dict.fromkeys(e.strip() for e in entities if e and e.strip())),
            tags=list(dict.fromkeys(t.strip() for t in tags if t and t.strip())),
            importance=max(1, min(importance, 5)),
            status=EpisodeStatus.ACTIVE,
            source_type=source_type,
            source_session_id=source_session_id,
            source_run_id=source_run_id,
            supersedes_id=supersedes_id,
            event_time=event_time or now,
            has_embedding=embedding is not None,
            created_at=now,
            updated_at=now,
        )
        self._episodes[ep.episode_id] = ep
        if embedding is not None:
            self._episode_embeddings[ep.episode_id] = list(embedding)
        self._record_rev(
            memory_type="episode",
            memory_id=ep.episode_id,
            action="create",
            before=None,
            after=ep.model_dump(mode="json"),
            actor=source_type.value,
            reason=f"新增情景记忆：{clean_title[:60]}",
        )
        return ep

    async def get_episode(self, episode_id: str) -> Optional[EpisodeItem]:
        return self._episodes.get(episode_id)

    async def list_episodes(
        self,
        *,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        status: Optional[EpisodeStatus] = EpisodeStatus.ACTIVE,
        entity: Optional[str] = None,
        limit: int = 50,
    ) -> list[EpisodeItem]:
        ent_q = entity.strip().lower() if entity else ""
        scope_list = _normalize_scopes(scope, scopes)
        scope_set = set(scope_list) if scope_list else None
        out: list[EpisodeItem] = []
        for ep in self._episodes.values():
            if status is not None:
                if ep.status != status:
                    continue
            elif ep.status == EpisodeStatus.DELETED:
                continue
            if scope_set is not None and ep.scope not in scope_set:
                continue
            if ent_q:
                hay = f"{ep.title} {ep.summary} {' '.join(ep.entities)}".lower()
                if ent_q not in hay:
                    continue
            out.append(ep)
        out.sort(key=lambda x: x.event_time, reverse=True)
        return out[: max(1, min(limit, 200))]

    async def update_episode(
        self,
        episode_id: str,
        *,
        title: Optional[str] = None,
        summary: Optional[str] = None,
        entities: Optional[list[str]] = None,
        tags: Optional[list[str]] = None,
        importance: Optional[int] = None,
        status: Optional[EpisodeStatus] = None,
        event_time: Optional[datetime] = None,
        embedding: Optional[list[float]] = None,
        actor: str = "user",
    ) -> Optional[EpisodeItem]:
        existing = self._episodes.get(episode_id)
        if existing is None or existing.status == EpisodeStatus.DELETED:
            return None

        new_title = title.strip() if title is not None else existing.title
        new_summary = summary.strip() if summary is not None else existing.summary
        _validate_no_secret(new_title, new_summary, label="情景记忆")

        now = datetime.now(timezone.utc)
        if embedding is not None:
            self._episode_embeddings[episode_id] = list(embedding)
        updated = existing.model_copy(
            update={
                "title": new_title,
                "summary": new_summary,
                "entities": list(dict.fromkeys(e.strip() for e in entities if e and e.strip()))
                if entities is not None
                else existing.entities,
                "tags": list(dict.fromkeys(t.strip() for t in tags if t and t.strip()))
                if tags is not None
                else existing.tags,
                "importance": max(1, min(importance, 5)) if importance is not None else existing.importance,
                "status": status if status is not None else existing.status,
                "event_time": event_time if event_time is not None else existing.event_time,
                "has_embedding": episode_id in self._episode_embeddings,
                "updated_at": now,
            }
        )
        self._episodes[episode_id] = updated
        self._record_rev(
            memory_type="episode",
            memory_id=episode_id,
            action="update",
            before=existing.model_dump(mode="json"),
            after=updated.model_dump(mode="json"),
            actor=actor,
            reason="更新情景记忆并同步刷新检索索引",
        )
        return updated

    async def delete_episode(self, episode_id: str, *, actor: str = "user", reason: str = "") -> bool:
        existing = self._episodes.get(episode_id)
        if existing is None or existing.status == EpisodeStatus.DELETED:
            return False
        now = datetime.now(timezone.utc)
        self._episodes[episode_id] = existing.model_copy(
            update={"status": EpisodeStatus.DELETED, "updated_at": now}
        )
        self._record_rev(
            memory_type="episode",
            memory_id=episode_id,
            action="soft_delete",
            before=existing.model_dump(mode="json"),
            after=None,
            actor=actor,
            reason=reason or "软删除情景记忆",
        )
        return True

    async def search_episodes(
        self,
        *,
        query: str = "",
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        preferred_scope: Optional[str] = None,
        entities: Sequence[str] = (),
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        include_outdated: bool = False,
        limit: int = 10,
        query_embedding: Optional[list[float]] = None,
    ) -> list[ScoredEpisode]:
        scope_list = _normalize_scopes(scope, scopes)
        scope_set = set(scope_list) if scope_list else None
        candidates = [
            (ep, self._episode_embeddings.get(ep.episode_id))
            for ep in self._episodes.values()
            if scope_set is None or ep.scope in scope_set
        ]
        return _score_episode_candidates(
            candidates,
            query=query,
            query_embedding=query_embedding,
            target_entities=entities,
            date_from=date_from,
            date_to=date_to,
            include_outdated=include_outdated,
            limit=limit,
            preferred_scope=preferred_scope,
        )

    async def record_episode_access(self, episode_ids: Sequence[str]) -> None:
        now = datetime.now(timezone.utc)
        for eid in episode_ids:
            ep = self._episodes.get(eid)
            if ep is not None:
                self._episodes[eid] = ep.model_copy(
                    update={"access_count": ep.access_count + 1, "last_accessed_at": now}
                )

    async def list_revisions(
        self,
        *,
        memory_type: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[MemoryRevisionItem]:
        out = [
            r
            for r in self._revisions
            if (memory_type is None or r.memory_type == memory_type)
            and (memory_id is None or r.memory_id == memory_id)
        ]
        out.sort(key=lambda x: x.created_at, reverse=True)
        return out[: max(1, min(limit, 200))]

    async def get_counts(self) -> dict[str, int]:
        active_facts = [f for f in self._facts.values() if f.status == FactStatus.ACTIVE]
        pending_conflicts = sum(
            1
            for f in self._facts.values()
            if f.status == FactStatus.PENDING_REVIEW
            and not (
                f.conflict_with
                and f.conflict_with in self._facts
                and self._facts[f.conflict_with].status == FactStatus.DELETED
            )
        )
        return {
            "active_facts": len(active_facts),
            "locked_facts": sum(1 for f in active_facts if f.locked),
            "pending_conflicts": pending_conflicts,
            "active_episodes": sum(1 for e in self._episodes.values() if e.status == EpisodeStatus.ACTIVE),
        }
