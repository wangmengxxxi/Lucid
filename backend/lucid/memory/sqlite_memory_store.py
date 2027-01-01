"""SQLite 版四层记忆持久化仓储（WAL + 部分唯一索引 + FTS5 全文 + sqlite-vec 近邻检索）。

特性与 PostgreSQL / InMemory 完全对齐：
- L3 精确事实：4 级权威裁决矩阵、locked 防覆写、单值互斥部分唯一约束、pending_review 冲突挂起与三选一裁决、软删级联关冲突；
- L4 情景历史：FTS5 BM25（基于 2-gram 词串支持中文）+ sqlite-vec vec0 KNN 向量检索；
- 维度变化或扩展不可用时，自动保留 embedding_blob 并平滑降级到余弦/词法检索，零崩溃；
- 全链路写入前敏感凭据拦截 + lucid_memory_revisions 修订审计。
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
from typing import Any, Optional, Sequence
from uuid import uuid4

from lucid.config import (
    SQLiteDatabaseManager,
    dt_to_iso,
    iso_to_dt,
    json_dumps,
    json_loads,
    pack_embedding,
    unpack_embedding,
)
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

from .memory_store import (
    L2_PROFILE_CONFLICT_REF,
    _SOURCE_AUTHORITY,
    _decide_single_conflict,
    _normalize_scopes,
    _score_episode_candidates,
    _validate_no_secret,
)
from .tokenizer import build_search_tokens_text, extract_tokens

logger = logging.getLogger("lucid.memory.sqlite")

_FTS_SAFE_RE = re.compile(r"[^\w\u4e00-\u9fff]+")


def _build_fts_query(raw_query: str, *, max_terms: int = 24) -> str:
    """将用户输入安全转为 FTS5 MATCH 表达式，彻底规避特殊操作符语法异常。"""
    tokens = extract_tokens(raw_query)
    cleaned: list[str] = []
    seen: set[str] = set()
    for tok in sorted(tokens, key=lambda t: (-len(t), t)):
        safe = _FTS_SAFE_RE.sub("", tok).strip()
        if not safe or safe in seen:
            continue
        seen.add(safe)
        cleaned.append(f'"{safe}"')
        if len(cleaned) >= max_terms:
            break
    return " OR ".join(cleaned)


class SqliteMemoryStore:
    """基于 SQLite（FTS5 + sqlite-vec）的 L3/L4 记忆持久化仓储。"""

    def __init__(
        self,
        db: SQLiteDatabaseManager,
        *,
        fts5_enabled: Optional[bool] = None,
        sqlite_vec_enabled: Optional[bool] = None,
    ) -> None:
        self._db = db
        self.fts5_enabled: bool = db.fts5_enabled if fts5_enabled is None else fts5_enabled
        self.sqlite_vec_enabled: bool = (
            db.sqlite_vec_enabled if sqlite_vec_enabled is None else sqlite_vec_enabled
        )
        self.pg_trgm_enabled: bool = False
        self.pgvector_enabled: bool = False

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
        now_iso = dt_to_iso(now)

        async with self._db.transaction() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM lucid_facts
                WHERE scope = ? AND category = ?
                  AND LOWER(entity) = LOWER(?) AND LOWER(key) = LOWER(?)
                  AND status = 'active'
                ORDER BY version DESC, updated_at DESC
                """,
                (clean_scope, category.value, clean_entity, clean_key),
            )
            active_rows = [dict(r) for r in await cur.fetchall()]
            active_items = [self._row_to_fact(r) for r in active_rows]
            if active_items:
                clean_entity = active_items[0].entity
                clean_key = active_items[0].key

            effective_card = cardinality
            if any(item.cardinality == FactCardinality.MULTI for item in active_items):
                effective_card = FactCardinality.MULTI

            if effective_card == FactCardinality.MULTI:
                for item in active_items:
                    if item.value == clean_value:
                        return FactUpsertResult(
                            action="unchanged", fact=item, message="相同多值事实已存在"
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
                return FactUpsertResult(action="appended", fact=new_fact, message="已追加多值事实")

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
                    new_src = source if higher_auth else existing.source
                    u_cur = await conn.execute(
                        """
                        UPDATE lucid_facts
                        SET locked = ?, pinned = ?, source = ?, updated_at = ?
                        WHERE fact_id = ?
                        RETURNING *
                        """,
                        (
                            1 if need_lock else 0,
                            1 if need_pin else 0,
                            new_src.value,
                            now_iso,
                            existing.fact_id,
                        ),
                    )
                    u_row = await u_cur.fetchone()
                    updated = self._row_to_fact(dict(u_row)) if u_row else existing
                    return FactUpsertResult(
                        action="unchanged", fact=updated, message="值未变化，已同步锁定/权威标记"
                    )
                return FactUpsertResult(action="unchanged", fact=existing, message="事实未变化")

            decision = _decide_single_conflict(existing, source, force_override=force_override)
            if decision == "conflict":
                p_cur = await conn.execute(
                    """
                    SELECT * FROM lucid_facts
                    WHERE status = 'pending_review' AND conflict_with = ? AND value = ?
                    LIMIT 1
                    """,
                    (existing.fact_id, clean_value),
                )
                dup_row = await p_cur.fetchone()
                if dup_row is not None:
                    return FactUpsertResult(
                        action="conflict_pending",
                        fact=self._row_to_fact(dict(dup_row)),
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

            new_id = f"fact_{uuid4().hex[:12]}"
            old_cur = await conn.execute(
                """
                UPDATE lucid_facts
                SET status = 'superseded', valid_to = ?, superseded_by = ?, updated_at = ?
                WHERE fact_id = ?
                RETURNING *
                """,
                (now_iso, new_id, now_iso, existing.fact_id),
            )
            old_row = await old_cur.fetchone()
            old_superseded = self._row_to_fact(dict(old_row)) if old_row else existing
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
            await self._insert_revision_tx(
                conn,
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
        row = await self._db.fetch_one("SELECT * FROM lucid_facts WHERE fact_id = ?", (fact_id,))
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
            clauses.append("status = ?")
            params.append(status.value)
        else:
            clauses.append("status <> 'deleted'")
        scope_list = _normalize_scopes(scope, scopes)
        if scope_list:
            placeholders = ",".join("?" for _ in scope_list)
            clauses.append(f"scope IN ({placeholders})")
            params.extend(scope_list)
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if entity and entity.strip():
            clauses.append("LOWER(entity) LIKE LOWER(?)")
            params.append(f"%{entity.strip()}%")
        if keyword and keyword.strip():
            kw = f"%{keyword.strip()}%"
            clauses.append(
                "(LOWER(entity) LIKE LOWER(?) OR LOWER(key) LIKE LOWER(?) "
                "OR LOWER(value) LIKE LOWER(?) OR LOWER(note) LIKE LOWER(?))"
            )
            params.extend([kw, kw, kw, kw])
        where_sql = " AND ".join(clauses) if clauses else "1=1"
        params.append(max(1, min(limit, 500)))
        rows = await self._db.fetch_all(
            f"""
            SELECT * FROM lucid_facts
            WHERE {where_sql}
            ORDER BY pinned DESC, updated_at DESC
            LIMIT ?
            """,
            params,
        )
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
        if value is not None:
            _validate_no_secret(value, label="精确事实")
        if note is not None:
            _validate_no_secret(note, label="精确事实备注")

        now_iso = dt_to_iso(datetime.now(timezone.utc))
        async with self._db.transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM lucid_facts WHERE fact_id = ? AND status <> 'deleted'",
                (fact_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            existing = self._row_to_fact(dict(row))
            next_value = value.strip() if value is not None else existing.value
            next_category = category if category is not None else existing.category
            next_card = cardinality if cardinality is not None else existing.cardinality
            next_locked = (
                locked
                if locked is not None
                else (True if (value is not None and actor == "user") else existing.locked)
            )
            next_pinned = pinned if pinned is not None else existing.pinned
            next_note = note.strip() if note is not None else existing.note
            next_source = (
                FactSource.USER_MANUAL if (value is not None and actor == "user") else existing.source
            )
            u_cur = await conn.execute(
                """
                UPDATE lucid_facts
                SET value = ?, category = ?, cardinality = ?, locked = ?, pinned = ?,
                    note = ?, source = ?, updated_at = ?
                WHERE fact_id = ?
                RETURNING *
                """,
                (
                    next_value,
                    next_category.value,
                    next_card.value,
                    1 if next_locked else 0,
                    1 if next_pinned else 0,
                    next_note,
                    next_source.value,
                    now_iso,
                    fact_id,
                ),
            )
            updated = self._row_to_fact(dict(await u_cur.fetchone()))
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
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        async with self._db.transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM lucid_facts WHERE fact_id = ? AND status <> 'deleted'",
                (fact_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return False
            existing = self._row_to_fact(dict(row))
            await conn.execute(
                """
                UPDATE lucid_facts
                SET status = 'deleted', valid_to = ?, updated_at = ?
                WHERE fact_id = ?
                """,
                (now_iso, now_iso, fact_id),
            )
            # 级联关闭关联此原事实的待裁决冲突提案，避免残留孤儿冲突卡片
            suffix = "关联原事实已删除，自动关闭待裁决冲突"
            p_cur = await conn.execute(
                "SELECT fact_id, note FROM lucid_facts WHERE status = 'pending_review' AND conflict_with = ?",
                (fact_id,),
            )
            for p_row in await p_cur.fetchall():
                cur_note = str(p_row["note"] or "")
                next_note = f"{cur_note}（{suffix}）" if cur_note else suffix
                await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET status = 'deleted', valid_to = ?, updated_at = ?, note = ?
                    WHERE fact_id = ?
                    """,
                    (now_iso, now_iso, next_note, p_row["fact_id"]),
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
        if scope_list:
            placeholders = ",".join("?" for _ in scope_list)
            rows = await self._db.fetch_all(
                f"SELECT DISTINCT entity FROM lucid_facts WHERE status = 'active' AND scope IN ({placeholders}) ORDER BY entity ASC",
                scope_list,
            )
        else:
            rows = await self._db.fetch_all(
                "SELECT DISTINCT entity FROM lucid_facts WHERE status = 'active' ORDER BY entity ASC"
            )
        return [str(r["entity"]) for r in rows]

    # ---------- Conflicts ----------

    async def list_conflicts(
        self,
        *,
        entity: Optional[str] = None,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
    ) -> list[ConflictItem]:
        clauses = ["status = 'pending_review'"]
        params: list[Any] = []
        if entity and entity.strip():
            clauses.append("LOWER(entity) LIKE LOWER(?)")
            params.append(f"%{entity.strip()}%")
        scope_list = _normalize_scopes(scope, scopes)
        if scope_list:
            placeholders = ",".join("?" for _ in scope_list)
            clauses.append(f"scope IN ({placeholders})")
            params.extend(scope_list)
        where_sql = " AND ".join(clauses)
        proposal_rows = await self._db.fetch_all(
            f"SELECT * FROM lucid_facts WHERE {where_sql} ORDER BY created_at DESC",
            params,
        )
        proposals = [self._row_to_fact(r) for r in proposal_rows]
        ref_ids = list(
            dict.fromkeys(
                p.conflict_with
                for p in proposals
                if p.conflict_with and p.conflict_with != L2_PROFILE_CONFLICT_REF
            )
        )
        existing_map: dict[str, FactItem] = {}
        if ref_ids:
            placeholders = ",".join("?" for _ in ref_ids)
            ex_rows = await self._db.fetch_all(
                f"SELECT * FROM lucid_facts WHERE fact_id IN ({placeholders})",
                ref_ids,
            )
            for r in ex_rows:
                item = self._row_to_fact(r)
                existing_map[item.fact_id] = item
        out: list[ConflictItem] = []
        for p in proposals:
            ex = existing_map.get(p.conflict_with) if p.conflict_with else None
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

        now = datetime.now(timezone.utc)
        async with self._db.transaction() as conn:
            existing: Optional[FactItem] = None
            if conflict_with and conflict_with != L2_PROFILE_CONFLICT_REF:
                ex_cur = await conn.execute(
                    "SELECT * FROM lucid_facts WHERE fact_id = ?", (conflict_with,)
                )
                ex_row = await ex_cur.fetchone()
                if ex_row is not None:
                    existing = self._row_to_fact(dict(ex_row))
            d_cur = await conn.execute(
                """
                SELECT * FROM lucid_facts
                WHERE status = 'pending_review'
                  AND scope = ?
                  AND COALESCE(conflict_with, '') = ?
                  AND LOWER(entity) = LOWER(?)
                  AND LOWER(key) = LOWER(?)
                  AND value = ?
                LIMIT 1
                """,
                (clean_scope, conflict_with or "", clean_entity, clean_key, clean_value),
            )
            dup = await d_cur.fetchone()
            if dup is not None:
                return FactUpsertResult(
                    action="conflict_pending",
                    fact=self._row_to_fact(dict(dup)),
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
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        async with self._db.transaction() as conn:
            p_cur = await conn.execute(
                "SELECT * FROM lucid_facts WHERE fact_id = ? AND status = 'pending_review'",
                (proposal_fact_id,),
            )
            p_row = await p_cur.fetchone()
            if p_row is None:
                return None
            proposal = self._row_to_fact(dict(p_row))

            existing: Optional[FactItem] = None
            if proposal.conflict_with and proposal.conflict_with != L2_PROFILE_CONFLICT_REF:
                e_cur = await conn.execute(
                    "SELECT * FROM lucid_facts WHERE fact_id = ?", (proposal.conflict_with,)
                )
                e_row = await e_cur.fetchone()
                if e_row is not None:
                    existing = self._row_to_fact(dict(e_row))

            if action == ConflictAction.KEEP_OLD:
                d_cur = await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET status = 'deleted', updated_at = ?, note = ?
                    WHERE fact_id = ?
                    RETURNING *
                    """,
                    (now_iso, reason or "冲突裁决：保留旧值", proposal_fact_id),
                )
                deleted_prop = self._row_to_fact(dict(await d_cur.fetchone()))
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
                return existing or deleted_prop

            if action == ConflictAction.ACCEPT_NEW:
                await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET status = 'superseded', valid_to = ?, superseded_by = ?, updated_at = ?
                    WHERE scope = ? AND category = ?
                      AND LOWER(entity) = LOWER(?) AND LOWER(key) = LOWER(?)
                      AND status = 'active' AND cardinality = 'single'
                    """,
                    (
                        now_iso,
                        proposal_fact_id,
                        now_iso,
                        proposal.scope,
                        proposal.category.value,
                        proposal.entity,
                        proposal.key,
                    ),
                )
                if existing is not None:
                    await conn.execute(
                        """
                        UPDATE lucid_facts
                        SET status = 'superseded', valid_to = ?, superseded_by = ?, updated_at = ?
                        WHERE fact_id = ? AND status = 'active' AND cardinality = 'single'
                        """,
                        (now_iso, proposal_fact_id, now_iso, existing.fact_id),
                    )
                    # 关闭挂在同一原事实上的其他旧待审核提案
                    suffix = "原事实已被其他裁决取代，自动关闭旧提案"
                    s_cur = await conn.execute(
                        """
                        SELECT fact_id, note FROM lucid_facts
                        WHERE fact_id <> ? AND status = 'pending_review' AND conflict_with = ?
                        """,
                        (proposal_fact_id, existing.fact_id),
                    )
                    for s_row in await s_cur.fetchall():
                        cur_note = str(s_row["note"] or "")
                        next_note = f"{cur_note}（{suffix}）" if cur_note else suffix
                        await conn.execute(
                            """
                            UPDATE lucid_facts
                            SET status = 'deleted', valid_to = ?, updated_at = ?, note = ?
                            WHERE fact_id = ?
                            """,
                            (now_iso, now_iso, next_note, s_row["fact_id"]),
                        )
                next_ver = (existing.version + 1) if existing else proposal.version
                a_cur = await conn.execute(
                    """
                    UPDATE lucid_facts
                    SET status = 'active', source = 'user_manual', locked = 1,
                        conflict_with = NULL, version = ?, valid_from = ?, updated_at = ?
                    WHERE fact_id = ?
                    RETURNING *
                    """,
                    (next_ver, now_iso, now_iso, proposal_fact_id),
                )
                accepted = self._row_to_fact(dict(await a_cur.fetchone()))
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

            # KEEP_BOTH: 双方转为多值共存
            if existing is not None:
                await conn.execute(
                    "UPDATE lucid_facts SET cardinality = 'multi', updated_at = ? WHERE fact_id = ?",
                    (now_iso, existing.fact_id),
                )
            b_cur = await conn.execute(
                """
                UPDATE lucid_facts
                SET cardinality = 'multi', status = 'active', source = 'user_manual',
                    locked = 1, conflict_with = NULL, valid_from = ?, updated_at = ?
                WHERE fact_id = ?
                RETURNING *
                """,
                (now_iso, now_iso, proposal_fact_id),
            )
            kept_both = self._row_to_fact(dict(await b_cur.fetchone()))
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
        search_tokens = build_search_tokens_text(
            clean_title, clean_summary, " ".join(clean_entities), " ".join(clean_tags)
        )
        ep_id = f"ep_{uuid4().hex[:12]}"
        now = datetime.now(timezone.utc)
        now_iso = dt_to_iso(now)
        ev_iso = dt_to_iso(event_time or now)
        emb_blob = pack_embedding(embedding) if embedding else None
        emb_dim = len(embedding) if embedding else None
        vec_ready = await self._db.ensure_vec_table(emb_dim) if emb_dim else False

        async with self._db.transaction() as conn:
            if supersedes_id:
                await conn.execute(
                    "UPDATE lucid_episodes SET status = 'outdated', updated_at = ? WHERE episode_id = ?",
                    (now_iso, supersedes_id),
                )
            cur = await conn.execute(
                """
                INSERT INTO lucid_episodes (
                    episode_id, scope, title, summary, entities, tags, importance,
                    status, source_type, source_session_id, source_run_id, supersedes_id,
                    event_time, search_tokens, embedding_blob, embedding_dim,
                    access_count, last_accessed_at, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)
                RETURNING *
                """,
                (
                    ep_id,
                    scope.strip() or "global",
                    clean_title,
                    clean_summary,
                    json_dumps(clean_entities),
                    json_dumps(clean_tags),
                    max(1, min(importance, 5)),
                    source_type.value,
                    source_session_id,
                    source_run_id,
                    supersedes_id,
                    ev_iso,
                    search_tokens,
                    emb_blob,
                    emb_dim,
                    now_iso,
                    now_iso,
                ),
            )
            ep = self._row_to_episode(dict(await cur.fetchone()))
            if self.fts5_enabled:
                await self._upsert_fts_tx(conn, ep_id, search_tokens)
            if vec_ready and emb_blob is not None:
                await self._upsert_vec_tx(conn, ep_id, emb_blob)
            await self._insert_revision_tx(
                conn,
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
        row = await self._db.fetch_one(
            "SELECT * FROM lucid_episodes WHERE episode_id = ?", (episode_id,)
        )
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
            clauses.append("status = ?")
            params.append(status.value)
        else:
            clauses.append("status <> 'deleted'")
        scope_list = _normalize_scopes(scope, scopes)
        if scope_list:
            placeholders = ",".join("?" for _ in scope_list)
            clauses.append(f"scope IN ({placeholders})")
            params.extend(scope_list)
        if entity and entity.strip():
            ent_q = f"%{entity.strip()}%"
            clauses.append(
                "(LOWER(title) LIKE LOWER(?) OR LOWER(summary) LIKE LOWER(?) OR LOWER(entities) LIKE LOWER(?))"
            )
            params.extend([ent_q, ent_q, ent_q])
        where_sql = " AND ".join(clauses) if clauses else "1=1"
        params.append(max(1, min(limit, 200)))
        rows = await self._db.fetch_all(
            f"SELECT * FROM lucid_episodes WHERE {where_sql} ORDER BY event_time DESC LIMIT ?",
            params,
        )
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
        vec_ready = False
        emb_blob: Optional[bytes] = None
        emb_dim: Optional[int] = None
        if embedding is not None:
            emb_blob = pack_embedding(embedding)
            emb_dim = len(embedding)
            vec_ready = await self._db.ensure_vec_table(emb_dim)

        now_iso = dt_to_iso(datetime.now(timezone.utc))
        async with self._db.transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM lucid_episodes WHERE episode_id = ? AND status <> 'deleted'",
                (episode_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            row_dict = dict(row)
            existing = self._row_to_episode(row_dict)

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
            new_search_tokens = build_search_tokens_text(
                new_title, new_summary, " ".join(new_entities), " ".join(new_tags)
            )
            next_blob = emb_blob if emb_blob is not None else row_dict.get("embedding_blob")
            next_dim = emb_dim if emb_dim is not None else row_dict.get("embedding_dim")

            u_cur = await conn.execute(
                """
                UPDATE lucid_episodes
                SET title = ?, summary = ?, entities = ?, tags = ?, importance = ?,
                    status = ?, event_time = ?, search_tokens = ?,
                    embedding_blob = ?, embedding_dim = ?, updated_at = ?
                WHERE episode_id = ?
                RETURNING *
                """,
                (
                    new_title,
                    new_summary,
                    json_dumps(new_entities),
                    json_dumps(new_tags),
                    new_importance,
                    new_status.value,
                    dt_to_iso(new_event_time),
                    new_search_tokens,
                    next_blob,
                    next_dim,
                    now_iso,
                    episode_id,
                ),
            )
            updated = self._row_to_episode(dict(await u_cur.fetchone()))
            if self.fts5_enabled:
                if new_status == EpisodeStatus.DELETED:
                    await conn.execute("DELETE FROM lucid_episodes_fts WHERE episode_id = ?", (episode_id,))
                else:
                    await self._upsert_fts_tx(conn, episode_id, new_search_tokens)
            if emb_blob is not None:
                if vec_ready and new_status != EpisodeStatus.DELETED:
                    await self._upsert_vec_tx(conn, episode_id, emb_blob)
                elif self._db.vec_dimension is not None:
                    # 维度改变或软删时，清除旧 vec0 行防止返回过期向量
                    await conn.execute(
                        "DELETE FROM lucid_episodes_vec WHERE episode_id = ?", (episode_id,)
                    )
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
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        async with self._db.transaction() as conn:
            cur = await conn.execute(
                "SELECT * FROM lucid_episodes WHERE episode_id = ? AND status <> 'deleted'",
                (episode_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return False
            existing = self._row_to_episode(dict(row))
            await conn.execute(
                "UPDATE lucid_episodes SET status = 'deleted', updated_at = ? WHERE episode_id = ?",
                (now_iso, episode_id),
            )
            if self.fts5_enabled:
                await conn.execute("DELETE FROM lucid_episodes_fts WHERE episode_id = ?", (episode_id,))
            if self.sqlite_vec_enabled and self._db.vec_dimension is not None:
                await conn.execute("DELETE FROM lucid_episodes_vec WHERE episode_id = ?", (episode_id,))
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
        scope_list = _normalize_scopes(scope, scopes)
        base_clauses = ["e.status <> 'deleted'"]
        base_params: list[Any] = []
        if scope_list:
            placeholders = ",".join("?" for _ in scope_list)
            base_clauses.append(f"e.scope IN ({placeholders})")
            base_params.extend(scope_list)
        if date_from is not None:
            base_clauses.append("e.event_time >= ?")
            base_params.append(dt_to_iso(date_from))
        if date_to is not None:
            base_clauses.append("e.event_time <= ?")
            base_params.append(dt_to_iso(date_to))
        base_where = " AND ".join(base_clauses)

        candidate_rows: dict[str, dict[str, Any]] = {}

        # 1) FTS5 BM25 候选召回（2-gram 词串支撑中文 + 英文）
        q_norm = query.strip()
        if self.fts5_enabled and q_norm:
            fts_query = _build_fts_query(q_norm)
            if fts_query:
                try:
                    fts_rows = await self._db.fetch_all(
                        f"""
                        SELECT e.*, bm25(lucid_episodes_fts) AS fts_rank
                        FROM lucid_episodes_fts
                        JOIN lucid_episodes e ON e.episode_id = lucid_episodes_fts.episode_id
                        WHERE lucid_episodes_fts MATCH ? AND {base_where}
                        ORDER BY fts_rank ASC
                        LIMIT 40
                        """,
                        (fts_query, *base_params),
                    )
                    for r in fts_rows:
                        candidate_rows[str(r["episode_id"])] = r
                except Exception as exc:
                    logger.warning("SQLite FTS5 查询降级为常规扫描: %s", exc)

        # 2) sqlite-vec vec0 KNN 近邻候选召回（distance_metric=cosine）
        vec_searched = False
        vec_postfilter_starved = False
        if query_embedding and self.sqlite_vec_enabled and self._db.vec_dimension == len(query_embedding):
            try:
                q_blob = pack_embedding(query_embedding)
                vec_hits = await self._db.fetch_all(
                    """
                    SELECT episode_id, distance
                    FROM lucid_episodes_vec
                    WHERE embedding MATCH ? AND k = 40
                    ORDER BY distance ASC
                    """,
                    (q_blob,),
                )
                hit_ids = [str(h["episode_id"]) for h in vec_hits]
                v_rows: list[dict[str, Any]] = []
                if hit_ids:
                    placeholders = ",".join("?" for _ in hit_ids)
                    v_rows = await self._db.fetch_all(
                        f"SELECT e.* FROM lucid_episodes e WHERE e.episode_id IN ({placeholders}) AND {base_where}",
                        (*hit_ids, *base_params),
                    )
                    for r in v_rows:
                        candidate_rows[str(r["episode_id"])] = r
                # 若全局 Top-40 已打满但按 scope/时间过滤后不足 limit，自动补扫避免小众项目召回饿死
                if len(vec_hits) >= 40 and len(v_rows) < max(1, limit):
                    vec_postfilter_starved = True
                vec_searched = True
            except Exception as exc:
                logger.warning("sqlite-vec KNN 检索降级为 BLOB 余弦/词法扫描: %s", exc)

        # 3) 兜底与维度变更平滑降级：空查询、未命中、后置过滤饿死、或向量维度不匹配时扫描最近 200 条
        need_fallback = (
            not candidate_rows
            or not q_norm
            or vec_postfilter_starved
            or (bool(query_embedding) and not vec_searched)
            or (not self.fts5_enabled)
        )
        if need_fallback:
            fb_rows = await self._db.fetch_all(
                f"SELECT e.* FROM lucid_episodes e WHERE {base_where} ORDER BY e.event_time DESC LIMIT 200",
                base_params,
            )
            for r in fb_rows:
                candidate_rows.setdefault(str(r["episode_id"]), r)

        # 4) 补全演进链后继与前驱节点（最多 3 跳），确保 supersedes_id 多跳主题继承不断链
        if candidate_rows:
            frontier = set(candidate_rows.keys())
            for _ in range(3):
                if not frontier:
                    break
                ph = ",".join("?" for _ in frontier)
                related = await self._db.fetch_all(
                    f"SELECT e.* FROM lucid_episodes e WHERE e.supersedes_id IN ({ph}) AND {base_where}",
                    (*frontier, *base_params),
                )
                anc_ids = {
                    str(r["supersedes_id"])
                    for r in candidate_rows.values()
                    if r.get("supersedes_id") and str(r["supersedes_id"]) not in candidate_rows
                }
                if anc_ids:
                    aph = ",".join("?" for _ in anc_ids)
                    anc_clauses = [f"e.episode_id IN ({aph})", "e.status <> 'deleted'"]
                    anc_params: list[Any] = list(anc_ids)
                    if scope_list:
                        sph = ",".join("?" for _ in scope_list)
                        anc_clauses.append(f"e.scope IN ({sph})")
                        anc_params.extend(scope_list)
                    anc_rows = await self._db.fetch_all(
                        f"SELECT e.* FROM lucid_episodes e WHERE {' AND '.join(anc_clauses)}",
                        anc_params,
                    )
                    related.extend(anc_rows)
                next_frontier: set[str] = set()
                for r in related:
                    eid = str(r["episode_id"])
                    if eid not in candidate_rows:
                        candidate_rows[eid] = r
                        next_frontier.add(eid)
                frontier = next_frontier

        candidates = [
            (self._row_to_episode(r), unpack_embedding(r.get("embedding_blob")))
            for r in candidate_rows.values()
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
        now_iso = dt_to_iso(datetime.now(timezone.utc))
        placeholders = ",".join("?" for _ in clean_ids)
        await self._db.execute_write(
            f"""
            UPDATE lucid_episodes
            SET access_count = access_count + 1, last_accessed_at = ?
            WHERE episode_id IN ({placeholders})
            """,
            (now_iso, *clean_ids),
        )

    # ---------- Revisions & Counts ----------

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
            clauses.append("memory_type = ?")
            params.append(memory_type)
        if memory_id:
            clauses.append("memory_id = ?")
            params.append(memory_id)
        where_sql = " AND ".join(clauses) if clauses else "1=1"
        params.append(max(1, min(limit, 200)))
        rows = await self._db.fetch_all(
            f"SELECT * FROM lucid_memory_revisions WHERE {where_sql} ORDER BY created_at DESC LIMIT ?",
            params,
        )
        return [
            MemoryRevisionItem(
                revision_id=r["revision_id"],
                memory_type=r["memory_type"],
                memory_id=r["memory_id"],
                action=r["action"],
                before_snapshot=json_loads(r["before_snapshot"], None),
                after_snapshot=json_loads(r["after_snapshot"], None),
                actor=r["actor"],
                reason=r["reason"],
                created_at=iso_to_dt(r["created_at"]) or datetime.now(timezone.utc),
            )
            for r in rows
        ]

    async def get_counts(self) -> dict[str, int]:
        row = await self._db.fetch_one(
            """
            SELECT
                (SELECT COUNT(*) FROM lucid_facts WHERE status = 'active') AS active_facts,
                (SELECT COUNT(*) FROM lucid_facts WHERE status = 'active' AND locked = 1) AS locked_facts,
                (
                    SELECT COUNT(*) FROM lucid_facts p
                    LEFT JOIN lucid_facts e ON p.conflict_with = e.fact_id
                    WHERE p.status = 'pending_review'
                      AND (e.fact_id IS NULL OR e.status <> 'deleted')
                ) AS pending_conflicts,
                (SELECT COUNT(*) FROM lucid_episodes WHERE status = 'active') AS active_episodes
            """
        )
        return {
            "active_facts": int(row["active_facts"]) if row else 0,
            "locked_facts": int(row["locked_facts"]) if row else 0,
            "pending_conflicts": int(row["pending_conflicts"]) if row else 0,
            "active_episodes": int(row["active_episodes"]) if row else 0,
        }

    # ---------- 内部事务辅助 ----------

    @staticmethod
    async def _upsert_fts_tx(conn: Any, episode_id: str, search_tokens: str) -> None:
        await conn.execute("DELETE FROM lucid_episodes_fts WHERE episode_id = ?", (episode_id,))
        await conn.execute(
            "INSERT INTO lucid_episodes_fts (episode_id, search_text) VALUES (?, ?)",
            (episode_id, search_tokens),
        )

    @staticmethod
    async def _upsert_vec_tx(conn: Any, episode_id: str, emb_blob: bytes) -> None:
        await conn.execute("DELETE FROM lucid_episodes_vec WHERE episode_id = ?", (episode_id,))
        await conn.execute(
            "INSERT INTO lucid_episodes_vec (episode_id, embedding) VALUES (?, ?)",
            (episode_id, emb_blob),
        )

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
        now_iso = dt_to_iso(now)
        cur = await conn.execute(
            """
            INSERT INTO lucid_facts (
                fact_id, scope, category, entity, key, value, cardinality, status, source,
                locked, pinned, confidence, version, superseded_by, conflict_with,
                valid_from, valid_to, source_session_id, source_run_id, note, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                1 if locked else 0,
                1 if pinned else 0,
                confidence,
                version,
                superseded_by,
                conflict_with,
                dt_to_iso(valid_from),
                dt_to_iso(valid_to),
                source_session_id,
                source_run_id,
                note,
                now_iso,
                now_iso,
            ),
        )
        return self._row_to_fact(dict(await cur.fetchone()))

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
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"rev_{uuid4().hex[:12]}",
                memory_type,
                memory_id,
                action,
                json_dumps(before) if before is not None else None,
                json_dumps(after) if after is not None else None,
                actor,
                reason,
                dt_to_iso(datetime.now(timezone.utc)),
            ),
        )

    @staticmethod
    def _row_to_fact(row: dict[str, Any]) -> FactItem:
        now = datetime.now(timezone.utc)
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
            valid_from=iso_to_dt(row["valid_from"]) or now,
            valid_to=iso_to_dt(row["valid_to"]),
            source_session_id=row["source_session_id"],
            source_run_id=row["source_run_id"],
            note=row["note"] or "",
            created_at=iso_to_dt(row["created_at"]) or now,
            updated_at=iso_to_dt(row["updated_at"]) or now,
        )

    @staticmethod
    def _row_to_episode(row: dict[str, Any]) -> EpisodeItem:
        now = datetime.now(timezone.utc)
        entities = json_loads(row["entities"], [])
        tags = json_loads(row["tags"], [])
        return EpisodeItem(
            episode_id=row["episode_id"],
            scope=row["scope"],
            title=row["title"],
            summary=row["summary"],
            entities=list(entities) if isinstance(entities, list) else [],
            tags=list(tags) if isinstance(tags, list) else [],
            importance=int(row["importance"]),
            status=EpisodeStatus(row["status"]),
            source_type=EpisodeSourceType(row["source_type"]),
            source_session_id=row["source_session_id"],
            source_run_id=row["source_run_id"],
            supersedes_id=row["supersedes_id"],
            event_time=iso_to_dt(row["event_time"]) or now,
            access_count=int(row["access_count"] or 0),
            last_accessed_at=iso_to_dt(row["last_accessed_at"]),
            has_embedding=row.get("embedding_blob") is not None,
            created_at=iso_to_dt(row["created_at"]) or now,
            updated_at=iso_to_dt(row["updated_at"]) or now,
        )
