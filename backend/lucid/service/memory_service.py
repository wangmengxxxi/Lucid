"""四层记忆业务编排服务（类比 Spring @Service）：统一协调画像、精确事实、冲突裁决、情景记忆与 Artifact 引用。"""

from datetime import datetime
from typing import Iterable, Optional, Sequence

from lucid.memory import (
    ArtifactStore,
    EmbeddingClient,
    MemoryConsolidator,
    MemoryRecallEngine,
    MemoryStore,
    MessageStore,
    ProfileStore,
    build_artifact_reference_card,
)
from lucid.memory.consolidator import audit_memory_hygiene
from lucid.schemas import (
    ArtifactMeta,
    ArtifactReadResult,
    ArtifactSearchResult,
    ChatMessageDTO,
    ConflictAction,
    ConflictItem,
    ConsolidationReport,
    EpisodeItem,
    EpisodeSourceType,
    EpisodeStatus,
    FactCardinality,
    FactCategory,
    FactItem,
    FactSource,
    FactStatus,
    FactUpsertResult,
    MemoryAuditReport,
    MemoryRecallBundle,
    MemoryRevisionItem,
    MemorySearchResult,
    MemoryStatsDTO,
    ProfileDTO,
    ScoredFact,
)


class MemoryService:
    """对外暴露四层记忆完整业务能力的编排服务层。"""

    def __init__(
        self,
        *,
        profile_store: ProfileStore,
        memory_store: MemoryStore,
        artifact_store: ArtifactStore,
        embedding_client: EmbeddingClient,
        recall_engine: MemoryRecallEngine,
        consolidator: MemoryConsolidator,
        message_store: Optional[MessageStore] = None,
        fts5_enabled: bool = False,
        sqlite_vec_enabled: bool = False,
        pg_trgm_enabled: bool = False,
        pgvector_enabled: bool = False,
    ) -> None:
        self._profile = profile_store
        self._store = memory_store
        self._artifacts = artifact_store
        self._embedding = embedding_client
        self._recall = recall_engine
        self._consolidator = consolidator
        self._messages = message_store
        self._fts5_enabled = fts5_enabled
        self._sqlite_vec_enabled = sqlite_vec_enabled
        self._pg_trgm_enabled = pg_trgm_enabled
        self._pgvector_enabled = pgvector_enabled

    @property
    def profile_store(self) -> ProfileStore:
        return self._profile

    @property
    def consolidator(self) -> MemoryConsolidator:
        return self._consolidator

    @property
    def retrieval_mode(self) -> str:
        return self._recall.retrieval_mode

    # ---------- L2 核心画像 ----------

    def get_profile(self) -> ProfileDTO:
        return self._profile.load()

    def update_profile(self, content: str) -> ProfileDTO:
        return self._profile.save(content)

    # ---------- L3 精确事实与冲突治理 ----------

    async def upsert_fact(
        self,
        *,
        entity: str,
        key: str,
        value: str,
        category: FactCategory = FactCategory.OTHER,
        scope: str = "global",
        cardinality: FactCardinality = FactCardinality.SINGLE,
        source: FactSource = FactSource.USER_MANUAL,
        locked: Optional[bool] = None,
        pinned: bool = False,
        confidence: float = 1.0,
        note: str = "",
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        force_override: bool = False,
    ) -> FactUpsertResult:
        return await self._store.upsert_fact(
            entity=entity,
            key=key,
            value=value,
            category=category,
            scope=scope,
            cardinality=cardinality,
            source=source,
            locked=locked,
            pinned=pinned,
            confidence=confidence,
            note=note,
            source_session_id=source_session_id,
            source_run_id=source_run_id,
            force_override=force_override,
        )

    async def get_fact(self, fact_id: str) -> Optional[FactItem]:
        return await self._store.get_fact(fact_id)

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
        return await self._store.list_facts(
            scope=scope,
            scopes=scopes,
            category=category,
            entity=entity,
            keyword=keyword,
            status=status,
            limit=limit,
        )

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
        return await self._store.update_fact(
            fact_id,
            value=value,
            category=category,
            cardinality=cardinality,
            locked=locked,
            pinned=pinned,
            note=note,
            actor=actor,
        )

    async def delete_fact(self, fact_id: str, *, actor: str = "user", reason: str = "") -> bool:
        return await self._store.delete_fact(fact_id, actor=actor, reason=reason)

    async def list_conflicts(
        self,
        *,
        entity: Optional[str] = None,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
    ) -> list[ConflictItem]:
        return await self._store.list_conflicts(entity=entity, scope=scope, scopes=scopes)

    async def resolve_conflict(
        self,
        proposal_fact_id: str,
        *,
        action: ConflictAction,
        reason: str = "",
    ) -> Optional[FactItem]:
        return await self._store.resolve_conflict(proposal_fact_id, action=action, reason=reason)

    # ---------- L4 情景历史记忆 ----------

    async def create_episode(
        self,
        *,
        title: str,
        summary: str,
        scope: str = "global",
        entities: Sequence[str] = (),
        tags: Sequence[str] = (),
        importance: int = 3,
        source_type: EpisodeSourceType = EpisodeSourceType.MANUAL,
        source_session_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        supersedes_id: Optional[str] = None,
        event_time: Optional[datetime] = None,
    ) -> EpisodeItem:
        embed_text = f"{title}\n{summary}\n{' '.join(entities)}"
        embedding = await self._embedding.embed_text(embed_text) if self._embedding.enabled else None
        return await self._store.create_episode(
            title=title,
            summary=summary,
            scope=scope,
            entities=entities,
            tags=tags,
            importance=importance,
            source_type=source_type,
            source_session_id=source_session_id,
            source_run_id=source_run_id,
            supersedes_id=supersedes_id,
            event_time=event_time,
            embedding=embedding,
        )

    async def get_episode(self, episode_id: str) -> Optional[EpisodeItem]:
        return await self._store.get_episode(episode_id)

    async def list_episodes(
        self,
        *,
        scope: Optional[str] = None,
        scopes: Optional[Sequence[str]] = None,
        status: Optional[EpisodeStatus] = EpisodeStatus.ACTIVE,
        entity: Optional[str] = None,
        limit: int = 50,
    ) -> list[EpisodeItem]:
        return await self._store.list_episodes(
            scope=scope, scopes=scopes, status=status, entity=entity, limit=limit
        )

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
        actor: str = "user",
    ) -> Optional[EpisodeItem]:
        existing = await self._store.get_episode(episode_id)
        if existing is None:
            return None
        new_title = title if title is not None else existing.title
        new_summary = summary if summary is not None else existing.summary
        new_entities = entities if entities is not None else existing.entities
        # 修改内容后同步重算向量索引，防止语义漂移
        embedding = None
        if self._embedding.enabled and (title is not None or summary is not None or entities is not None):
            embedding = await self._embedding.embed_text(f"{new_title}\n{new_summary}\n{' '.join(new_entities)}")
        return await self._store.update_episode(
            episode_id,
            title=title,
            summary=summary,
            entities=entities,
            tags=tags,
            importance=importance,
            status=status,
            event_time=event_time,
            embedding=embedding,
            actor=actor,
        )

    async def delete_episode(self, episode_id: str, *, actor: str = "user", reason: str = "") -> bool:
        return await self._store.delete_episode(episode_id, actor=actor, reason=reason)

    # ---------- 统一检索、前置召回与后台提炼 ----------

    async def recall_for_turn(
        self,
        query: str,
        *,
        scope: Optional[str] = None,
        include_global: bool = True,
        recent_recall_ids: Iterable[str] = (),
        force_trigger: bool = False,
    ) -> MemoryRecallBundle:
        return await self._recall.recall_for_query(
            query,
            scope=scope,
            include_global=include_global,
            recent_recall_ids=recent_recall_ids,
            force_trigger=force_trigger,
        )

    async def search_memories(
        self,
        *,
        query: str,
        scope: Optional[str] = None,
        include_global: bool = True,
        entity: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        include_outdated: bool = False,
        limit: int = 8,
    ) -> MemorySearchResult:
        bundle = await self._recall.recall_for_query(
            query, scope=scope, include_global=include_global, force_trigger=True
        )
        facts: list[ScoredFact] = bundle.facts
        if entity:
            ent_low = entity.strip().lower()
            facts = [sf for sf in facts if ent_low in sf.fact.entity.lower()]

        clean_scope = scope.strip() if scope and scope.strip() else None
        ep_scopes: Optional[list[str]] = None
        preferred_scope: Optional[str] = None
        if clean_scope:
            if clean_scope == "global":
                ep_scopes = ["global"]
            else:
                preferred_scope = clean_scope
                ep_scopes = [clean_scope, "global"] if include_global else [clean_scope]

        query_embedding = await self._embedding.embed_text(query) if self._embedding.enabled else None
        episodes = await self._store.search_episodes(
            query=query,
            scopes=ep_scopes,
            preferred_scope=preferred_scope,
            entities=[entity] if entity else (),
            date_from=date_from,
            date_to=date_to,
            include_outdated=include_outdated,
            limit=limit,
            query_embedding=query_embedding,
        )
        return MemorySearchResult(
            query=query,
            retrieval_mode=self.retrieval_mode,
            facts=facts[:limit],
            episodes=episodes,
        )

    async def consolidate_messages(
        self,
        *,
        session_id: str,
        messages: Sequence[ChatMessageDTO],
        scope: str = "global",
        run_id: Optional[str] = None,
    ) -> ConsolidationReport:
        return await self._consolidator.consolidate_messages(
            session_id=session_id,
            messages=messages,
            scope=scope,
            run_id=run_id,
            profile_text=self._profile.load_text(),
        )

    async def consolidate_session(self, session_id: str, *, scope: str = "global") -> ConsolidationReport:
        if self._messages is None:
            return ConsolidationReport(session_id=session_id)
        all_msgs = await self._messages.list_by_session(session_id, limit=200)
        return await self._consolidator.consolidate_messages(
            session_id=session_id,
            messages=all_msgs[-40:],
            scope=scope,
            profile_text=self._profile.load_text(),
        )

    async def audit_memories(self, *, scope: Optional[str] = None) -> MemoryAuditReport:
        """执行记忆健康度体检：扫描过时快照、同义重复键与跨键/跨 L2 画像冲突。"""
        active_facts = await self._store.list_facts(
            scope=scope,
            status=FactStatus.ACTIVE,
            limit=300,
        )
        profile_text = self._profile.load_text()
        return audit_memory_hygiene(active_facts=active_facts, profile_text=profile_text)

    # ---------- 大信息引用（Artifact） ----------

    async def offload_large_output(
        self,
        *,
        session_id: str,
        content: str,
        source_tool: str,
        threshold_chars: int,
        run_id: Optional[str] = None,
        title: str = "",
    ) -> tuple[str, Optional[ArtifactMeta]]:
        """当输出长度超过阈值时自动落盘为 Artifact 并返回高信息密度引用卡片。"""
        if len(content) <= threshold_chars:
            return content, None
        meta = await self._artifacts.save_text(
            session_id=session_id,
            content=content,
            source_tool=source_tool,
            title=title or f"{source_tool} 输出归档",
            run_id=run_id,
        )
        return build_artifact_reference_card(meta), meta

    async def list_artifacts(self, *, session_id: Optional[str] = None, limit: int = 50) -> list[ArtifactMeta]:
        return await self._artifacts.list_artifacts(session_id=session_id, limit=limit)

    async def save_text_artifact(
        self,
        *,
        session_id: str,
        content: str,
        source_tool: str = "user_upload",
        title: str = "",
        content_type: str = "text/plain",
    ) -> ArtifactMeta:
        return await self._artifacts.save_text(
            session_id=session_id,
            content=content,
            source_tool=source_tool,
            title=title,
            content_type=content_type,
        )

    async def get_artifact_meta(self, artifact_id: str) -> Optional[ArtifactMeta]:
        return await self._artifacts.get_meta(artifact_id)

    async def read_artifact_lines(
        self,
        artifact_id: str,
        *,
        start_line: int = 1,
        end_line: int = 120,
        max_chars: int = 6000,
    ) -> Optional[ArtifactReadResult]:
        return await self._artifacts.read_lines(
            artifact_id, start_line=start_line, end_line=end_line, max_chars=max_chars
        )

    async def search_artifact_content(
        self,
        artifact_id: str,
        *,
        query: str,
        context_lines: int = 2,
        max_hits: int = 8,
    ) -> Optional[ArtifactSearchResult]:
        return await self._artifacts.search_content(
            artifact_id, query=query, context_lines=context_lines, max_hits=max_hits
        )

    async def pin_artifact(self, artifact_id: str, *, pinned: bool = True) -> Optional[ArtifactMeta]:
        return await self._artifacts.set_pinned(artifact_id, pinned=pinned)

    async def delete_session_artifacts(self, session_id: str) -> int:
        return await self._artifacts.delete_by_session(session_id)

    # ---------- 修订审计与全局统计 ----------

    async def list_revisions(
        self,
        *,
        memory_type: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[MemoryRevisionItem]:
        return await self._store.list_revisions(
            memory_type=memory_type,
            memory_id=memory_id,
            limit=limit,
        )

    async def get_stats(self) -> MemoryStatsDTO:
        profile = self._profile.load()
        counts = await self._store.get_counts()
        artifacts_count = await self._artifacts.count_all()
        return MemoryStatsDTO(
            profile_chars=profile.char_count,
            active_facts=counts["active_facts"],
            locked_facts=counts["locked_facts"],
            pending_conflicts=counts["pending_conflicts"],
            active_episodes=counts["active_episodes"],
            artifacts_count=artifacts_count,
            retrieval_mode=self.retrieval_mode,
            fts5_enabled=self._fts5_enabled,
            sqlite_vec_enabled=self._sqlite_vec_enabled,
            pg_trgm_enabled=self._pg_trgm_enabled,
            pgvector_enabled=self._pgvector_enabled,
            embedding_enabled=self._embedding.enabled,
        )
