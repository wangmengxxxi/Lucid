"""Phase 3 四层记忆系统、冲突治理、Artifact 大信息引用与结构化摘要 DTO 模型。"""

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .event import MemoryRecallItem


class FactCategory(StrEnum):
    """L3 精确事实分类枚举。"""

    CONTACT = "contact"
    PROJECT = "project"
    PREFERENCE = "preference"
    RULE = "rule"
    ASSET = "asset"
    OTHER = "other"


class FactCardinality(StrEnum):
    """事实基数：单值互斥（single）或多值共存（multi）。"""

    SINGLE = "single"
    MULTI = "multi"


class FactStatus(StrEnum):
    """精确事实生命周期状态。"""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    PENDING_REVIEW = "pending_review"
    DELETED = "deleted"


class FactSource(StrEnum):
    """精确事实来源与权威等级。"""

    USER_MANUAL = "user_manual"
    USER_EXPLICIT = "user_explicit"
    TOOL_VERIFIED = "tool_verified"
    AUTO_EXTRACTED = "auto_extracted"


class EpisodeStatus(StrEnum):
    """L4 情景记忆演进状态。"""

    ACTIVE = "active"
    RESOLVED = "resolved"
    OUTDATED = "outdated"
    DELETED = "deleted"


class EpisodeSourceType(StrEnum):
    """L4 情景记忆来源渠道。"""

    CHAT = "chat"
    SCHEDULED_TASK = "scheduled_task"
    SUBAGENT = "subagent"
    MANUAL = "manual"


class ConflictAction(StrEnum):
    """记忆冲突人工裁决动作。"""

    KEEP_OLD = "keep_old"
    ACCEPT_NEW = "accept_new"
    KEEP_BOTH = "keep_both"


# ---------- L2 核心常驻画像 ----------


class ProfileDTO(BaseModel):
    """本地可读核心用户画像（workspace/memory/profile.md）。"""

    content: str = Field(default="", description="Markdown 正文")
    char_count: int = Field(default=0, ge=0, description="当前字符数")
    max_recommended_chars: int = Field(default=800, description="建议常驻字数上限")
    sha256: str = Field(default="", description="内容哈希")
    updated_at: Optional[datetime] = Field(default=None, description="文件最后修改时间（UTC）")


class ProfileUpdateRequest(BaseModel):
    """更新核心画像请求体。"""

    content: str = Field(..., max_length=8000, description="新的核心画像 Markdown 内容")


# ---------- L3 结构化精确事实 ----------


class FactItem(BaseModel):
    """单条结构化精确事实实体。"""

    fact_id: str
    scope: str = Field(default="global")
    category: FactCategory = Field(default=FactCategory.OTHER)
    entity: str = Field(..., min_length=1, max_length=120)
    key: str = Field(..., min_length=1, max_length=120)
    value: str = Field(..., min_length=1, max_length=2000)
    cardinality: FactCardinality = Field(default=FactCardinality.SINGLE)
    status: FactStatus = Field(default=FactStatus.ACTIVE)
    source: FactSource = Field(default=FactSource.USER_EXPLICIT)
    locked: bool = Field(default=False, description="锁定后后台自动提炼禁止覆写")
    pinned: bool = Field(default=False, description="置顶后高频常驻优先召回")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    version: int = Field(default=1, ge=1)
    superseded_by: Optional[str] = Field(default=None)
    conflict_with: Optional[str] = Field(default=None)
    valid_from: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    valid_to: Optional[datetime] = Field(default=None)
    source_session_id: Optional[str] = Field(default=None)
    source_run_id: Optional[str] = Field(default=None)
    note: str = Field(default="")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FactCreateRequest(BaseModel):
    """新增/写入精确事实请求体。"""

    scope: str = Field(default="global", min_length=1, max_length=120)
    category: FactCategory = Field(default=FactCategory.OTHER)
    entity: str = Field(..., min_length=1, max_length=120)
    key: str = Field(..., min_length=1, max_length=120)
    value: str = Field(..., min_length=1, max_length=2000)
    cardinality: FactCardinality = Field(default=FactCardinality.SINGLE)
    source: FactSource = Field(default=FactSource.USER_MANUAL)
    locked: Optional[bool] = Field(
        default=None, description="留空时：user_manual 自动锁定为 true，其余默认 false"
    )
    pinned: bool = Field(default=False)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    note: str = Field(default="", max_length=500)


class FactUpdateRequest(BaseModel):
    """编辑精确事实请求体。"""

    value: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    category: Optional[FactCategory] = None
    cardinality: Optional[FactCardinality] = None
    locked: Optional[bool] = None
    pinned: Optional[bool] = None
    note: Optional[str] = Field(default=None, max_length=500)


class FactUpsertResult(BaseModel):
    """精确事实写入/冲突裁决返回结果。"""

    action: Literal["created", "updated", "unchanged", "conflict_pending", "appended"]
    fact: FactItem
    previous_fact: Optional[FactItem] = None
    message: str = Field(default="")


class ConflictItem(BaseModel):
    """待人工确认的记忆冲突项（旧生效事实 vs 新候选提案）。"""

    proposal: FactItem
    existing: Optional[FactItem] = None


class ConflictResolveRequest(BaseModel):
    """冲突裁决请求体。"""

    action: ConflictAction = Field(..., description="keep_old / accept_new / keep_both")
    reason: str = Field(default="", max_length=300, description="可选裁决说明")


# ---------- L4 情景历史记忆 ----------


class EpisodeItem(BaseModel):
    """单条情景历史记忆实体。"""

    episode_id: str
    scope: str = Field(default="global")
    title: str = Field(..., min_length=1, max_length=200)
    summary: str = Field(..., min_length=1, max_length=4000)
    entities: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    importance: int = Field(default=3, ge=1, le=5)
    status: EpisodeStatus = Field(default=EpisodeStatus.ACTIVE)
    source_type: EpisodeSourceType = Field(default=EpisodeSourceType.CHAT)
    source_session_id: Optional[str] = Field(default=None)
    source_run_id: Optional[str] = Field(default=None)
    supersedes_id: Optional[str] = Field(default=None)
    event_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = Field(default=0, ge=0)
    last_accessed_at: Optional[datetime] = Field(default=None)
    has_embedding: bool = Field(default=False)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EpisodeCreateRequest(BaseModel):
    """新增情景记忆请求体。"""

    scope: str = Field(default="global", min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    summary: str = Field(..., min_length=1, max_length=4000)
    entities: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    importance: int = Field(default=3, ge=1, le=5)
    source_type: EpisodeSourceType = Field(default=EpisodeSourceType.MANUAL)
    supersedes_id: Optional[str] = Field(default=None)
    event_time: Optional[datetime] = Field(default=None)


class EpisodeUpdateRequest(BaseModel):
    """编辑情景记忆请求体（修改标题或正文会自动重算词法索引与向量）。"""

    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    summary: Optional[str] = Field(default=None, min_length=1, max_length=4000)
    entities: Optional[list[str]] = None
    tags: Optional[list[str]] = None
    importance: Optional[int] = Field(default=None, ge=1, le=5)
    status: Optional[EpisodeStatus] = None
    event_time: Optional[datetime] = None


# ---------- 修订历史与大信息引用（Artifact） ----------


class MemoryRevisionItem(BaseModel):
    """记忆变更修订审计记录。"""

    revision_id: str
    memory_type: str
    memory_id: str
    action: str
    before_snapshot: Optional[dict[str, Any]] = None
    after_snapshot: Optional[dict[str, Any]] = None
    actor: str = Field(default="system")
    reason: str = Field(default="")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ArtifactMeta(BaseModel):
    """大信息引用元数据。"""

    artifact_id: str
    session_id: str
    run_id: Optional[str] = None
    source_tool: str = Field(default="unknown")
    title: str = Field(default="")
    content_type: str = Field(default="text/plain")
    char_count: int = Field(default=0, ge=0)
    line_count: int = Field(default=0, ge=0)
    preview: str = Field(default="")
    file_path: str = Field(default="")
    sha256: str = Field(default="")
    pinned: bool = Field(default=False)
    expires_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ArtifactReadResult(BaseModel):
    """按行区间读取大引用片段的结果。"""

    meta: ArtifactMeta
    start_line: int
    end_line: int
    total_lines: int
    content: str
    truncated: bool = False


class ArtifactSearchHit(BaseModel):
    """在大引用中按关键词命中的单条上下文片段。"""

    line_number: int
    snippet: str


class ArtifactSearchResult(BaseModel):
    """在大引用中按关键词检索的结果。"""

    artifact_id: str
    query: str
    total_hits: int
    hits: list[ArtifactSearchHit] = Field(default_factory=list)


# ---------- 检索、召回与结构化摘要 ----------


class ScoredFact(BaseModel):
    """带召回分数的精确事实。"""

    fact: FactItem
    score: float = Field(default=0.0, ge=0.0)
    reason: str = Field(default="")
    conflict_proposal: Optional[FactItem] = None
    conflict_proposals: list[FactItem] = Field(default_factory=list)


class ScoredEpisode(BaseModel):
    """带综合相关性分数的情景记忆。"""

    episode: EpisodeItem
    score: float = Field(default=0.0, ge=0.0)
    lexical_score: float = Field(default=0.0, ge=0.0)
    vector_score: float = Field(default=0.0, ge=0.0)
    recency_score: float = Field(default=0.0, ge=0.0)


class MemorySearchResult(BaseModel):
    """统一记忆检索响应（调试接口与 Agent 深查共用）。"""

    query: str
    retrieval_mode: str = Field(default="lexical")
    facts: list[ScoredFact] = Field(default_factory=list)
    episodes: list[ScoredEpisode] = Field(default_factory=list)


class MemoryRecallBundle(BaseModel):
    """单轮前置召回结果包。"""

    triggered: bool = False
    skip_reason: Optional[str] = None
    retrieval_mode: str = Field(default="lexical")
    facts: list[ScoredFact] = Field(default_factory=list)
    episodes: list[ScoredEpisode] = Field(default_factory=list)
    recall_items: list[MemoryRecallItem] = Field(default_factory=list)
    conflict_warnings: list[str] = Field(default_factory=list)
    prompt_block: str = Field(default="")


class StructuredSummary(BaseModel):
    """覆盖式结构化会话滚动摘要（避免纯字符串拼接冲突与失真）。"""

    goal: str = Field(default="", description="当前会话核心目标")
    decisions: list[str] = Field(default_factory=list, description="当前仍然生效的已确认决策与约束")
    discarded_decisions: list[str] = Field(
        default_factory=list, description="已被推翻或废弃的旧方案（防止反复提起）"
    )
    key_entities: list[str] = Field(default_factory=list, description="关键实体、路径、联系人")
    artifact_refs: list[str] = Field(default_factory=list, description="本会话重要大引用 ID 及说明")
    pending_items: list[str] = Field(default_factory=list, description="尚未完成的待办或后续动作")
    covered_until_turn: int = Field(default=0, ge=0, description="摘要已覆盖至第几轮对话")
    revision_count: int = Field(default=0, ge=0, description="摘要累计覆盖重写次数")

    def is_empty(self) -> bool:
        return not any(
            [
                self.goal.strip(),
                self.decisions,
                self.discarded_decisions,
                self.key_entities,
                self.artifact_refs,
                self.pending_items,
            ]
        )

    def render_prompt(self) -> str:
        """渲染为注入 System Prompt 的精炼结构化文本。"""
        if self.is_empty():
            return ""
        lines: list[str] = []
        if self.covered_until_turn > 0:
            lines.append(f"（以下摘要覆盖截至较早第 {self.covered_until_turn} 轮；若与最近对话原文冲突，一律以最近原文为准）")
        if self.goal.strip():
            lines.append(f"- 当前目标：{self.goal.strip()}")
        if self.decisions:
            lines.append("- 已确认决策：" + "；".join(self.decisions[:8]))
        if self.discarded_decisions:
            lines.append("- 已废弃旧方案（勿再沿用）：" + "；".join(self.discarded_decisions[:5]))
        if self.key_entities:
            lines.append("- 关键实体与路径：" + "、".join(self.key_entities[:10]))
        if self.artifact_refs:
            lines.append("- 大内容引用句柄：" + "；".join(self.artifact_refs[:6]))
        if self.pending_items:
            lines.append("- 未完成事项：" + "；".join(self.pending_items[:6]))
        return "\n".join(lines)


class ConsolidationReport(BaseModel):
    """会话摘要压缩与后台长期记忆提炼执行报告。"""

    session_id: str
    summary_updated: bool = False
    facts_added: int = 0
    facts_updated: int = 0
    facts_conflicted: int = 0
    episodes_created: int = 0
    episodes_merged: int = 0
    skipped_secrets: int = 0


class MemoryStatsDTO(BaseModel):
    """四层记忆系统全局状态统计。"""

    profile_chars: int = 0
    active_facts: int = 0
    locked_facts: int = 0
    pending_conflicts: int = 0
    active_episodes: int = 0
    artifacts_count: int = 0
    retrieval_mode: str = Field(default="lexical")
    fts5_enabled: bool = False
    sqlite_vec_enabled: bool = False
    pg_trgm_enabled: bool = False
    pgvector_enabled: bool = False
    embedding_enabled: bool = False


class MemoryAuditFinding(BaseModel):
    """单条记忆体检问题（过时快照 / 同义重复键 / 跨键或跨 L2 画像冲突）。"""

    finding_id: str
    kind: Literal["stale_snapshot", "duplicate_key", "cross_key_conflict", "profile_conflict"]
    severity: Literal["high", "medium", "low"] = "medium"
    title: str
    detail: str
    fact_ids: list[str] = Field(default_factory=list)
    suggested_action: Literal["delete_fact", "review_conflict", "merge_or_delete"] = "review_conflict"
    recommended_delete_id: Optional[str] = None


class MemoryAuditReport(BaseModel):
    """记忆健康度体检与冲突扫描报告。"""

    checked_facts: int = 0
    profile_chars: int = 0
    findings: list[MemoryAuditFinding] = Field(default_factory=list)
    summary: str = Field(default="")
