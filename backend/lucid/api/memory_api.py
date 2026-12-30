"""Phase 3 四层记忆系统透明查看、在线编辑、冲突裁决与大引用管理 REST 接口。"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

from lucid.schemas import (
    ApiResponse,
    ArtifactMeta,
    ArtifactReadResult,
    ConflictItem,
    ConflictResolveRequest,
    ConsolidationReport,
    EpisodeCreateRequest,
    EpisodeItem,
    EpisodeStatus,
    EpisodeUpdateRequest,
    FactCategory,
    FactCreateRequest,
    FactItem,
    FactStatus,
    FactUpdateRequest,
    FactUpsertResult,
    MemoryAuditReport,
    MemoryRevisionItem,
    MemorySearchResult,
    MemoryStatsDTO,
    ProfileDTO,
    ProfileUpdateRequest,
)
from lucid.service import MemoryService

router = APIRouter(prefix="/memories", tags=["Memories"])


def _get_memory_service(request: Request) -> MemoryService:
    return request.app.state.memory_service


# ---------- L2 核心常驻画像 ----------


@router.get("/profile", response_model=ApiResponse[ProfileDTO], summary="读取核心常驻画像 profile.md")
async def get_profile(request: Request) -> ApiResponse[ProfileDTO]:
    svc = _get_memory_service(request)
    return ApiResponse.ok(svc.get_profile())


@router.put("/profile", response_model=ApiResponse[ProfileDTO], summary="在线编辑核心常驻画像 profile.md")
async def update_profile(body: ProfileUpdateRequest, request: Request) -> ApiResponse[ProfileDTO]:
    svc = _get_memory_service(request)
    try:
        updated = svc.update_profile(body.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(updated)


# ---------- L3 结构化精确事实 ----------


@router.get("/facts", response_model=ApiResponse[list[FactItem]], summary="筛选列出结构化精确事实")
async def list_facts(
    request: Request,
    scope: Optional[str] = Query(default=None),
    category: Optional[FactCategory] = Query(default=None),
    entity: Optional[str] = Query(default=None),
    keyword: Optional[str] = Query(default=None),
    status: Optional[FactStatus] = Query(default=FactStatus.ACTIVE),
    limit: int = Query(default=100, ge=1, le=500),
) -> ApiResponse[list[FactItem]]:
    svc = _get_memory_service(request)
    items = await svc.list_facts(
        scope=scope,
        category=category,
        entity=entity,
        keyword=keyword,
        status=status,
        limit=limit,
    )
    return ApiResponse.ok(items)


@router.post("/facts", response_model=ApiResponse[FactUpsertResult], summary="新增或演进更新精确事实")
async def create_fact(body: FactCreateRequest, request: Request) -> ApiResponse[FactUpsertResult]:
    svc = _get_memory_service(request)
    try:
        res = await svc.upsert_fact(
            entity=body.entity,
            key=body.key,
            value=body.value,
            category=body.category,
            scope=body.scope,
            cardinality=body.cardinality,
            source=body.source,
            locked=body.locked,
            pinned=body.pinned,
            confidence=body.confidence,
            note=body.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(res)


@router.patch("/facts/{fact_id}", response_model=ApiResponse[FactItem], summary="手动编辑精确事实或锁定状态")
async def update_fact(
    fact_id: str,
    body: FactUpdateRequest,
    request: Request,
) -> ApiResponse[FactItem]:
    svc = _get_memory_service(request)
    try:
        updated = await svc.update_fact(
            fact_id,
            value=body.value,
            category=body.category,
            cardinality=body.cardinality,
            locked=body.locked,
            pinned=body.pinned,
            note=body.note,
            actor="user",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"未找到精确事实 `{fact_id}`")
    return ApiResponse.ok(updated)


@router.delete("/facts/{fact_id}", response_model=ApiResponse[dict], summary="软删除精确事实（可审计追溯）")
async def delete_fact(fact_id: str, request: Request) -> ApiResponse[dict]:
    svc = _get_memory_service(request)
    ok = await svc.delete_fact(fact_id, actor="user", reason="用户通过 API 删除")
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到精确事实 `{fact_id}`")
    return ApiResponse.ok({"deleted": True, "fact_id": fact_id})


# ---------- 记忆冲突审核与裁决 ----------


@router.get("/conflicts", response_model=ApiResponse[list[ConflictItem]], summary="列出全部待审核的记忆冲突提案")
async def list_conflicts(
    request: Request,
    entity: Optional[str] = Query(default=None),
    scope: Optional[str] = Query(default=None),
) -> ApiResponse[list[ConflictItem]]:
    svc = _get_memory_service(request)
    return ApiResponse.ok(await svc.list_conflicts(entity=entity, scope=scope))


@router.post(
    "/conflicts/{fact_id}/resolve",
    response_model=ApiResponse[FactItem],
    summary="人工裁决记忆冲突（keep_old / accept_new / keep_both）",
)
async def resolve_conflict(
    fact_id: str,
    body: ConflictResolveRequest,
    request: Request,
) -> ApiResponse[FactItem]:
    svc = _get_memory_service(request)
    resolved = await svc.resolve_conflict(fact_id, action=body.action, reason=body.reason)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"未找到待审核冲突提案 `{fact_id}`")
    return ApiResponse.ok(resolved)


# ---------- L4 情景历史记忆 ----------


@router.get("/episodes", response_model=ApiResponse[list[EpisodeItem]], summary="列出情景历史记忆")
async def list_episodes(
    request: Request,
    scope: Optional[str] = Query(default=None),
    status: Optional[EpisodeStatus] = Query(default=EpisodeStatus.ACTIVE),
    entity: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> ApiResponse[list[EpisodeItem]]:
    svc = _get_memory_service(request)
    return ApiResponse.ok(await svc.list_episodes(scope=scope, status=status, entity=entity, limit=limit))


@router.post("/episodes", response_model=ApiResponse[EpisodeItem], summary="手动新增情景记忆")
async def create_episode(body: EpisodeCreateRequest, request: Request) -> ApiResponse[EpisodeItem]:
    svc = _get_memory_service(request)
    try:
        ep = await svc.create_episode(
            scope=body.scope,
            title=body.title,
            summary=body.summary,
            entities=body.entities,
            tags=body.tags,
            importance=body.importance,
            source_type=body.source_type,
            supersedes_id=body.supersedes_id,
            event_time=body.event_time,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(ep)


@router.patch("/episodes/{episode_id}", response_model=ApiResponse[EpisodeItem], summary="编辑情景记忆并同步刷新索引")
async def update_episode(
    episode_id: str,
    body: EpisodeUpdateRequest,
    request: Request,
) -> ApiResponse[EpisodeItem]:
    svc = _get_memory_service(request)
    try:
        updated = await svc.update_episode(
            episode_id,
            title=body.title,
            summary=body.summary,
            entities=body.entities,
            tags=body.tags,
            importance=body.importance,
            status=body.status,
            event_time=body.event_time,
            actor="user",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"未找到情景记忆 `{episode_id}`")
    return ApiResponse.ok(updated)


@router.delete("/episodes/{episode_id}", response_model=ApiResponse[dict], summary="软删除情景记忆")
async def delete_episode(episode_id: str, request: Request) -> ApiResponse[dict]:
    svc = _get_memory_service(request)
    ok = await svc.delete_episode(episode_id, actor="user", reason="用户通过 API 删除")
    if not ok:
        raise HTTPException(status_code=404, detail=f"未找到情景记忆 `{episode_id}`")
    return ApiResponse.ok({"deleted": True, "episode_id": episode_id})


# ---------- 混合检索调试、修订历史、统计与手动提炼 ----------


@router.get("/search", response_model=ApiResponse[MemorySearchResult], summary="跨精确事实与情景记忆混合检索调试")
async def search_memories(
    request: Request,
    q: str = Query(..., min_length=1, description="检索词"),
    scope: Optional[str] = Query(default=None),
    entity: Optional[str] = Query(default=None),
    include_outdated: bool = Query(default=False),
    limit: int = Query(default=8, ge=1, le=30),
) -> ApiResponse[MemorySearchResult]:
    svc = _get_memory_service(request)
    result = await svc.search_memories(
        query=q,
        scope=scope,
        entity=entity,
        include_outdated=include_outdated,
        limit=limit,
    )
    return ApiResponse.ok(result)


@router.get("/revisions", response_model=ApiResponse[list[MemoryRevisionItem]], summary="查看记忆修改与冲突裁决历史")
async def list_revisions(
    request: Request,
    memory_type: Optional[str] = Query(default=None, description="fact / episode"),
    memory_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> ApiResponse[list[MemoryRevisionItem]]:
    svc = _get_memory_service(request)
    return ApiResponse.ok(await svc.list_revisions(memory_type=memory_type, memory_id=memory_id, limit=limit))


@router.get("/stats", response_model=ApiResponse[MemoryStatsDTO], summary="四层记忆系统统计与检索引擎状态")
async def get_stats(request: Request) -> ApiResponse[MemoryStatsDTO]:
    svc = _get_memory_service(request)
    return ApiResponse.ok(await svc.get_stats())


@router.get(
    "/audit",
    response_model=ApiResponse[MemoryAuditReport],
    summary="一键记忆体检：扫描过时快照、同义重复键与跨层规则冲突",
)
async def audit_memories(
    request: Request,
    scope: Optional[str] = Query(default=None),
) -> ApiResponse[MemoryAuditReport]:
    svc = _get_memory_service(request)
    return ApiResponse.ok(await svc.audit_memories(scope=scope))


@router.post(
    "/consolidate/{session_id}",
    response_model=ApiResponse[ConsolidationReport],
    summary="手动立即触发指定会话的长期记忆提炼",
)
async def trigger_consolidation(session_id: str, request: Request) -> ApiResponse[ConsolidationReport]:
    svc = _get_memory_service(request)
    scope = "global"
    chat_svc = getattr(request.app.state, "chat_service", None)
    if chat_svc is not None:
        try:
            sess = await chat_svc.get_session(session_id)
            scope = sess.memory_scope
        except Exception:
            pass
    return ApiResponse.ok(await svc.consolidate_session(session_id, scope=scope))


# ---------- 大信息引用（Artifact）透明查看与保护 ----------


@router.get("/artifacts", response_model=ApiResponse[list[ArtifactMeta]], summary="列出大信息引用清单")
async def list_artifacts(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> ApiResponse[list[ArtifactMeta]]:
    svc = _get_memory_service(request)
    return ApiResponse.ok(await svc.list_artifacts(session_id=session_id, limit=limit))


@router.get(
    "/artifacts/{artifact_id}",
    response_model=ApiResponse[ArtifactReadResult],
    summary="按行区间读取归档大引用原文（供前端 X-Ray 全文展开）",
)
async def read_artifact(
    artifact_id: str,
    request: Request,
    start_line: int = Query(default=1, ge=1),
    end_line: int = Query(default=200, ge=1),
    max_chars: int = Query(default=12000, ge=200, le=100000),
) -> ApiResponse[ArtifactReadResult]:
    svc = _get_memory_service(request)
    res = await svc.read_artifact_lines(
        artifact_id,
        start_line=start_line,
        end_line=end_line,
        max_chars=max_chars,
    )
    if res is None:
        raise HTTPException(status_code=404, detail=f"未找到 Artifact `{artifact_id}`")
    return ApiResponse.ok(res)


@router.post(
    "/artifacts/{artifact_id}/pin",
    response_model=ApiResponse[ArtifactMeta],
    summary="置顶保护或取消保护某份大引用（免受过期或删会话清理）",
)
async def pin_artifact(
    artifact_id: str,
    request: Request,
    pinned: bool = Query(default=True),
) -> ApiResponse[ArtifactMeta]:
    svc = _get_memory_service(request)
    updated = await svc.pin_artifact(artifact_id, pinned=pinned)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"未找到 Artifact `{artifact_id}`")
    return ApiResponse.ok(updated)
