"""结构化增量摘要压缩器与后台长期记忆提炼/冲突消解管线（Consolidator）。"""

import json
import logging
import re
from typing import Any, Callable, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from lucid.observability import contains_sensitive_secret
from lucid.schemas import (
    ChatMessageDTO,
    ConsolidationReport,
    EpisodeSourceType,
    EpisodeStatus,
    FactCardinality,
    FactCategory,
    FactSource,
    StructuredSummary,
)

from .embedding import EmbeddingClient
from .memory_store import MemoryStore

logger = logging.getLogger("lucid.memory.consolidator")

_ARTIFACT_ID_RE = re.compile(r"artifact_id=(art_[a-zA-Z0-9_]+)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'，。；；()（）]{2,100}")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_SUMMARY_SYSTEM_PROMPT = """你是 Lucid 的上下文压缩引擎。你的任务是将「已有结构化摘要」与「刚滑出滑动窗口的旧对话」做覆盖式合并。

【严格规则】
1. 必须仅输出一个合法 JSON 对象，字段如下：
   {
     "goal": "一句话概括当前会话核心目标",
     "decisions": ["当前仍然生效的已确认决策与约束（最多8条）"],
     "discarded_decisions": ["被后续对话推翻或废弃的旧方案（最多5条）"],
     "key_entities": ["涉及的联系人、项目名、仓库路径、关键文件名（最多10条）"],
     "artifact_refs": ["重要大输出引用，格式如 art_xxx: 用途说明（最多6条）"],
     "pending_items": ["尚未完成的待办（最多6条）"]
   }
2. 若新对话推翻了旧摘要里的某个决定，必须把旧决定从 decisions 删除、写入新决定，并将旧方案移入 discarded_decisions，严禁新旧决定同时留在 decisions 里。
3. 严禁写入任何 API Key、密码、Token 等敏感凭据。
4. 总字数精炼克制，避免冗余。
"""

_CONSOLIDATE_SYSTEM_PROMPT = """你是 Lucid 的后台长期记忆提炼引擎。请从给定对话片段中，筛选并提炼真正值得跨会话长期记住的信息。

【严格准入规则】
1. 普通寒暄、一次性算术计算、冗长报错原文与搜索原始内容一律丢弃，返回空列表即可。
2. 严禁提炼任何 API Key、密码、Token、私钥、数据库连接串凭据。
3. 仅输出一个合法 JSON 对象：
   {
     "facts": [
       {
         "category": "contact|project|preference|rule|asset|other",
         "entity": "明确主体名（如 老王 / Lucid）",
         "key": "属性名（如 email / birthday / local_path）",
         "value": "精确值",
         "cardinality": "single|multi",
         "confidence": 0.85,
         "note": "简短出处说明"
       }
     ],
     "episodes": [
       {
         "title": "精炼标题（<=40字）",
         "summary": "2~3句可跨天复用的结论摘要（<=300字）",
         "entities": ["关联主体名"],
         "tags": ["主题标签"],
         "importance": 3,
         "resolves_topic": "若本次事件解决了之前某个遗留问题，填关键词，否则为空字符串"
       }
     ]
   }
"""


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    text = raw_text.strip()
    if not text:
        return None
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        loaded = json.loads(text[start : end + 1])
        return loaded if isinstance(loaded, dict) else None
    except json.JSONDecodeError:
        return None


def _message_to_plain_line(msg: BaseMessage | ChatMessageDTO) -> str:
    if isinstance(msg, ChatMessageDTO):
        role = msg.role
        text = msg.content.strip()
        name = f"({msg.name})" if msg.name else ""
    else:
        role = getattr(msg, "type", "unknown")
        content = msg.content
        text = content.strip() if isinstance(content, str) else str(content).strip()
        name = f"({getattr(msg, 'name', '')})" if getattr(msg, "name", None) else ""
    if not text:
        return ""
    return f"{role}{name}: {text[:500]}"


def _rule_based_merge_summary(
    existing: StructuredSummary,
    discarded_messages: Sequence[BaseMessage | ChatMessageDTO],
    *,
    newly_covered_turns: int,
) -> StructuredSummary:
    """无 LLM 或 LLM 解析失败时的确定性结构化摘要合并回退，保证零崩溃且保留关键锚点。"""
    goal = existing.goal
    decisions = list(existing.decisions)
    discarded = list(existing.discarded_decisions)
    entities = list(existing.key_entities)
    artifacts = list(existing.artifact_refs)
    pending = list(existing.pending_items)

    for msg in discarded_messages:
        line = _message_to_plain_line(msg)
        if not line:
            continue
        role = msg.role if isinstance(msg, ChatMessageDTO) else getattr(msg, "type", "")
        text = msg.content if isinstance(msg, ChatMessageDTO) else (msg.content if isinstance(msg.content, str) else str(msg.content))
        if contains_sensitive_secret(text) is not None:
            continue

        if role in ("human", "user") and not goal and len(text.strip()) >= 4:
            goal = text.strip()[:120]

        for art_id in _ARTIFACT_ID_RE.findall(text):
            if not any(art_id in item for item in artifacts):
                artifacts.append(f"{art_id}: 工具大输出归档")

        for path in _WIN_PATH_RE.findall(text):
            if path not in entities:
                entities.append(path)

        for email in _EMAIL_RE.findall(text):
            if email not in entities:
                entities.append(email)

        if role in ("human", "user"):
            snippet = text.strip()[:100]
            if any(k in snippet for k in ("改用", "换成", "改为", "不要用", "放弃")):
                if decisions:
                    discarded.append(decisions.pop(-1))
                decisions.append(snippet)
            elif any(k in snippet for k in ("决定", "确定", "采用", "使用")):
                if snippet not in decisions:
                    decisions.append(snippet)

    return StructuredSummary(
        goal=goal[:160],
        decisions=decisions[-8:],
        discarded_decisions=discarded[-5:],
        key_entities=entities[-10:],
        artifact_refs=artifacts[-6:],
        pending_items=pending[-6:],
        covered_until_turn=existing.covered_until_turn + max(0, newly_covered_turns),
        revision_count=existing.revision_count + 1,
    )


_LEADING_NOISE_RE = re.compile(r"^(?:请帮我|帮我|请|麻烦|记住|记一下|更新|修改|把|其实|现在|另外|对了)+")


def _clean_extracted_entity(raw: str) -> str:
    cleaned = _LEADING_NOISE_RE.sub("", raw.strip())
    cleaned = cleaned.rstrip("的")
    return cleaned.strip()


def _rule_based_extract_candidates(
    messages: Sequence[ChatMessageDTO],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """当未启用真实 LLM 或替身模型返回非 JSON 时，提取高确定性显式记忆语句（如“记住老王邮箱是...”）。"""
    facts: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []

    email_pattern = re.compile(
        r"([^\s，,。；;：:！!？?的]{2,12})的?邮箱[是为：:\s]+([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
    )
    birthday_pattern = re.compile(
        r"([^\s，,。；;：:！!？?的]{2,12})的?生日[是为：:\s]+(\d{1,2}月\d{1,2}[日号]|\d{4}-\d{2}-\d{2})"
    )
    repo_pattern = re.compile(
        r"([^\s，,。；;：:！!？?的]{2,20})的?(?:项目|仓库)?(?:路径)?[在是为：:\s]+([A-Za-z]:\\[^\s\"'，。；]+)"
    )

    for msg in messages:
        if msg.role != "human":
            continue
        text = msg.content.strip()
        if not text:
            continue
        for raw_ent, email in email_pattern.findall(text):
            ent = _clean_extracted_entity(raw_ent)
            if not ent:
                continue
            facts.append(
                {
                    "category": "contact",
                    "entity": ent,
                    "key": "email",
                    "value": email,
                    "cardinality": "single",
                    "confidence": 0.9,
                    "note": "对话自动提炼",
                }
            )
        for raw_ent, bday in birthday_pattern.findall(text):
            ent = _clean_extracted_entity(raw_ent)
            if not ent:
                continue
            facts.append(
                {
                    "category": "contact",
                    "entity": ent,
                    "key": "birthday",
                    "value": bday,
                    "cardinality": "single",
                    "confidence": 0.9,
                    "note": "对话自动提炼",
                }
            )
        for raw_ent, path in repo_pattern.findall(text):
            ent = _clean_extracted_entity(raw_ent)
            if not ent:
                continue
            facts.append(
                {
                    "category": "project",
                    "entity": ent,
                    "key": "local_path",
                    "value": path.rstrip(".,，。；;"),
                    "cardinality": "single",
                    "confidence": 0.88,
                    "note": "对话自动提炼",
                }
            )
    return facts, episodes


class MemoryConsolidator:
    """负责结构化增量摘要重写与后台长期记忆提炼/查重/冲突消解。"""

    def __init__(
        self,
        *,
        memory_store: MemoryStore,
        embedding_client: EmbeddingClient,
        llm_resolver: Optional[Callable[[], BaseChatModel]] = None,
    ) -> None:
        self._store = memory_store
        self._embedding = embedding_client
        self._llm_resolver = llm_resolver

    async def update_structured_summary(
        self,
        *,
        existing: StructuredSummary,
        discarded_messages: Sequence[BaseMessage | ChatMessageDTO],
        newly_covered_turns: int = 1,
    ) -> StructuredSummary:
        """覆盖式增量合并结构化摘要（LLM 优先，异常或非 JSON 响应时确定性回退）。"""
        lines = [_message_to_plain_line(m) for m in discarded_messages]
        transcript = "\n".join(line for line in lines if line)[:6000]
        if not transcript:
            return existing

        if self._llm_resolver is not None:
            try:
                llm = self._llm_resolver()
                user_prompt = (
                    f"【已有结构化摘要】\n{existing.model_dump_json(ensure_ascii=False)}\n\n"
                    f"【刚滑出滑动窗口的旧对话】\n{transcript}\n\n"
                    "请执行覆盖式合并并仅返回 JSON："
                )
                resp = await llm.ainvoke(
                    [SystemMessage(content=_SUMMARY_SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
                )
                raw = resp.content if isinstance(resp.content, str) else str(resp.content)
                parsed = _extract_json_object(raw)
                if parsed is not None:
                    merged = StructuredSummary(
                        goal=str(parsed.get("goal") or existing.goal)[:200],
                        decisions=[str(x).strip() for x in (parsed.get("decisions") or []) if str(x).strip()][:8],
                        discarded_decisions=[
                            str(x).strip() for x in (parsed.get("discarded_decisions") or []) if str(x).strip()
                        ][:5],
                        key_entities=[str(x).strip() for x in (parsed.get("key_entities") or []) if str(x).strip()][:10],
                        artifact_refs=[str(x).strip() for x in (parsed.get("artifact_refs") or []) if str(x).strip()][:6],
                        pending_items=[str(x).strip() for x in (parsed.get("pending_items") or []) if str(x).strip()][:6],
                        covered_until_turn=existing.covered_until_turn + max(0, newly_covered_turns),
                        revision_count=existing.revision_count + 1,
                    )
                    if not merged.is_empty():
                        return merged
            except Exception as exc:
                logger.warning("LLM 结构化摘要生成失败，自动回退至规则合并: %s", exc)

        return _rule_based_merge_summary(
            existing, discarded_messages, newly_covered_turns=newly_covered_turns
        )

    async def consolidate_messages(
        self,
        *,
        session_id: str,
        messages: Sequence[ChatMessageDTO],
        scope: str = "global",
        run_id: Optional[str] = None,
    ) -> ConsolidationReport:
        """执行 Extract → Search Similar → Resolve (ADD/UPDATE/MERGE/CONFLICT/SKIP) 后台记忆提炼管线。"""
        report = ConsolidationReport(session_id=session_id)
        if not messages:
            return report

        transcript_lines = [
            _message_to_plain_line(m) for m in messages if m.role in ("human", "ai") and m.content.strip()
        ]
        transcript = "\n".join(transcript_lines)[-6000:]
        if len(transcript) < 12:
            return report

        raw_facts: list[dict[str, Any]] = []
        raw_episodes: list[dict[str, Any]] = []
        parsed_by_llm = False

        if self._llm_resolver is not None:
            try:
                llm = self._llm_resolver()
                resp = await llm.ainvoke(
                    [
                        SystemMessage(content=_CONSOLIDATE_SYSTEM_PROMPT),
                        HumanMessage(content=f"【待提炼对话记录】\n{transcript}\n\n请仅输出 JSON："),
                    ]
                )
                raw = resp.content if isinstance(resp.content, str) else str(resp.content)
                parsed = _extract_json_object(raw)
                if parsed is not None:
                    parsed_by_llm = True
                    raw_facts = [x for x in (parsed.get("facts") or []) if isinstance(x, dict)]
                    raw_episodes = [x for x in (parsed.get("episodes") or []) if isinstance(x, dict)]
            except Exception as exc:
                logger.warning("LLM 后台记忆提炼失败，切换确定性规则回退: %s", exc)

        if not parsed_by_llm:
            raw_facts, raw_episodes = _rule_based_extract_candidates(messages)

        # 1. 写入精确事实（全部按 AUTO_EXTRACTED 最低权威入库，严格尊重 locked 与高权威防覆写）
        for item in raw_facts[:10]:
            entity = str(item.get("entity") or "").strip()
            key = str(item.get("key") or "").strip()
            value = str(item.get("value") or "").strip()
            if not entity or not key or not value:
                continue
            if contains_sensitive_secret(value) is not None:
                report.skipped_secrets += 1
                continue
            cat_str = str(item.get("category") or "other").strip().lower()
            try:
                category = FactCategory(cat_str)
            except ValueError:
                category = FactCategory.OTHER
            card_str = str(item.get("cardinality") or "single").strip().lower()
            cardinality = FactCardinality.MULTI if card_str == "multi" else FactCardinality.SINGLE
            try:
                confidence = float(item.get("confidence", 0.8))
            except (TypeError, ValueError):
                confidence = 0.8
            note = str(item.get("note") or "后台自动提炼").strip()[:300]

            try:
                res = await self._store.upsert_fact(
                    entity=entity,
                    key=key,
                    value=value,
                    category=category,
                    scope=scope,
                    cardinality=cardinality,
                    source=FactSource.AUTO_EXTRACTED,
                    locked=False,
                    confidence=max(0.1, min(1.0, confidence)),
                    note=note,
                    source_session_id=session_id,
                    source_run_id=run_id,
                )
            except ValueError:
                report.skipped_secrets += 1
                continue

            if res.action in ("created", "appended"):
                report.facts_added += 1
            elif res.action == "updated":
                report.facts_updated += 1
            elif res.action == "conflict_pending":
                report.facts_conflicted += 1

        # 2. 写入或去重合并情景记忆
        for item in raw_episodes[:5]:
            title = str(item.get("title") or "").strip()
            summary = str(item.get("summary") or "").strip()
            if not title or not summary:
                continue
            if contains_sensitive_secret(title) or contains_sensitive_secret(summary):
                report.skipped_secrets += 1
                continue
            entities = [str(e).strip() for e in (item.get("entities") or []) if str(e).strip()]
            tags = [str(t).strip() for t in (item.get("tags") or []) if str(t).strip()]
            try:
                importance = max(1, min(5, int(item.get("importance", 3))))
            except (TypeError, ValueError):
                importance = 3
            resolves_topic = str(item.get("resolves_topic") or "").strip()

            embed_input = f"{title}\n{summary}\n{' '.join(entities)}"
            embedding = await self._embedding.embed_text(embed_input) if self._embedding.enabled else None

            # 若新事件解决了历史问题，将对应旧情景标记为 resolved
            supersedes_id: Optional[str] = None
            if resolves_topic:
                old_hits = await self._store.search_episodes(
                    query=resolves_topic, scope=scope, limit=2, query_embedding=embedding
                )
                if old_hits and old_hits[0].score >= 0.55 and old_hits[0].episode.status == EpisodeStatus.ACTIVE:
                    await self._store.update_episode(
                        old_hits[0].episode.episode_id,
                        status=EpisodeStatus.RESOLVED,
                        actor="consolidator",
                    )
                    supersedes_id = old_hits[0].episode.episode_id

            # 相似度查重：避免反复写入雷同情景记忆
            similar = await self._store.search_episodes(
                query=f"{title} {summary}",
                scope=scope,
                limit=2,
                query_embedding=embedding,
            )
            if (
                similar
                and similar[0].episode.status == EpisodeStatus.ACTIVE
                and similar[0].score >= 0.80
                and supersedes_id is None
            ):
                target = similar[0].episode
                merged_entities = list(dict.fromkeys([*target.entities, *entities]))
                merged_tags = list(dict.fromkeys([*target.tags, *tags]))
                await self._store.update_episode(
                    target.episode_id,
                    summary=summary if len(summary) >= len(target.summary) else target.summary,
                    entities=merged_entities,
                    tags=merged_tags,
                    importance=max(target.importance, importance),
                    embedding=embedding,
                    actor="consolidator",
                )
                report.episodes_merged += 1
            else:
                try:
                    await self._store.create_episode(
                        title=title,
                        summary=summary,
                        scope=scope,
                        entities=entities,
                        tags=tags,
                        importance=importance,
                        source_type=EpisodeSourceType.CHAT,
                        source_session_id=session_id,
                        source_run_id=run_id,
                        supersedes_id=supersedes_id,
                        embedding=embedding,
                    )
                    report.episodes_created += 1
                except ValueError:
                    report.skipped_secrets += 1

        return report
