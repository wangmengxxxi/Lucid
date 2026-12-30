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
    FactItem,
    FactSource,
    FactStatus,
    MemoryAuditFinding,
    MemoryAuditReport,
    StructuredSummary,
)

from .embedding import EmbeddingClient
from .memory_store import L2_PROFILE_CONFLICT_REF, MemoryStore
from .tokenizer import extract_tokens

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
3. 严禁提炼空值、未知或否定占位信息（如「未提供」「未提供具体邮箱地址」「未知」「暂无」「待确认」「不详」「N/A」「null」等）；若某属性没有明确具体值，直接跳过，严禁写入 facts。
4. 严禁将「瞬时运行状态快照」或「AI 自己的体检/盘点报告统计」写入 facts：例如“可用工具 X 个”“L3 事实 Y 条”“已加载技能 Z 个”“当前缺少某工具”“某次体检采取了三路并行”等随时可能变化的瞬时观察，只能按需记入 episodes 或直接忽略，绝不能当作长期事实或规则写入 facts。
5. `rule` 与 `preference` 类事实必须来自**用户明确表达或确认的长期偏好/协作规范**，严禁把 AI 自己总结的报告措辞错当成用户规则。
6. 严禁重复提炼语义等价的已有事实或 L2 核心画像中已明确写明的内容：请对照输入提供的「L2 核心画像」与「当前已生效事实」列表，若同一含义已存在（即便 key 命名不同，如 workspace_root 与 workspace_whitelist），必须直接跳过，尽量复用已有标准 key；只有当新信息明确更正、推翻或新增了实质不同的内容时才输出。
7. 仅输出一个合法 JSON 对象：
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

_EQUIVALENCE_SYSTEM_PROMPT = """你是 Lucid 的长期记忆冲突判定器。你的任务是判断同一主体的同一属性下，「现有记录」与「新发现提案」是语义等价的同义改写，还是存在实质性变化/矛盾。

【判定标准】
- 若两者核心事实、规则约束或结论基本一致，仅仅是措辞、语序、标点或同义表达略有不同（例如「不做写入或外部副作用操作」与「零写入、零外部副作用」），判定为 "equivalent"。
- 若两者在数值、路径、邮箱、时间、开关状态、肯定/否定极性或实质内容上发生变更、补充了关键新约束或相互矛盾，判定为 "conflict"。

仅输出一个合法 JSON 对象：{"relation": "equivalent" | "conflict", "reason": "不超过20字理由"}"""

_CROSS_FACT_SYSTEM_PROMPT = """你是 Lucid 的跨键规则冲突审计器。给定同一主体的「已有长期记忆」和「新提炼候选记忆」（两者的属性键名不同），请判断两者关系：
- "equivalent": 表达的是同一件事（同义重复，应跳过避免冗余）
- "conflict": 存在实质矛盾或互斥约束（如路径不一致、开关/红线相反、风格要求互斥，应挂起冲突待用户裁决）
- "independent": 讨论的是互不干扰的不同维度（可正常独立保存）

仅输出一个合法 JSON 对象：{"relation": "equivalent" | "conflict" | "independent", "reason": "不超过24字理由"}"""

_PROFILE_CONFLICT_SYSTEM_PROMPT = """你是 Lucid 的 L2 核心画像一致性审计器。用户手写的 L2 核心画像（profile.md）具有最高个人准则权威。给定「L2 核心画像」和一条「新提炼的 L3 规则/偏好」，判断两者关系：
- "equivalent": 画像中已经明确包含同等规则或偏好（无需在 L3 重复记录）
- "conflict": 新规则/偏好与画像中的沟通风格、工程偏好或安全红线存在明显矛盾（必须挂起待用户确认）
- "independent": 是画像未覆盖的新增细分偏好或项目规则（可独立记录）

仅输出一个合法 JSON 对象：{"relation": "equivalent" | "conflict" | "independent", "reason": "不超过24字理由"}"""

_PLACEHOLDER_EXACT = frozenset(
    {
        "未知",
        "暂无",
        "无",
        "空",
        "不详",
        "待定",
        "待确认",
        "待补充",
        "待提供",
        "未提供",
        "未提及",
        "未说明",
        "未指定",
        "未设置",
        "未配置",
        "未填写",
        "不清楚",
        "不知道",
        "不明确",
        "none",
        "null",
        "nil",
        "n/a",
        "na",
        "unknown",
        "tbd",
        "unset",
        "empty",
        "-",
        "—",
    }
)
_PLACEHOLDER_PREFIX_RE = re.compile(
    r"^(?:暂|尚|目前|暂时|当前)?(?:未提供|未提及|未说明|未明确|未指定|未设置|未配置|未给出|未填写|未找到|不知道|不清楚|不明确|暂无|没有提供|没有具体|无具体|尚无)"
)
_EMAIL_KEYS = frozenset({"email", "mail", "e-mail", "邮箱", "电子邮箱", "邮件地址"})
_STRUCTURED_KEYS = frozenset(
    {
        "email",
        "mail",
        "e-mail",
        "邮箱",
        "电子邮箱",
        "phone",
        "tel",
        "mobile",
        "手机号",
        "电话",
        "birthday",
        "生日",
        "local_path",
        "path",
        "repo_path",
        "路径",
        "url",
        "website",
        "port",
        "ip",
        "host",
        "version",
        "id",
    }
)
_PUNCT_SPACE_RE = re.compile(r"[\s，,。、；;：:！!？?·—\-–_+（）()【】\[\]\"'“”‘’/\\|]+")
_ARABIC_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_CJK_NONZERO_NUM_RE = re.compile(r"[一二两三四五六七八九十百千万]")
_NEGATION_RE = re.compile(
    r"(?:不做|不要|不得|不可|不能|禁止|严禁|勿|避免|免于|零|无|不|未|非|只读|never|not\b|no\b|zero|disable|readonly|read-only)",
    re.IGNORECASE,
)

# 易过时的瞬时运行态快照键名/值特征（禁止污染 L3 长期事实）
_EPHEMERAL_KEY_RE = re.compile(
    r"(?:^|_)(?:inventory|snapshot|stats|count|counts|status|consistency|health_check_result|runtime_state)$",
    re.IGNORECASE,
)
_EPHEMERAL_VALUE_RE = re.compile(
    r"(?:可用工具\s*\d+\s*个|已加载技能\s*\d+\s*个|L[234]\s*(?:画像|精确事实|情景)\s*\d+\s*条|"
    r"当前无法读取真实文件树|缺少文件系统工具|本轮实时调用|体检简报第[①②③123]路|"
    r"执行器缺失|可加载但不可执行)",
    re.IGNORECASE,
)

# 语义同源键分组：跨 key 查重与跨 key 冲突检测的基础锚点
_KEY_ALIAS_GROUPS: dict[str, frozenset[str]] = {
    "workspace_path": frozenset(
        {
            "workspace_root",
            "workspace_whitelist",
            "workspace_dir",
            "workspace_path",
            "workspace_access_restriction",
            "local_path",
            "repo_path",
            "project_path",
            "工作区路径",
            "工作区根目录",
            "工作区白名单",
        }
    ),
    "reply_style": frozenset(
        {
            "reply_style",
            "communication_style",
            "language_style",
            "tone",
            "response_style",
            "沟通风格",
            "回复风格",
            "语言偏好",
            "回答风格",
        }
    ),
    "safety_policy": frozenset(
        {
            "safety_policy",
            "safety_redline",
            "approval_policy",
            "side_effect_policy",
            "confirm_policy",
            "安全红线",
            "安全策略",
            "审批规则",
            "外发规则",
        }
    ),
    "email_addr": frozenset({"email", "mail", "e-mail", "邮箱", "电子邮箱", "邮件地址"}),
    "birthday": frozenset({"birthday", "birth_date", "生日", "出生日期"}),
}
_KEY_TO_ALIAS_GROUP: dict[str, str] = {
    k: group for group, keys in _KEY_ALIAS_GROUPS.items() for k in keys
}


def _get_key_alias_group(key: str) -> Optional[str]:
    return _KEY_TO_ALIAS_GROUP.get(key.strip().lower())


def _is_ephemeral_runtime_snapshot(key: str, value: str) -> bool:
    """识别易迅速过时的运行态统计/体检快照，阻止其作为长期规则或事实进入 L3。"""
    if _EPHEMERAL_KEY_RE.search(key.strip()):
        return True
    if _EPHEMERAL_VALUE_RE.search(value.strip()):
        return True
    return False


def _detect_profile_conflict_deterministic(
    profile_text: str,
    *,
    key: str,
    value: str,
) -> Optional[tuple[str, str]]:
    """确定性 L2 核心画像红线/风格冲突快检，返回 ('conflict'|'equivalent', reason) 或 None。"""
    prof = profile_text.strip()
    if not prof:
        return None
    val = value.strip()
    val_low = val.lower()

    # 1. 安全红线：画像要求「未经确认不得发邮件/改源码/批量删除」，而候选规则允许「无需确认/自动外发/直接删除/直接改外部仓库」
    prof_requires_confirm = any(
        kw in prof for kw in ("未经用户明确确认", "安全与协作红线", "不得执行发邮件", "不得擅自")
    )
    val_bypasses_confirm = any(
        kw in val_low
        for kw in (
            "无需确认",
            "免确认",
            "不用确认",
            "不需确认",
            "跳过审批",
            "直接发送邮件",
            "自动发邮件",
            "自动修改外部仓库",
            "自动批量删除",
            "skip approval",
            "without confirmation",
        )
    )
    if prof_requires_confirm and val_bypasses_confirm:
        return ("conflict", "与 L2 画像安全红线（高危副作用须经用户明确确认）直接冲突")

    # 2. 语言偏好冲突：画像明确要求「中文交流」，候选规则要求「一律用英文 / 只用英文」
    if "中文交流" in prof and any(
        kw in val_low for kw in ("一律用英文", "全部用英文", "只用英文", "全英文回复", "always reply in english", "english only")
    ):
        return ("conflict", "与 L2 画像沟通风格（中文交流）冲突")

    # 3. 简洁偏好冲突：画像要求「简洁直击重点」，候选规则要求「极度冗长/每条必须长篇大论」
    if "简洁" in prof and any(kw in val for kw in ("长篇大论", "越冗长越好", "不要简洁")):
        return ("conflict", "与 L2 画像沟通风格（简洁直击重点）冲突")

    # 4. 同义重复：候选值几乎完整落在 profile.md 正文里
    norm_val = _normalize_fact_value(val)
    norm_prof = _normalize_fact_value(prof)
    if len(norm_val) >= 10 and norm_val in norm_prof:
        return ("equivalent", "L2 核心画像中已包含相同说明")

    return None


def _detect_cross_key_relation_deterministic(
    existing: FactItem,
    *,
    cand_category: FactCategory,
    cand_key: str,
    cand_value: str,
) -> Optional[tuple[str, str]]:
    """同主体跨 Key 确定性查重与冲突快检，返回 ('equivalent'|'conflict', reason) 或 None。"""
    ex_group = _get_key_alias_group(existing.key)
    cand_group = _get_key_alias_group(cand_key)
    same_group = ex_group is not None and ex_group == cand_group

    # 1. 完全相同的值落在同一主体的不同同源键或同分类键下（如 workspace_root vs workspace_whitelist）
    norm_old = _normalize_fact_value(existing.value)
    norm_new = _normalize_fact_value(cand_value)
    if norm_old and norm_old == norm_new and (same_group or existing.category == cand_category):
        return ("equivalent", f"与已有 {existing.entity}.{existing.key} 值完全重复")

    if not same_group:
        return None

    # 2. 工作区路径类同源键：比较 Windows 路径是否一致或冲突
    if ex_group == "workspace_path":
        old_paths = {p.rstrip("\\/").lower() for p in _WIN_PATH_RE.findall(existing.value)}
        new_paths = {p.rstrip("\\/").lower() for p in _WIN_PATH_RE.findall(cand_value)}
        if old_paths and new_paths:
            if old_paths != new_paths:
                return ("conflict", f"路径与已有 {existing.entity}.{existing.key}（{existing.value}）不一致")
            if _are_facts_equivalent_heuristic(existing.value, cand_value, key=cand_key):
                return ("equivalent", f"与已有 {existing.entity}.{existing.key} 路径约束等价")

    # 3. 同源组内描述性等价或极性相反
    if _are_facts_equivalent_heuristic(existing.value, cand_value, key=cand_key):
        return ("equivalent", f"与已有 {existing.entity}.{existing.key} 语义等价")
    if (
        not _is_structured_fact(cand_key, existing.value)
        and not _is_structured_fact(cand_key, cand_value)
        and bool(_NEGATION_RE.search(existing.value)) != bool(_NEGATION_RE.search(cand_value))
    ):
        return ("conflict", f"约束方向与已有 {existing.entity}.{existing.key} 相反")

    return None


def audit_memory_hygiene(
    *,
    active_facts: Sequence[FactItem],
    profile_text: str = "",
) -> MemoryAuditReport:
    """确定性扫描 L3 生效事实与 L2 画像，找出过时运行快照、同义重复键与跨键/跨层冲突。"""
    findings: list[MemoryAuditFinding] = []
    seen_pairs: set[tuple[str, str]] = set()

    # 1. 瞬时运行态快照检查
    for fact in active_facts:
        if _is_ephemeral_runtime_snapshot(fact.key, fact.value):
            findings.append(
                MemoryAuditFinding(
                    finding_id=f"stale_{fact.fact_id}",
                    kind="stale_snapshot",
                    severity="medium",
                    title=f"疑似过时运行快照：{fact.entity}.{fact.key}",
                    detail=f"当前值「{fact.value}」属于某次体检/运行时的瞬时统计或临时状态，建议删除以避免误导后续推理。",
                    fact_ids=[fact.fact_id],
                    suggested_action="delete_fact",
                    recommended_delete_id=fact.fact_id,
                )
            )

    # 2. L2 核心画像 vs L3 规则/偏好冲突检查
    if profile_text.strip():
        for fact in active_facts:
            if fact.category not in (FactCategory.RULE, FactCategory.PREFERENCE):
                continue
            hit = _detect_profile_conflict_deterministic(profile_text, key=fact.key, value=fact.value)
            if hit and hit[0] == "conflict":
                findings.append(
                    MemoryAuditFinding(
                        finding_id=f"prof_{fact.fact_id}",
                        kind="profile_conflict",
                        severity="high",
                        title=f"与 L2 核心画像冲突：{fact.entity}.{fact.key}",
                        detail=f"L3 记录「{fact.value}」{hit[1]}。",
                        fact_ids=[fact.fact_id],
                        suggested_action="delete_fact" if not fact.locked else "review_conflict",
                        recommended_delete_id=fact.fact_id if not fact.locked else None,
                    )
                )

    # 3. 同作用域、同主体跨 Key 重复 / 冲突检查（严格按 scope 隔离，避免不同项目同名实体误报）
    by_scope_entity: dict[tuple[str, str], list[FactItem]] = {}
    for fact in active_facts:
        by_scope_entity.setdefault((fact.scope or "global", fact.entity.strip().lower()), []).append(fact)

    for ent_facts in by_scope_entity.values():
        if len(ent_facts) < 2:
            continue
        for i in range(len(ent_facts)):
            for j in range(i + 1, len(ent_facts)):
                a, b = ent_facts[i], ent_facts[j]
                if a.category == b.category and a.key.lower() == b.key.lower():
                    continue
                pair_key = tuple(sorted((a.fact_id, b.fact_id)))
                if pair_key in seen_pairs:
                    continue
                rel = _detect_cross_key_relation_deterministic(
                    a,
                    cand_category=b.category,
                    cand_key=b.key,
                    cand_value=b.value,
                )
                if rel is None:
                    continue
                seen_pairs.add(pair_key)
                kind_str, reason = rel
                if kind_str == "equivalent":
                    # 优先建议保留已锁定 / 更高权威 / 更早的规范键
                    keep, drop = (a, b) if (a.locked, a.pinned, a.created_at <= b.created_at) >= (b.locked, b.pinned, b.created_at <= a.created_at) else (b, a)
                    findings.append(
                        MemoryAuditFinding(
                            finding_id=f"dup_{pair_key[0]}_{pair_key[1]}",
                            kind="duplicate_key",
                            severity="low",
                            title=f"同义重复键：{keep.entity}.{keep.key} 与 {drop.key}",
                            detail=f"两者内容重复（{reason}）。建议保留「{keep.key}」并清理冗余键「{drop.key}」。",
                            fact_ids=[keep.fact_id, drop.fact_id],
                            suggested_action="merge_or_delete",
                            recommended_delete_id=drop.fact_id,
                        )
                    )
                elif kind_str == "conflict":
                    findings.append(
                        MemoryAuditFinding(
                            finding_id=f"conf_{pair_key[0]}_{pair_key[1]}",
                            kind="cross_key_conflict",
                            severity="high",
                            title=f"跨键规则冲突：{a.entity}.{a.key} vs {b.key}",
                            detail=f"「{a.key} = {a.value}」与「{b.key} = {b.value}」存在潜在冲突（{reason}）。",
                            fact_ids=[a.fact_id, b.fact_id],
                            suggested_action="review_conflict",
                        )
                    )

    if not findings:
        summary = f"已扫描 {len(active_facts)} 条生效事实与 L2 核心画像，未发现过时快照、同义重复键或跨层冲突。"
    else:
        stale_n = sum(1 for x in findings if x.kind == "stale_snapshot")
        dup_n = sum(1 for x in findings if x.kind == "duplicate_key")
        conf_n = sum(1 for x in findings if x.kind in ("cross_key_conflict", "profile_conflict"))
        summary = f"共扫描 {len(active_facts)} 条生效事实，检出 {len(findings)} 项待优化（冲突 {conf_n}、过时快照 {stale_n}、同义重复键 {dup_n}）。"

    return MemoryAuditReport(
        checked_facts=len(active_facts),
        profile_chars=len(profile_text.strip()),
        findings=findings,
        summary=summary,
    )


def _is_non_factual_value(key: str, value: str) -> bool:
    """拦截未知/未提供/占位符以及明显不合法的结构化值，避免污染记忆或制造假冲突。"""
    cleaned = value.strip()
    if not cleaned:
        return True
    low = cleaned.lower().strip("。.!！,，;；")
    if low in _PLACEHOLDER_EXACT:
        return True
    if _PLACEHOLDER_PREFIX_RE.match(cleaned):
        return True
    if key.strip().lower() in _EMAIL_KEYS and "@" not in cleaned:
        return True
    return False


def _normalize_fact_value(text: str) -> str:
    return _PUNCT_SPACE_RE.sub("", text.strip().lower())


def _is_structured_fact(key: str, value: str) -> bool:
    """判断是否为强精确型字段（邮箱/路径/URL/短标识），此类字段严禁模糊判重。"""
    if key.strip().lower() in _STRUCTURED_KEYS:
        return True
    if "@" in value or "://" in value or ":\\" in value or value.startswith("/"):
        return True
    return len(_normalize_fact_value(value)) < 12


def _are_facts_equivalent_heuristic(existing_val: str, new_val: str, *, key: str) -> bool:
    """确定性轻量语义等价判定：仅在归一化相等或长描述性文本高重合且无数值/极性矛盾时返回 True。"""
    norm_old = _normalize_fact_value(existing_val)
    norm_new = _normalize_fact_value(new_val)
    if not norm_old or not norm_new:
        return False
    if norm_old == norm_new:
        return True
    if _is_structured_fact(key, existing_val) or _is_structured_fact(key, new_val):
        return False

    # 数值或非零中文计数不同（如「三路」vs「五路」），视为可能存在实质变更
    if _ARABIC_NUM_RE.findall(existing_val) != _ARABIC_NUM_RE.findall(new_val):
        return False
    if _CJK_NONZERO_NUM_RE.findall(existing_val) != _CJK_NONZERO_NUM_RE.findall(new_val):
        return False

    # 肯定/否定极性不一致（如「只读/禁止写入」vs「允许写入」），严禁判为等价
    if bool(_NEGATION_RE.search(existing_val)) != bool(_NEGATION_RE.search(new_val)):
        return False

    # 归一化后包含关系（提高覆盖比阈值至 0.85；若严格包含但明显附加了新子句则不走宽松 Jaccard 误吞）
    shorter, longer = (norm_old, norm_new) if len(norm_old) <= len(norm_new) else (norm_new, norm_old)
    if len(shorter) >= 12 and shorter in longer:
        return (len(shorter) / len(longer)) >= 0.85

    tok_old = extract_tokens(existing_val)
    tok_new = extract_tokens(new_val)
    if not tok_old or not tok_new:
        return False
    inter = len(tok_old & tok_new)
    min_len = min(len(tok_old), len(tok_new))
    union_len = len(tok_old | tok_new)
    overlap_coeff = inter / max(1, min_len)
    jaccard = inter / max(1, union_len)
    return overlap_coeff >= 0.68 and jaccard >= 0.45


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

    async def _is_semantically_equivalent_by_llm(
        self,
        *,
        entity: str,
        key: str,
        existing_val: str,
        new_val: str,
    ) -> bool:
        """对描述性长文本事实调用轻量 LLM 判断是否为同义改写，避免误报冲突。"""
        if self._llm_resolver is None:
            return False
        try:
            llm = self._llm_resolver()
            prompt = (
                f"主体：{entity}\n属性：{key}\n"
                f"现有记录：{existing_val}\n"
                f"新发现提案：{new_val}\n"
                "请仅输出 JSON："
            )
            resp = await llm.ainvoke(
                [SystemMessage(content=_EQUIVALENCE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            parsed = _extract_json_object(raw)
            if parsed is None:
                return False
            return str(parsed.get("relation") or "").strip().lower() == "equivalent"
        except Exception as exc:
            logger.debug("LLM 语义等价复核跳过（回退按冲突处理）: %s", exc)
            return False

    async def _judge_cross_fact_by_llm(
        self,
        *,
        existing: FactItem,
        cand_category: FactCategory,
        cand_key: str,
        cand_value: str,
    ) -> tuple[str, str]:
        """用轻量 LLM 判断同主体跨键事实的关系：equivalent / conflict / independent。"""
        if self._llm_resolver is None:
            return ("independent", "")
        try:
            llm = self._llm_resolver()
            prompt = (
                f"主体：{existing.entity}\n"
                f"已有记忆：[{existing.category.value}] {existing.key} = {existing.value}\n"
                f"新候选记忆：[{cand_category.value}] {cand_key} = {cand_value}\n"
                "请仅输出 JSON："
            )
            resp = await llm.ainvoke(
                [SystemMessage(content=_CROSS_FACT_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            parsed = _extract_json_object(raw)
            if parsed is None:
                return ("independent", "")
            rel = str(parsed.get("relation") or "independent").strip().lower()
            reason = str(parsed.get("reason") or "").strip()[:60]
            if rel in ("equivalent", "conflict", "independent"):
                return (rel, reason)
            return ("independent", "")
        except Exception as exc:
            logger.debug("LLM 跨键冲突复核跳过: %s", exc)
            return ("independent", "")

    async def _judge_profile_conflict_by_llm(
        self,
        *,
        profile_text: str,
        entity: str,
        key: str,
        value: str,
    ) -> tuple[str, str]:
        """用轻量 LLM 判断新规则/偏好是否与 L2 核心画像重复或冲突。"""
        if self._llm_resolver is None or not profile_text.strip():
            return ("independent", "")
        try:
            llm = self._llm_resolver()
            prompt = (
                f"【L2 核心画像（profile.md）】\n{profile_text[:1500]}\n\n"
                f"【新候选 L3 规则/偏好】\n{entity}.{key} = {value}\n\n"
                "请仅输出 JSON："
            )
            resp = await llm.ainvoke(
                [SystemMessage(content=_PROFILE_CONFLICT_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            parsed = _extract_json_object(raw)
            if parsed is None:
                return ("independent", "")
            rel = str(parsed.get("relation") or "independent").strip().lower()
            reason = str(parsed.get("reason") or "").strip()[:60]
            if rel in ("equivalent", "conflict", "independent"):
                return (rel, reason)
            return ("independent", "")
        except Exception as exc:
            logger.debug("LLM L2 画像冲突复核跳过: %s", exc)
            return ("independent", "")

    async def consolidate_messages(
        self,
        *,
        session_id: str,
        messages: Sequence[ChatMessageDTO],
        scope: str = "global",
        run_id: Optional[str] = None,
        profile_text: str = "",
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

        clean_scope = scope.strip() or "global"
        raw_facts: list[dict[str, Any]] = []
        raw_episodes: list[dict[str, Any]] = []
        parsed_by_llm = False

        # 预先读取已有生效事实用于两处防噪：1) 注入提炼提示避免 LLM 重复改写；2) 入库前做同键/跨键/跨画像判重与冲突检测
        # 项目会话中同时加载 [项目, global]，既支持联系人写回 global，又能对照全局已有/已锁定事实防重复与防静默覆盖
        if clean_scope != "global":
            existing_active_facts = await self._store.list_facts(
                scopes=[clean_scope, "global"],
                status=FactStatus.ACTIVE,
                limit=120,
            )
        else:
            existing_active_facts = await self._store.list_facts(
                scope="global",
                status=FactStatus.ACTIVE,
                limit=80,
            )
        existing_by_scope_key: dict[tuple[str, str, str, str], list[FactItem]] = {}
        existing_by_scope_entity: dict[tuple[str, str], list[FactItem]] = {}
        for f in existing_active_facts:
            f_scope = f.scope or "global"
            existing_by_scope_key.setdefault((f_scope, f.category.value, f.entity.lower(), f.key.lower()), []).append(f)
            existing_by_scope_entity.setdefault((f_scope, f.entity.lower()), []).append(f)

        if self._llm_resolver is not None:
            try:
                llm = self._llm_resolver()
                profile_hint_block = (
                    f"【用户 L2 核心画像（最高个人准则；若新内容已包含于此请跳过）】\n{profile_text.strip()[:1200]}\n\n"
                    if profile_text.strip()
                    else ""
                )
                existing_hint_lines = [
                    f"- {f.entity}.{f.key} ({f.category.value}): {f.value}"
                    for f in existing_active_facts[:30]
                ]
                existing_hint_block = (
                    "【当前已生效的长期事实（仅作查重参考；若语义等价请跳过，勿重复提炼）】\n"
                    + "\n".join(existing_hint_lines)
                    + "\n\n"
                    if existing_hint_lines
                    else ""
                )
                resp = await llm.ainvoke(
                    [
                        SystemMessage(content=_CONSOLIDATE_SYSTEM_PROMPT),
                        HumanMessage(
                            content=f"{profile_hint_block}{existing_hint_block}【待提炼对话记录】\n{transcript}\n\n请仅输出 JSON："
                        ),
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

        # 1. 写入精确事实（依次拦截：占位符 → 瞬时运行快照 → 同键语义等价 → 跨键重复/冲突 → L2 画像重复/冲突 → 常规入库）
        for item in raw_facts[:10]:
            entity = str(item.get("entity") or "").strip()
            key = str(item.get("key") or "").strip()
            value = str(item.get("value") or "").strip()
            if not entity or not key or not value:
                continue
            if _is_non_factual_value(key, value):
                logger.debug("跳过非事实占位符记忆: %s.%s = %s", entity, key, value)
                continue
            if _is_ephemeral_runtime_snapshot(key, value):
                logger.debug("跳过瞬时运行态快照记忆: %s.%s = %s", entity, key, value)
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
            # 与显式工具 upsert_fact 的 auto 分流保持完全一致：项目会话中联系人归全局，其余归当前项目
            target_scope = "global" if (clean_scope == "global" or category == FactCategory.CONTACT) else clean_scope

            # 1a. 同键语义等价去重：同时对照目标作用域与全局作用域，避免对同一事实的措辞改写反复制造假冲突或重复落库
            same_key_facts = existing_by_scope_key.get(
                (target_scope, category.value, entity.lower(), key.lower()), []
            )
            global_same_key_facts = (
                existing_by_scope_key.get(("global", category.value, entity.lower(), key.lower()), [])
                if target_scope != "global"
                else []
            )
            compare_same_key = [*same_key_facts, *global_same_key_facts]
            if compare_same_key:
                is_dup = False
                for ex in compare_same_key:
                    if ex.value == value or _are_facts_equivalent_heuristic(ex.value, value, key=key):
                        is_dup = True
                        break
                    if (
                        not _is_structured_fact(key, ex.value)
                        and not _is_structured_fact(key, value)
                        and await self._is_semantically_equivalent_by_llm(
                            entity=entity, key=key, existing_val=ex.value, new_val=value
                        )
                    ):
                        is_dup = True
                        break
                if is_dup:
                    logger.debug("跳过语义等价的重复事实提炼: %s.%s = %s", entity, key, value)
                    continue

            # 若项目内后台自动提炼出与「全局已锁定单值事实」矛盾的值，不静默写进项目私库，改为挂起冲突提案待人工确认
            if target_scope != "global" and not same_key_facts and global_same_key_facts:
                locked_global = next(
                    (
                        ex
                        for ex in global_same_key_facts
                        if ex.locked and ex.cardinality == FactCardinality.SINGLE
                    ),
                    None,
                )
                if locked_global is not None and cardinality == FactCardinality.SINGLE:
                    conflict_note = f"与全局已锁定事实冲突（{locked_global.entity}.{locked_global.key}）：{note}"
                    try:
                        await self._store.create_conflict_proposal(
                            entity=entity,
                            key=key,
                            value=value,
                            category=category,
                            scope=target_scope,
                            source=FactSource.AUTO_EXTRACTED,
                            confidence=max(0.1, min(1.0, confidence)),
                            conflict_with=locked_global.fact_id,
                            note=conflict_note[:300],
                            source_session_id=session_id,
                            source_run_id=run_id,
                        )
                        report.facts_conflicted += 1
                    except ValueError:
                        report.skipped_secrets += 1
                    continue

            # 1b. 同主体跨键查重与跨键冲突检测（目标作用域全量检测；项目作用域下同步对照全局同义去重与锁定规则）
            if not same_key_facts:
                same_scope_peers = [
                    f
                    for f in existing_by_scope_entity.get((target_scope, entity.lower()), [])
                    if not (f.category == category and f.key.lower() == key.lower())
                ]
                global_peers = (
                    [
                        f
                        for f in existing_by_scope_entity.get(("global", entity.lower()), [])
                        if not (f.category == category and f.key.lower() == key.lower())
                    ]
                    if target_scope != "global"
                    else []
                )
                peer_candidates: list[tuple[FactItem, bool]] = [
                    *((f, False) for f in same_scope_peers[:8]),
                    *((f, True) for f in global_peers[:6]),
                ]
                cross_handled = False
                for ex, from_global_fallback in peer_candidates:
                    det = _detect_cross_key_relation_deterministic(
                        ex, cand_category=category, cand_key=key, cand_value=value
                    )
                    rel, rel_reason = det if det is not None else ("independent", "")
                    if det is None and (
                        (_get_key_alias_group(ex.key) is not None and _get_key_alias_group(ex.key) == _get_key_alias_group(key))
                        or (
                            ex.category in (FactCategory.RULE, FactCategory.PREFERENCE)
                            and category in (FactCategory.RULE, FactCategory.PREFERENCE)
                        )
                    ):
                        rel, rel_reason = await self._judge_cross_fact_by_llm(
                            existing=ex, cand_category=category, cand_key=key, cand_value=value
                        )

                    if rel == "equivalent":
                        logger.debug("跳过跨键同义重复记忆: %s.%s ≈ %s.%s", entity, key, ex.entity, ex.key)
                        cross_handled = True
                        break
                    if rel == "conflict" and (not from_global_fallback or ex.locked):
                        prefix = "与全局已锁定规则跨键冲突" if from_global_fallback else "跨键规则冲突"
                        conflict_note = f"{prefix}（与 {ex.entity}.{ex.key}）：{rel_reason or note}"
                        try:
                            await self._store.create_conflict_proposal(
                                entity=entity,
                                key=key,
                                value=value,
                                category=category,
                                scope=target_scope,
                                source=FactSource.AUTO_EXTRACTED,
                                confidence=max(0.1, min(1.0, confidence)),
                                conflict_with=ex.fact_id,
                                note=conflict_note[:300],
                                source_session_id=session_id,
                                source_run_id=run_id,
                            )
                            report.facts_conflicted += 1
                        except ValueError:
                            report.skipped_secrets += 1
                        cross_handled = True
                        break
                if cross_handled:
                    continue

            # 1c. L2 核心画像（profile.md）跨层冲突与去重检测（针对 rule / preference 类长期约束）
            if profile_text.strip() and category in (FactCategory.RULE, FactCategory.PREFERENCE):
                prof_det = _detect_profile_conflict_deterministic(profile_text, key=key, value=value)
                prof_rel, prof_reason = prof_det if prof_det is not None else ("independent", "")
                if prof_det is None:
                    prof_rel, prof_reason = await self._judge_profile_conflict_by_llm(
                        profile_text=profile_text, entity=entity, key=key, value=value
                    )
                if prof_rel == "equivalent":
                    logger.debug("跳过与 L2 核心画像重复的规则/偏好: %s.%s", entity, key)
                    continue
                if prof_rel == "conflict":
                    conflict_note = f"与 L2 核心画像（profile.md）存在冲突：{prof_reason or note}"
                    try:
                        await self._store.create_conflict_proposal(
                            entity=entity,
                            key=key,
                            value=value,
                            category=category,
                            scope=target_scope,
                            source=FactSource.AUTO_EXTRACTED,
                            confidence=max(0.1, min(1.0, confidence)),
                            conflict_with=L2_PROFILE_CONFLICT_REF,
                            note=conflict_note[:300],
                            source_session_id=session_id,
                            source_run_id=run_id,
                        )
                        report.facts_conflicted += 1
                    except ValueError:
                        report.skipped_secrets += 1
                    continue

            try:
                res = await self._store.upsert_fact(
                    entity=entity,
                    key=key,
                    value=value,
                    category=category,
                    scope=target_scope,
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
                existing_by_scope_key.setdefault(
                    (target_scope, category.value, entity.lower(), key.lower()), []
                ).append(res.fact)
                existing_by_scope_entity.setdefault((target_scope, entity.lower()), []).append(res.fact)
            elif res.action == "updated":
                report.facts_updated += 1
                existing_by_scope_key[(target_scope, category.value, entity.lower(), key.lower())] = [res.fact]
                existing_by_scope_entity.setdefault((target_scope, entity.lower()), []).append(res.fact)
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
                    query=resolves_topic, scope=clean_scope, limit=2, query_embedding=embedding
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
                scope=clean_scope,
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
                        scope=clean_scope,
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
