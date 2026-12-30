"""轻量中英文分词（2-gram + 词项）、时间线索解析、余弦相似度与 RRF 融合打分工具。"""

from datetime import datetime, timedelta, timezone
import math
import re
from typing import Iterable, Optional, Sequence

_WORD_RE = re.compile(r"[a-zA-Z0-9_./:@+-]{2,}")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")

# 常见无区分度中文单字/虚词片段
_STOP_TOKENS = frozenset(
    {
        "一下",
        "一个",
        "这个",
        "那个",
        "什么",
        "怎么",
        "可以",
        "帮我",
        "请问",
        "你好",
        "谢谢",
        "好的",
        "我们",
        "你们",
        "他们",
        "以及",
        "但是",
        "因为",
        "所以",
        "如果",
        "还是",
        "已经",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "have",
    }
)


def extract_tokens(text: str) -> set[str]:
    """提取英文词项与中文 2-gram，零外部中文分词依赖实现高质量混合匹配。"""
    if not text:
        return set()
    lowered = text.lower()
    tokens: set[str] = set()
    for word in _WORD_RE.findall(lowered):
        if word not in _STOP_TOKENS:
            tokens.add(word)
    for run in _CJK_RE.findall(lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            if len(run) <= 6 and run not in _STOP_TOKENS:
                tokens.add(run)
            for idx in range(len(run) - 1):
                gram = run[idx : idx + 2]
                if gram not in _STOP_TOKENS:
                    tokens.add(gram)
    return tokens


def build_search_tokens_text(*parts: str) -> str:
    """将多段文本标准化为空格分隔的索引词串（用于 PostgreSQL pg_trgm / 词法检索）。"""
    joined = " ".join(p.strip() for p in parts if p and p.strip())
    tokens = sorted(extract_tokens(joined))
    # 同时保留原始精简正文以支持精确短语/子串匹配
    compact = " ".join(joined.lower().split())[:1500]
    token_str = " ".join(tokens)[:2500]
    return f"{compact}\n{token_str}".strip()


def lexical_match_score(query: str, target_text: str, *, entities: Iterable[str] = ()) -> float:
    """计算查询与目标记忆的 0~1 词法综合匹配分（饱和分母防长问句稀释 + 高区分度词项加权 + 实体命中）。"""
    q_clean = " ".join(query.lower().split())
    t_clean = " ".join(target_text.lower().split())
    if not q_clean or not t_clean:
        return 0.0

    q_tokens = extract_tokens(q_clean)
    t_tokens = extract_tokens(t_clean)
    overlap_tokens = q_tokens & t_tokens

    coverage = 0.0
    strong_bonus = 0.0
    if q_tokens and overlap_tokens:
        # 饱和分母（类 BM25 饱和思想）：防止 20~30 字自然语言长问句因衔接词过多把核心关键词得分稀释过低
        effective_denom = min(len(q_tokens), 7)
        recall = min(1.0, len(overlap_tokens) / max(1, effective_denom))
        jaccard = len(overlap_tokens) / max(1, len(q_tokens | t_tokens))
        coverage = 0.80 * recall + 0.20 * jaccard

        # 英文标识符/专有名词（如 codex / removemessage / pgvector）区分度远高于普通虚词，额外加权
        strong_hits = [tok for tok in overlap_tokens if tok.isascii() and len(tok) >= 3]
        if strong_hits:
            strong_bonus = min(0.32, 0.16 * len(strong_hits))

    bonus = strong_bonus
    if len(q_clean) >= 2 and q_clean in t_clean:
        bonus += 0.28

    for ent in entities:
        ent_norm = ent.strip().lower()
        if len(ent_norm) >= 2 and ent_norm in q_clean:
            bonus += 0.30
            break

    return min(1.0, round(coverage + bonus, 4))


def cosine_similarity(vec_a: Optional[Sequence[float]], vec_b: Optional[Sequence[float]]) -> float:
    """纯 Python 余弦相似度，归一化映射到 [0.0, 1.0]。"""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    raw = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(0.0, min(1.0, (raw + 1.0) / 2.0 if raw < 0 else raw))


def recency_decay_score(
    event_time: datetime,
    *,
    now: Optional[datetime] = None,
    half_life_days: float = 30.0,
) -> float:
    """基于半衰期的时间新鲜度评分（范围 0.15 ~ 1.0）。"""
    ref = now or datetime.now(timezone.utc)
    if event_time.tzinfo is None:
        event_time = event_time.replace(tzinfo=timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (ref - event_time).total_seconds() / 86400.0)
    decay = math.exp(-math.log(2.0) * age_days / max(1.0, half_life_days))
    return round(0.15 + 0.85 * decay, 4)


def rrf_fuse_ranks(
    lexical_rank: Optional[int],
    vector_rank: Optional[int],
    *,
    k: int = 30,
) -> float:
    """倒数排名融合（RRF），归一化至 0~1 区间便于与规则阈值对齐。"""
    score = 0.0
    max_possible = 0.0
    if lexical_rank is not None:
        score += 1.0 / (k + lexical_rank)
        max_possible += 1.0 / (k + 1)
    if vector_rank is not None:
        score += 1.0 / (k + vector_rank)
        max_possible += 1.0 / (k + 1)
    if max_possible <= 0.0:
        return 0.0
    return round(min(1.0, score / max_possible), 4)


def format_pgvector_literal(embedding: Sequence[float]) -> str:
    """将浮点向量序列化为 pgvector 文本字面量（如 '[0.123456,-0.234567]'）。"""
    return "[" + ",".join(f"{float(x):.6f}" for x in embedding) + "]"


def parse_pgvector_literal(raw: object) -> Optional[list[float]]:
    """从 PostgreSQL 返回的 vector 文本或列表安全解析浮点向量。"""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    if isinstance(raw, str):
        stripped = raw.strip().lstrip("[").rstrip("]")
        if not stripped:
            return None
        return [float(part) for part in stripped.split(",") if part.strip()]
    return None


def detect_time_range_hint(
    query: str,
    *,
    now: Optional[datetime] = None,
) -> Optional[tuple[datetime, datetime]]:
    """从中文口语中提取常见相对时间区间线索（今天/昨天/前天/最近一周/上个月）。"""
    ref = now or datetime.now(timezone.utc)
    if "今天" in query or "今日" in query or "刚才" in query:
        start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        return start, ref + timedelta(hours=1)
    if "昨天" in query or "昨日" in query:
        end = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        start = end - timedelta(days=1)
        return start, end + timedelta(days=1)
    if "前天" in query:
        end = ref.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
        start = end - timedelta(days=1)
        return start, end + timedelta(days=1)
    if any(word in query for word in ("前几天", "最近几天", "这几天", "本周", "上周", "最近")):
        return ref - timedelta(days=14), ref + timedelta(hours=1)
    if any(word in query for word in ("上个月", "上月", "最近一个月")):
        return ref - timedelta(days=45), ref + timedelta(hours=1)
    return None
