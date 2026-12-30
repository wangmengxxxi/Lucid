"""Host 层工具路由器：结合意图关键词、已激活 Skill 推荐与数量上限动态精选工具子集。"""

from dataclasses import dataclass
import re
from typing import Iterable, Sequence

from lucid.mcp import ToolDescriptor

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def _extract_tokens(text: str) -> set[str]:
    """提取英文词项与中文 2-gram，无需外部中文分词库即可完成高精度轻量匹配。"""
    lowered = text.lower()
    tokens: set[str] = set(_WORD_RE.findall(lowered))
    for run in _CJK_RE.findall(lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


@dataclass(frozen=True)
class RouteDecision:
    """单轮路由决策结果（供前端 X-Ray 透明展示工具筛选依据）。"""

    selected: list[ToolDescriptor]
    total_available: int
    strategy: str
    pinned_names: list[str]

    @property
    def selected_names(self) -> list[str]:
        return [d.name for d in self.selected]


class ToolRouter:
    """当多 MCP 聚合工具较多时按相关性动态裁剪工具池，防止上下文膨胀与选错工具。"""

    def __init__(self, *, max_tools: int = 15) -> None:
        self._max_tools = max(4, max_tools)

    def route(
        self,
        descriptors: Sequence[ToolDescriptor],
        *,
        query: str,
        pinned_hints: Iterable[str] = (),
    ) -> RouteDecision:
        all_items = list(descriptors)
        if not all_items:
            return RouteDecision(selected=[], total_available=0, strategy="empty", pinned_names=[])

        hints = {h.strip().lower() for h in pinned_hints if h and h.strip()}

        always_keep: list[ToolDescriptor] = []
        mcp_candidates: list[ToolDescriptor] = []
        pinned_mcp: list[ToolDescriptor] = []

        for desc in all_items:
            if desc.source in ("builtin", "skill"):
                always_keep.append(desc)
                continue
            if self._matches_hint(desc, hints):
                pinned_mcp.append(desc)
            else:
                mcp_candidates.append(desc)

        if len(all_items) <= self._max_tools:
            ordered = always_keep + pinned_mcp + mcp_candidates
            return RouteDecision(
                selected=ordered,
                total_available=len(all_items),
                strategy="full_bind",
                pinned_names=[d.name for d in pinned_mcp],
            )

        budget = max(0, self._max_tools - len(always_keep) - len(pinned_mcp))
        query_tokens = _extract_tokens(query)
        scored: list[tuple[int, int, ToolDescriptor]] = []
        for idx, desc in enumerate(mcp_candidates):
            haystack = " ".join(
                [desc.name, desc.raw_name, desc.server_name or "", desc.description, *desc.tags]
            )
            doc_tokens = _extract_tokens(haystack)
            overlap = len(query_tokens & doc_tokens)
            # 额外加权：直接包含服务名或原始工具名
            q_lower = query.lower()
            if desc.server_name and desc.server_name.lower() in q_lower:
                overlap += 6
            if desc.raw_name and desc.raw_name.lower() in q_lower:
                overlap += 8
            scored.append((overlap, -idx, desc))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_mcp = [item[2] for item in scored[:budget]]
        selected = always_keep + pinned_mcp + chosen_mcp

        return RouteDecision(
            selected=selected,
            total_available=len(all_items),
            strategy="top_k_routed",
            pinned_names=[d.name for d in pinned_mcp],
        )

    @staticmethod
    def _matches_hint(desc: ToolDescriptor, hints: set[str]) -> bool:
        if not hints:
            return False
        candidates = {
            desc.name.lower(),
            desc.raw_name.lower(),
            (desc.server_name or "").lower(),
        }
        return bool(candidates & hints)
