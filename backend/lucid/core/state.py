"""Agent 状态定义与双阈值上下文裁剪（按完整回合 + 估算 Token 上限）。"""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """LangGraph 状态托盘。"""

    messages: Annotated[list[BaseMessage], add_messages]
    summary: str


def estimate_text_tokens(text: str) -> int:
    """轻量中英文混合 Token 估算（无需外挂词表文件，中文按 ~1.5 字符/token，英文按 ~4 字符/token）。"""
    if not text:
        return 0
    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_count = len(text) - cjk_count
    return max(1, int(cjk_count * 0.75 + other_count / 4.0) + 1)


def estimate_messages_tokens(messages: list[BaseMessage]) -> int:
    """估算整组消息列表的 Token 占用。"""
    total = 0
    for msg in messages:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        total += estimate_text_tokens(content) + 6
    return total


def trim_context_messages(
    messages: list[BaseMessage],
    *,
    trigger_turns: int = 20,
    keep_turns: int = 8,
    max_tokens: int = 12000,
) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """按完整用户回合（HumanMessage → 对应 AI/Tool 消息）执行双阈值裁剪。

    当回合数达到 trigger_turns 或估算 Token 超过 max_tokens 时触发裁剪，
    保留最近 keep_turns 轮（并在 Token 仍超限时至少保留最新 1 轮），返回 (kept, discarded)。
    """
    if keep_turns < 1 or trigger_turns < 1 or keep_turns > trigger_turns:
        raise ValueError("需要满足 1 <= keep_turns <= trigger_turns")

    non_system = [m for m in messages if not isinstance(m, SystemMessage)]
    if not non_system:
        return [], []

    turns: list[list[BaseMessage]] = []
    current_turn: list[BaseMessage] = []
    for msg in non_system:
        if isinstance(msg, HumanMessage):
            if current_turn:
                turns.append(current_turn)
            current_turn = [msg]
        else:
            if current_turn:
                current_turn.append(msg)
            else:
                current_turn = [msg]
    if current_turn:
        turns.append(current_turn)

    total_tokens = estimate_messages_tokens(non_system)
    if len(turns) < trigger_turns and total_tokens <= max_tokens:
        return list(non_system), []

    effective_keep = min(keep_turns, len(turns))
    while effective_keep > 1:
        candidate = [m for turn in turns[-effective_keep:] for m in turn]
        if estimate_messages_tokens(candidate) <= max_tokens:
            break
        effective_keep -= 1

    kept_turns = turns[-effective_keep:]
    discarded_turns = turns[:-effective_keep]

    kept = [m for turn in kept_turns for m in turn]
    discarded = [m for turn in discarded_turns for m in turn]
    return kept, discarded
