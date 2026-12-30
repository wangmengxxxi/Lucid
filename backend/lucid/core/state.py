"""Agent 状态定义、原子回合切分、L1 工具输出视图折叠与双阈值上下文裁剪。"""

import re
from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages

_ARTIFACT_REF_RE = re.compile(r"artifact_id=(art_[a-zA-Z0-9_]+)")


class AgentState(TypedDict, total=False):
    """LangGraph 工作记忆状态托盘。"""

    messages: Annotated[list[BaseMessage], add_messages]
    summary: str
    summary_struct: dict[str, Any]
    recent_recall_ids: list[str]


def estimate_text_tokens(text: str) -> int:
    """轻量中英文混合 Token 估算（无需外挂词表文件，中文按 ~1.5 字符/token，英文按 ~4 字符/token）。"""
    if not text:
        return 0
    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_count = len(text) - cjk_count
    return max(1, int(cjk_count * 0.75 + other_count / 4.0) + 1)


def estimate_messages_tokens(messages: Sequence[BaseMessage]) -> int:
    """估算整组消息列表的 Token 占用。"""
    total = 0
    for msg in messages:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        total += estimate_text_tokens(content) + 6
    return total


def sanitize_dangling_tool_calls(
    messages: Sequence[BaseMessage],
    *,
    cancel_reason: str = "[该工具调用因前一次任务被手动停止、超时或服务重启而未完成]",
) -> tuple[list[BaseMessage], list[ToolMessage]]:
    """检测并补齐悬空 AIMessage(tool_calls) 缺失的 ToolMessage，防止取消/崩溃后 Checkpoint 导致 LLM 接口持续 400。

    返回 (修复后的完整消息列表, 本次新合成的补齐 ToolMessage 列表)。
    """
    sanitized: list[BaseMessage] = []
    synthesized: list[ToolMessage] = []
    i = 0
    total = len(messages)

    while i < total:
        msg = messages[i]
        sanitized.append(msg)
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            expected_calls: list[tuple[str, str]] = []
            for tc in msg.tool_calls:
                if isinstance(tc, dict):
                    tc_id = str(tc.get("id") or "")
                    tc_name = str(tc.get("name") or "tool")
                else:
                    tc_id = str(getattr(tc, "id", "") or "")
                    tc_name = str(getattr(tc, "name", "tool") or "tool")
                if tc_id:
                    expected_calls.append((tc_id, tc_name))

            answered_ids: set[str] = set()
            j = i + 1
            while j < total and isinstance(messages[j], ToolMessage):
                tm = messages[j]
                sanitized.append(tm)
                if getattr(tm, "tool_call_id", None):
                    answered_ids.add(str(tm.tool_call_id))
                j += 1

            for tc_id, tc_name in expected_calls:
                if tc_id not in answered_ids:
                    patch_msg = ToolMessage(
                        content=cancel_reason,
                        name=tc_name,
                        tool_call_id=tc_id,
                        additional_kwargs={"interrupted_patch": True},
                    )
                    sanitized.append(patch_msg)
                    synthesized.append(patch_msg)

            i = j
            continue
        i += 1

    return sanitized, synthesized


def split_into_turns(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    """按完整用户回合（HumanMessage → 后续 AI/Tool 消息）切分，确保绝不拆散 tool_calls 与 ToolMessage 配对。"""
    non_system = [m for m in messages if not isinstance(m, SystemMessage)]
    if not non_system:
        return []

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
    return turns


def fold_old_tool_messages(
    messages: Sequence[BaseMessage],
    *,
    fold_after_turns: int = 2,
    min_chars: int = 500,
    fold_all_except_last_turn: bool = False,
) -> tuple[list[BaseMessage], int, int]:
    """L1 窗口微压缩（视图层无损折叠）：折叠较早回合中的冗长 ToolMessage 与旧 load_skill 正文。

    特点：
    - 仅构造用于本次 LLM 输入的视图副本，不修改 Checkpoint 中的原始消息对象；
    - 严格保留 tool_call_id 与消息顺序，绝不破坏 API 要求的 tool_calls/ToolMessage 配对；
    - 优先保留已归档的 artifact_id 句柄，模型需要时仍可调用 read_artifact / search_artifact 回查。

    返回 (folded_messages, folded_count, saved_tokens)。
    """
    turns = split_into_turns(messages)
    if not turns:
        return [], 0, 0

    total_turns = len(turns)
    cutoff_idx = (total_turns - 1) if fold_all_except_last_turn else max(0, total_turns - max(1, fold_after_turns))

    folded_out: list[BaseMessage] = []
    folded_count = 0
    saved_tokens = 0

    for turn_idx, turn in enumerate(turns):
        is_old_turn = turn_idx < cutoff_idx
        for msg in turn:
            if not is_old_turn or not isinstance(msg, ToolMessage):
                folded_out.append(msg)
                continue

            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if len(text) < min_chars:
                folded_out.append(msg)
                continue

            tool_name = msg.name or "tool"
            art_id = (msg.additional_kwargs or {}).get("artifact_id")
            if not art_id:
                match = _ARTIFACT_REF_RE.search(text)
                if match:
                    art_id = match.group(1)

            if tool_name == "load_skill":
                first_line = text.strip().splitlines()[0][:80] if text.strip() else "技能手册"
                compact = f"[已折叠较早加载的技能手册：{first_line}（原长 {len(text)} 字；如需再次参考请重新调用 load_skill）]"
            elif art_id:
                head_snippet = " ".join(text[:140].split())
                compact = (
                    f"[已折叠历史工具输出：{tool_name}，原长 {len(text)} 字，"
                    f"完整内容已归档引用 artifact_id={art_id}，摘要：{head_snippet}...]"
                )
            else:
                head = " ".join(text[:160].split())
                tail = " ".join(text[-80:].split())
                compact = f"[已折叠历史工具输出：{tool_name}，原长 {len(text)} 字] {head} ... {tail}"

            old_tokens = estimate_text_tokens(text)
            new_tokens = estimate_text_tokens(compact)
            if new_tokens < old_tokens:
                folded_out.append(
                    ToolMessage(
                        content=compact,
                        name=msg.name,
                        tool_call_id=msg.tool_call_id,
                        additional_kwargs=dict(msg.additional_kwargs or {}),
                    )
                )
                folded_count += 1
                saved_tokens += old_tokens - new_tokens
            else:
                folded_out.append(msg)

    return folded_out, folded_count, saved_tokens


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

    turns = split_into_turns(non_system)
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
