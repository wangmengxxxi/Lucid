"""内置安全工具与双阈值上下文裁剪单元测试。"""

from langchain_core.messages import AIMessage, HumanMessage
import pytest

from lucid.core.state import estimate_messages_tokens, trim_context_messages
from lucid.core.tools import calculator, get_current_time, safe_calculate


def test_safe_calculate_valid_and_blocks_injection() -> None:
    assert safe_calculate("(12 + 8) * 3") == 60
    assert safe_calculate("2 ** 10") == 1024
    assert safe_calculate("-5 + 3.5") == -1.5

    # 必须拦截代码执行与超大幂次 DoS
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hacked')")
    with pytest.raises(ValueError):
        safe_calculate("10 ** 5000")


def test_builtin_tools_invoke() -> None:
    calc_out = calculator.invoke({"expression": "6 * 7"})
    assert "42" in calc_out

    time_out = get_current_time.invoke({})
    assert "当前本地时间" in time_out


def test_trim_context_by_turns_and_tokens() -> None:
    messages = []
    for i in range(6):
        messages.append(HumanMessage(content=f"第 {i} 轮提问"))
        messages.append(AIMessage(content=f"第 {i} 轮回答"))

    # 未超阈值时不裁剪
    kept, discarded = trim_context_messages(messages, trigger_turns=10, keep_turns=4, max_tokens=5000)
    assert len(kept) == 12
    assert discarded == []

    # 超过回合阈值时保留最近 2 轮（4 条消息）
    kept, discarded = trim_context_messages(messages, trigger_turns=5, keep_turns=2, max_tokens=5000)
    assert len(kept) == 4
    assert len(discarded) == 8
    assert kept[0].content == "第 4 轮提问"

    # 超过 Token 阈值时触发裁剪
    long_msgs = [
        HumanMessage(content="很长的背景 " * 300),
        AIMessage(content="很长的回复 " * 300),
        HumanMessage(content="最新短问题"),
        AIMessage(content="最新短回复"),
    ]
    assert estimate_messages_tokens(long_msgs) > 500
    kept_tok, discarded_tok = trim_context_messages(
        long_msgs, trigger_turns=20, keep_turns=4, max_tokens=200
    )
    assert len(kept_tok) == 2
    assert len(discarded_tok) == 2
    assert kept_tok[0].content == "最新短问题"
