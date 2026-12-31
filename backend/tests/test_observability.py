"""透明可观测层（脱敏器、EventBus、RunEventRecorder）单元测试。"""

import pytest

from lucid.observability import EventBus, InMemoryAuditStore, RunEventRecorder, redact_value
from lucid.schemas import EventType


def test_redact_value_masks_secrets_and_truncates_long_strings() -> None:
    raw = {
        "api_key": "sk-secret-123",
        "nested": {"db_password": "pwd", "token": "abc", "safe": "ok"},
        "input_tokens": 1200,
        "total_tokens": "not-a-number-secret",
        "long_text": "x" * 100,
    }
    redacted = redact_value(raw, max_str_len=20)

    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"]["db_password"] == "[REDACTED]"
    assert redacted["nested"]["token"] == "[REDACTED]"
    assert redacted["nested"]["safe"] == "ok"
    assert redacted["input_tokens"] == 1200
    assert redacted["total_tokens"] == "[REDACTED]"
    assert redacted["long_text"].startswith("x" * 20)
    assert "truncated" in redacted["long_text"]


@pytest.mark.asyncio
async def test_recorder_publishes_to_bus_and_persists_with_step_index() -> None:
    bus = EventBus()
    store = InMemoryAuditStore()
    recorder = RunEventRecorder(
        session_id="sess_1",
        run_id="run_1",
        node_id="node_a",
        event_bus=bus,
        audit_store=store,
    )

    async with bus.subscribe("sess_1") as queue:
        e0 = await recorder.emit(
            event_type=EventType.LLM_INPUT,
            summary="第 1 步",
            payload={"api_key": "should-hide", "model": "gpt"},
        )
        e1 = await recorder.emit(
            event_type=EventType.TOOL_CALL,
            summary="第 2 步",
            duration_ms=15,
            payload={"tool": "calculator"},
        )

        q0 = await queue.get()
        q1 = await queue.get()

    assert (e0.step_index, e1.step_index) == (0, 1)
    assert (q0.event_id, q1.event_id) == (e0.event_id, e1.event_id)
    assert q0.node_id == "node_a"
    assert q0.payload["api_key"] == "[REDACTED]"

    replayed = await store.list_by_run("run_1")
    assert [e.step_index for e in replayed] == [0, 1]
