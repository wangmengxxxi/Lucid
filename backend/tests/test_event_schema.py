"""透明可观测事件契约模型单元测试。"""

from pydantic import ValidationError
import pytest

from lucid.schemas import EventType, LucidEvent, MemoryRecallItem


def test_lucid_event_trace_fields_and_serialization() -> None:
    recalled = MemoryRecallItem(
        memory_id="fact_001",
        source="fact",
        snippet="主项目路径为 F:\\agent_project\\Lucid",
        score=0.95,
    )
    event = LucidEvent(
        event_type=EventType.MEMORY_RECALL,
        session_id="main",
        run_id="run_20261230_01",
        step_index=1,
        duration_ms=12,
        summary="召回了 1 条本地项目路径记忆",
        payload={"items": [recalled.model_dump()]},
    )

    dumped = event.model_dump(mode="json")
    assert dumped["event_id"]
    assert dumped["event_type"] == "memory_recall"
    assert dumped["session_id"] == "main"
    assert dumped["run_id"] == "run_20261230_01"
    assert dumped["step_index"] == 1
    assert dumped["duration_ms"] == 12
    assert dumped["payload"]["items"][0]["memory_id"] == "fact_001"


def test_lucid_event_rejects_empty_run_id_or_negative_step() -> None:
    with pytest.raises(ValidationError):
        LucidEvent(
            event_type=EventType.TOOL_CALL,
            session_id="main",
            run_id="",
            summary="非法空 run_id",
        )

    with pytest.raises(ValidationError):
        LucidEvent(
            event_type=EventType.TOOL_CALL,
            session_id="main",
            run_id="run_1",
            step_index=-1,
            summary="非法负数步骤序号",
        )
