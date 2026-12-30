"""Phase 5B 真实 PostgreSQL 16 集成测试：验证 lucid_runs 持久化、steer JSONB 与重启自愈。"""

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from lucid.config import DatabaseManager, get_settings
from lucid.schemas import RunRecord, RunStatus, SteerNote
from lucid.service import PostgresRunStore


@pytest.mark.asyncio
async def test_postgres_run_store_persistence_and_crash_recovery() -> None:
    settings = get_settings()
    db = DatabaseManager(settings)
    await db.startup()
    assert db.pool is not None
    store = PostgresRunStore(db.pool)
    sid = f"sess_pg_run_{uuid4().hex[:8]}"
    rid = f"run_pg_{uuid4().hex[:8]}"

    try:
        now = datetime.now(timezone.utc)
        rec = RunRecord(
            run_id=rid,
            session_id=sid,
            status=RunStatus.RUNNING,
            prompt="验证 PG 持久化后台长任务",
            execution_mode="auto",
            dag_run_id="dag_pg_test",
            progress_summary="正在并发执行节点",
            partial_reply="已输出部分内容...",
            steer_notes=[SteerNote(note_id="steer_1", content="优先给出结论")],
            created_at=now,
            updated_at=now,
        )
        await store.save(rec)

        loaded = await store.get(rid)
        assert loaded is not None
        assert loaded.status == RunStatus.RUNNING
        assert loaded.dag_run_id == "dag_pg_test"
        assert loaded.partial_reply == "已输出部分内容..."
        assert len(loaded.steer_notes) == 1
        assert loaded.steer_notes[0].content == "优先给出结论"

        # 模拟重启崩溃恢复：running -> paused_interrupted
        recovered_count = await store.mark_stale_running_as_interrupted("测试重启恢复")
        assert recovered_count >= 1

        after = await store.get(rid)
        assert after is not None
        assert after.status == RunStatus.PAUSED_INTERRUPTED
        assert after.error_message == "测试重启恢复"
    finally:
        await store.delete_by_session(sid)
        await db.shutdown()
