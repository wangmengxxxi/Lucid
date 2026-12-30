"""Phase 4B PostgreSQL 16 真实数据库集成测试：验证 lucid_approvals、lucid_scheduled_tasks 与 lucid_sessions 分区扩展。"""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import psycopg
import pytest

from lucid.config import AppSettings, DatabaseManager
from lucid.core import PostgresApprovalStore
from lucid.scheduler import PostgresTaskStore
from lucid.schemas import (
    ApprovalItem,
    ApprovalStatus,
    MisfirePolicy,
    RiskLevel,
    ScheduledTaskItem,
    TaskTriggerType,
)
from lucid.service import PostgresSessionStore


def _postgres_is_reachable(dsn: str) -> bool:
    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
    except Exception:
        return False


@pytest.mark.asyncio
async def test_postgres_phase4b_approvals_tasks_and_session_partition() -> None:
    """直连本机 PostgreSQL 16 验证审批表、定时任务表与会话分区字段的完整持久化、过期流转与清理。"""
    settings = AppSettings()
    if not _postgres_is_reachable(settings.database_url):
        pytest.skip("本地 PostgreSQL 不可达，跳过 Phase 4B 集成测试")

    db = DatabaseManager(settings)
    await db.startup()
    assert db.pool is not None

    sess_store = PostgresSessionStore(db.pool)
    apr_store = PostgresApprovalStore(db.pool)
    task_store = PostgresTaskStore(db.pool)

    tag = uuid4().hex[:8]
    chat_sid = f"sess_p4b_chat_{tag}"
    task_sid = f"sess_p4b_task_{tag}"
    task_id = f"task_p4b_{tag}"

    try:
        # 1. 验证 lucid_sessions 新增的 session_type 与 task_id 分区查询
        s_chat = await sess_store.create(title="PG 普通会话", session_id=chat_sid, session_type="chat")
        s_task = await sess_store.create(
            title="PG 任务会话", session_id=task_sid, session_type="task", task_id=task_id
        )
        assert s_chat.session_type == "chat"
        assert s_task.session_type == "task" and s_task.task_id == task_id

        only_tasks = await sess_store.list_all(session_type="task", limit=200)
        assert any(s.session_id == task_sid for s in only_tasks)
        assert not any(s.session_id == chat_sid for s in only_tasks)

        # 2. 验证 lucid_approvals 持久化、自动超期流转与改参裁决
        now = datetime.now(timezone.utc)
        apr_exp = ApprovalItem(
            session_id=chat_sid,
            run_id=f"r_exp_{tag}",
            tool_name="mcp__email__send_email",
            risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
            original_args={"to": "old@x.com", "subject": "expired", "body": "x"},
            conflict_warnings=["记忆冲突警示测试"],
            expires_at=now - timedelta(minutes=5),
        )
        apr_ok = ApprovalItem(
            session_id=chat_sid,
            run_id=f"r_ok_{tag}",
            tool_name="mcp__email__send_email",
            risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
            original_args={"to": "old@x.com", "subject": "hi", "body": "orig"},
            expires_at=now + timedelta(hours=2),
        )
        await apr_store.create(apr_exp)
        await apr_store.create(apr_ok)

        loaded_exp = await apr_store.get(apr_exp.approval_id)
        assert loaded_exp is not None and loaded_exp.status == ApprovalStatus.EXPIRED

        resolved = await apr_store.update_resolution(
            apr_ok.approval_id,
            status=ApprovalStatus.EDITED_AND_APPROVED,
            edited_args={"to": "new@x.com", "subject": "hi", "body": "edited"},
            decision_note="PG 改参批准验收",
            execution_status="ok",
            execution_result="sent ok",
        )
        assert resolved is not None
        assert resolved.status == ApprovalStatus.EDITED_AND_APPROVED
        assert resolved.edited_args and resolved.edited_args["to"] == "new@x.com"

        # 3. 验证 lucid_scheduled_tasks 持久化、到期筛选与更新
        due_task = ScheduledTaskItem(
            task_id=task_id,
            name="PG 集成定时审查",
            prompt="审查代码",
            trigger_type=TaskTriggerType.CRON,
            cron_expr="0 15 * * 1-5",
            execution_mode="dag",
            memory_scope="project:lucid",
            session_id=task_sid,
            misfire_policy=MisfirePolicy.RUN_ONCE,
            next_run_at=now - timedelta(seconds=30),
        )
        await task_store.create(due_task)

        due_list = await task_store.list_due(now=now)
        assert any(t.task_id == task_id for t in due_list)

        updated_task = await task_store.update(
            due_task.model_copy(
                update={
                    "next_run_at": now + timedelta(days=1),
                    "last_status": "succeeded",
                    "run_count": 1,
                }
            )
        )
        assert updated_task.run_count == 1
        assert updated_task.last_status == "succeeded"
    finally:
        await apr_store.delete_by_session(chat_sid)
        await task_store.delete(task_id)
        await sess_store.delete(chat_sid)
        await sess_store.delete(task_sid)
        await db.shutdown()
