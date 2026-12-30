"""Phase 4A PostgreSQL 16 真实数据库集成测试：验证 lucid_dag_runs 建表、UPSERT 更新、回放与清理。"""

from uuid import uuid4

import psycopg
import pytest

from lucid.config import AppSettings, DatabaseManager
from lucid.core import PostgresDAGRunStore
from lucid.schemas import DAGNodeRecord, DAGRunRecord, DAGRunStatus, NodeStatus, PlanNode, TaskPlan


def _postgres_is_reachable(dsn: str) -> bool:
    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None
    except Exception:
        return False


@pytest.mark.asyncio
async def test_postgres_dag_runs_persistence_and_replay() -> None:
    """直连本机 PostgreSQL 16 验证 lucid_dag_runs 表持久化、UPSERT 演进、回放与删会话级联清理。"""
    settings = AppSettings()
    if not _postgres_is_reachable(settings.database_url):
        pytest.skip("本地 PostgreSQL 不可达，跳过 DAG 集成测试")

    db = DatabaseManager(settings)
    await db.startup()
    assert db.pool is not None

    store = PostgresDAGRunStore(db.pool)
    test_session = f"sess_dag_itest_{uuid4().hex[:10]}"
    dag_id = f"dag_itest_{uuid4().hex[:10]}"

    try:
        plan = TaskPlan(
            goal="PG 集成测试 DAG",
            rationale="并行采集后汇总",
            nodes=[
                PlanNode(node_id="n1", title="采集", goal="采集", skills=["daily-code-review"], tool_scopes=["codex"]),
                PlanNode(node_id="n2", title="汇总", goal="汇总", depends_on=["n1"]),
            ],
        )
        rec = DAGRunRecord(
            dag_run_id=dag_id,
            session_id=test_session,
            run_id="run_dag_itest",
            goal=plan.goal,
            status=DAGRunStatus.RUNNING,
            plan=plan,
            nodes={
                "n1": DAGNodeRecord(node_id="n1", title="采集", goal="采集", status=NodeStatus.RUNNING),
                "n2": DAGNodeRecord(node_id="n2", title="汇总", goal="汇总", depends_on=["n1"], status=NodeStatus.PENDING),
            },
            blackboard={},
        )
        await store.save(rec)

        # 模拟运行完成后 UPSERT 更新状态、黑板与耗时
        rec.status = DAGRunStatus.SUCCEEDED
        rec.nodes["n1"].status = NodeStatus.SUCCEEDED
        rec.nodes["n1"].summary = "发现 0 个高危问题"
        rec.nodes["n2"].status = NodeStatus.SUCCEEDED
        rec.nodes["n2"].summary = "全部完成"
        rec.blackboard["n1"] = {"status": "succeeded", "summary": "发现 0 个高危问题", "flags": {"high_risk_count": 0}}
        rec.final_summary = "DAG 测试全部成功"
        rec.duration_ms = 128
        await store.save(rec)

        loaded = await store.get(dag_id)
        assert loaded is not None
        assert loaded.status == DAGRunStatus.SUCCEEDED
        assert loaded.duration_ms == 128
        assert loaded.nodes["n1"].summary == "发现 0 个高危问题"
        assert loaded.blackboard["n1"]["flags"]["high_risk_count"] == 0

        listed = await store.list_runs(session_id=test_session)
        assert len(listed) == 1
        assert listed[0].dag_run_id == dag_id

        deleted = await store.delete_by_session(test_session)
        assert deleted == 1
        assert await store.get(dag_id) is None
    finally:
        await store.delete_by_session(test_session)
        await db.shutdown()
