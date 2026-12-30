"""Phase 5B 后台长任务引擎单元测试：WS 断线不断跑 + 重连、运行中插话/取消、崩溃恢复 + DAG 断点续跑与多会话并发。"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
import pytest

from lucid.config import AppSettings
from lucid.core import InMemoryDAGRunStore
from lucid.main import RuntimeDependencies, create_app
from lucid.observability import InMemoryAuditStore
from lucid.schemas import (
    DAGNodeRecord,
    DAGRunRecord,
    DAGRunStatus,
    NodeStatus,
    PlanNode,
    RunRecord,
    RunStatus,
    TaskPlan,
)
from lucid.service import InMemoryRunStore, InMemorySessionStore


class SlowEchoChatModel(BaseChatModel):
    """可控延迟的轻量替身大模型，用于确定性验证 WS 断开不中断、插话引导、取消与多会话并发。"""

    delay_sec: float = 0.25
    reply_prefix: str = "后台完成"
    call_log: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "slow-echo-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "SlowEchoChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        last_text = str(messages[-1].content) if messages else ""
        self.call_log.append(last_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{self.reply_prefix}: {last_text[:40]}"))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        await asyncio.sleep(self.delay_sec)
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _make_app(
    tmp_path: Path,
    *,
    llm: SlowEchoChatModel,
    run_store: InMemoryRunStore | None = None,
    dag_store: InMemoryDAGRunStore | None = None,
) -> Any:
    settings = AppSettings(workspace_dir=tmp_path, long_run_heartbeat_sec=1, long_run_notify_threshold_sec=1)
    return create_app(
        settings=settings,
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            run_store=run_store or InMemoryRunStore(),
            dag_store=dag_store or InMemoryDAGRunStore(),
            llm_resolver=lambda: llm,
            enable_mcp=False,
            enable_skills=False,
            enable_scheduler_loop=False,
        ),
    )


def test_ws_disconnect_does_not_kill_background_run_and_attach_resumes(tmp_path: Path) -> None:
    """核心场景：WS 发送任务后立即断开，后台继续跑完，重连 attach 能接管并落库完整回复。"""
    llm = SlowEchoChatModel(delay_sec=0.35, reply_prefix="断线不中断结论", call_log=[])
    app = _make_app(tmp_path, llm=llm)

    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"title": "长任务重连测试"}).json()["data"]["session_id"]

        # 1. 建立 WS 发送消息，拿到 run_started 后立刻强行断开 WS
        with client.websocket_connect(f"/api/ws/{sid}") as ws:
            ws.send_json({"type": "chat", "content": "请执行一项后台长任务"})
            first = ws.receive_json()
            assert first["type"] == "run_started"
            run_id = first["run_id"]
        # 此处 WS 已关闭，后台 RunManager 应继续执行

        # 2. 用新 WS 重连并 attach 到该会话的后台任务，完整收到 snapshot + done
        with client.websocket_connect(f"/api/ws/{sid}") as ws2:
            ws2.send_json({"type": "attach", "run_id": run_id})
            frames: list[dict[str, Any]] = []
            while True:
                frame = ws2.receive_json()
                frames.append(frame)
                if frame["type"] in ("done", "error", "cancelled"):
                    break

        frame_types = [f["type"] for f in frames]
        assert "run_snapshot" in frame_types
        assert "done" in frame_types
        done_frame = next(f for f in frames if f["type"] == "done")
        assert "断线不中断结论" in done_frame["reply"]

        # 3. 验证运行记录状态已更新为 completed，历史消息已完整持久化
        run_info = client.get(f"/api/runs/{run_id}").json()["data"]
        assert run_info["status"] == "completed"
        msgs = client.get(f"/api/sessions/{sid}/messages").json()["data"]
        assert any(m["role"] == "ai" and "断线不中断结论" in m["content"] for m in msgs)


def test_steer_and_cancel_running_task(tmp_path: Path) -> None:
    """运行中途追加引导（steer）写入审计与状态，调用 cancel 安全终止后台任务。"""
    llm = SlowEchoChatModel(delay_sec=2.0, call_log=[])
    app = _make_app(tmp_path, llm=llm)

    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"title": "插话与取消测试"}).json()["data"]["session_id"]

        with client.websocket_connect(f"/api/ws/{sid}") as ws:
            ws.send_json({"type": "chat", "content": "请分析大型仓库并写总结"})
            started = ws.receive_json()
            assert started["type"] == "run_started"
            run_id = started["run_id"]

            # 运行中途追加一条纠偏指令
            steer_resp = client.post(
                f"/api/runs/{run_id}/steer",
                json={"instruction": "篇幅控制在 300 字内并突出安全边界"},
            )
            assert steer_resp.status_code == 200
            steered = steer_resp.json()["data"]
            assert len(steered["steer_notes"]) == 1
            assert "300 字内" in steered["steer_notes"][0]["content"]

            # 随后主动终止任务
            cancel_resp = client.post(f"/api/runs/{run_id}/cancel")
            assert cancel_resp.status_code == 200
            cancelled = cancel_resp.json()["data"]
            assert cancelled["status"] == "cancelled"

        events = client.get(f"/api/runs/{run_id}/events").json()["data"]
        summaries = [e["summary"] for e in events]
        assert any("追加引导" in s for s in summaries)
        assert any("手动停止" in s for s in summaries)


@pytest.mark.asyncio
async def test_startup_recovery_and_dag_checkpoint_resume_skips_completed_nodes(tmp_path: Path) -> None:
    """崩溃恢复 + DAG 断点续跑：已完成节点 n1 绝不重跑，只续跑中断节点 n2 并汇总完成。"""
    llm = SlowEchoChatModel(delay_sec=0.05, reply_prefix="断点续跑成功", call_log=[])
    run_store = InMemoryRunStore()
    dag_store = InMemoryDAGRunStore()
    session_store = InMemorySessionStore()
    session = await session_store.create(title="崩溃断点测试")

    now = datetime.now(timezone.utc)
    # 预先写入一个模拟崩溃前正在执行的 DAG：n1 已成功落盘，n2 停在 running
    plan = TaskPlan(
        plan_id="plan_resume_1",
        goal="先盘点模块再写汇总",
        rationale="两阶段串联",
        nodes=[
            PlanNode(node_id="n1_done", title="已完成节点", goal="收集基础数据", depends_on=[]),
            PlanNode(
                node_id="n2_pending",
                title="中断待续节点",
                goal="基于 n1 产出生成结论",
                depends_on=["n1_done"],
            ),
        ],
    )
    dag_rec = DAGRunRecord(
        dag_run_id="dag_crash_001",
        session_id=session.session_id,
        run_id="run_crash_001",
        goal=plan.goal,
        status=DAGRunStatus.RUNNING,
        plan=plan,
        nodes={
            "n1_done": DAGNodeRecord(
                node_id="n1_done",
                title="已完成节点",
                goal="收集基础数据",
                status=NodeStatus.SUCCEEDED,
                summary="n1 已完成并缓存结果=42",
                attempts=1,
            ),
            "n2_pending": DAGNodeRecord(
                node_id="n2_pending",
                title="中断待续节点",
                goal="基于 n1 产出生成结论",
                depends_on=["n1_done"],
                status=NodeStatus.RUNNING,
                attempts=1,
            ),
        },
        blackboard={
            "n1_done": {
                "status": "succeeded",
                "summary": "n1 已完成并缓存结果=42",
                "output": "cached_result=42",
                "flags": {},
            }
        },
    )
    await dag_store.save(dag_rec)

    stale_run = RunRecord(
        run_id="run_crash_001",
        session_id=session.session_id,
        status=RunStatus.RUNNING,
        prompt="先盘点模块再写汇总",
        execution_mode="dag",
        dag_run_id="dag_crash_001",
        created_at=now,
        updated_at=now,
    )
    await run_store.save(stale_run)

    app = create_app(
        settings=AppSettings(workspace_dir=tmp_path, long_run_heartbeat_sec=1),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=session_store,
            audit_store=InMemoryAuditStore(),
            run_store=run_store,
            dag_store=dag_store,
            llm_resolver=lambda: llm,
            enable_mcp=False,
            enable_skills=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        # 1. 启动后 startup_recover 自动将僵死的 running 标记为 paused_interrupted
        recovered = client.get("/api/runs/run_crash_001").json()["data"]
        assert recovered["status"] == "paused_interrupted"

        # 2. 调用 resume 接口从断点续跑，并附带一条补充说明
        res = client.post("/api/runs/run_crash_001/resume", json={"note": "请保留精简结论"})
        assert res.status_code == 200
        assert res.json()["data"]["status"] == "running"

        # 3. attach 等待续跑完成
        with client.websocket_connect(f"/api/ws/{session.session_id}") as ws:
            ws.send_json({"type": "attach", "run_id": "run_crash_001"})
            while True:
                frame = ws.receive_json()
                if frame["type"] in ("done", "error", "cancelled"):
                    assert frame["type"] == "done"
                    break

        final_run = client.get("/api/runs/run_crash_001").json()["data"]
        assert final_run["status"] == "completed"
        final_dag = client.get("/api/dags/dag_crash_001").json()["data"]
        # 核心断言：n1 保持 attempts=1（零重跑！），n2 成功跑完
        assert final_dag["nodes"]["n1_done"]["attempts"] == 1
        assert final_dag["nodes"]["n1_done"]["status"] == "succeeded"
        assert final_dag["nodes"]["n2_pending"]["status"] == "succeeded"
        assert not any("收集基础数据" in call for call in llm.call_log)


@pytest.mark.asyncio
async def test_multi_session_concurrent_background_runs(tmp_path: Path) -> None:
    """多会话真并发：会话 A 与会话 B 同时在后台运行，互不阻塞。"""
    llm = SlowEchoChatModel(delay_sec=0.35, reply_prefix="并行完成", call_log=[])
    app = _make_app(tmp_path, llm=llm)

    with TestClient(app) as client:
        s1 = client.post("/api/sessions", json={"title": "会话A"}).json()["data"]["session_id"]
        s2 = client.post("/api/sessions", json={"title": "会话B"}).json()["data"]["session_id"]

        # 两个会话依次提交并立刻断开 WS，都在后台同时运行
        with client.websocket_connect(f"/api/ws/{s1}") as ws1:
            ws1.send_json({"type": "chat", "content": "任务A"})
            r1 = ws1.receive_json()["run_id"]
        with client.websocket_connect(f"/api/ws/{s2}") as ws2:
            ws2.send_json({"type": "chat", "content": "任务B"})
            r2 = ws2.receive_json()["run_id"]

        # 等待两个后台任务全部自然结束
        for sid, rid in ((s1, r1), (s2, r2)):
            with client.websocket_connect(f"/api/ws/{sid}") as ws:
                ws.send_json({"type": "attach", "run_id": rid})
                while True:
                    f = ws.receive_json()
                    if f["type"] in ("done", "error", "cancelled"):
                        assert f["type"] == "done"
                        break

        assert client.get(f"/api/runs/{r1}").json()["data"]["status"] == "completed"
        assert client.get(f"/api/runs/{r2}").json()["data"]["status"] == "completed"
