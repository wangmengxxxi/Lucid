"""Phase 4B 全面单元测试：HITL 风险门控、edit_and_approve 二次校验、冲突联动、DAG 节点级恢复、Cron 与三种 misfire_policy。"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
import pytest

from lucid.config import AppSettings
from lucid.core import InMemoryApprovalStore, InMemoryDAGRunStore
from lucid.main import RuntimeDependencies, create_app
from lucid.mcp import ToolDescriptor
from lucid.memory import InMemoryMemoryStore, InMemoryMessageStore
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.scheduler import (
    InMemoryNotifier,
    InMemoryTaskStore,
    REMINDER_INBOX_SESSION_ID,
    next_cron_time,
    parse_cron_expr,
)
from lucid.schemas import (
    ApprovalItem,
    ApprovalStatus,
    EpisodeSourceType,
    FactCategory,
    FactSource,
    MisfirePolicy,
    RiskLevel,
    TaskTriggerType,
)
from lucid.service import InMemorySessionStore


class _SendEmailArgs(BaseModel):
    to: str = Field(..., min_length=3, description="收件人邮箱")
    subject: str = Field(..., min_length=1, description="邮件主题")
    body: str = Field(..., min_length=1, description="邮件正文")


def test_cron_parser_next_time_and_validation() -> None:
    sched = parse_cron_expr("0 15 * * 1-5")
    assert sched.minutes == frozenset({0})
    assert sched.hours == frozenset({15})
    assert sched.weekdays == frozenset({1, 2, 3, 4, 5})

    sched_named = parse_cron_expr("*/15 9-18 * * MON-FRI")
    assert sched_named.minutes == frozenset({0, 15, 30, 45})
    assert sched_named.weekdays == frozenset({1, 2, 3, 4, 5})

    ref = datetime(2026, 12, 30, 2, 0, tzinfo=timezone.utc)
    nxt = next_cron_time("*/30 * * * *", after=ref)
    assert nxt > ref
    assert nxt.minute in (0, 30)

    for bad in ("* * *", "60 * * * *", "0 25 * * *", "*/0 * * * *", "5-2 * * * *"):
        with pytest.raises(ValueError):
            parse_cron_expr(bad)


def test_hitl_single_agent_intercept_edit_and_approve_schema_and_conflict_warning(tmp_path: Path) -> None:
    """验证单 Agent 并发调用只读+副作用工具时：只读立即执行，副作用拦截挂起+冲突提醒+Schema校验+改参执行并回写历史。"""
    sent_emails: list[dict[str, Any]] = []
    readonly_calls: list[str] = []

    async def fake_send_email(to: str, subject: str, body: str) -> str:
        sent_emails.append({"to": to, "subject": subject, "body": body})
        return f"邮件已成功发送至 {to}（主题：{subject}）"

    async def fake_read_status() -> str:
        readonly_calls.append("called")
        return "系统健康：只读检查已完成"

    tools = [
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=fake_read_status, name="read_status", description="只读状态检查"
            ),
            source="builtin",
            raw_name="read_status",
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=fake_send_email,
                name="mcp__email__send_email",
                description="发送真实邮件（外部副作用）",
                args_schema=_SendEmailArgs,
            ),
            source="mcp",
            server_name="email",
            raw_name="send_email",
            risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
        ),
    ]

    class _HitlLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "hitl-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_HitlLLM":
            return self

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            if isinstance(messages[-1], ToolMessage):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(content="只读状态已确认；发邮件动作已暂停，等待你在审批面板确认参数。")
                        )
                    ]
                )
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            tool_calls=[
                                {"id": "c_ro", "name": "read_status", "args": {}},
                                {
                                    "id": "c_mail",
                                    "name": "mcp__email__send_email",
                                    "args": {
                                        "to": "laowang@old.com",
                                        "subject": "周报提醒",
                                        "body": "请提交本周进度。",
                                    },
                                },
                            ],
                        )
                    )
                ]
            )

    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_hitl",
        log_level="WARNING",
        llm_model="fake-hitl",
        memory_auto_consolidate=False,
    )
    from conftest import FakeDbManager

    notifier = InMemoryNotifier()
    approval_store = InMemoryApprovalStore()
    memory_store = InMemoryMemoryStore()
    fake_llm = _HitlLLM()

    deps = RuntimeDependencies(
        db_manager=FakeDbManager(),
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        message_store=InMemoryMessageStore(),
        memory_store=memory_store,
        approval_store=approval_store,
        notifier=notifier,
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        tools=tools,
        enable_mcp=False,
        enable_skills=False,
        enable_dag=False,
        enable_scheduler_loop=False,
    )

    with TestClient(create_app(settings=settings, deps=deps)) as client:
        # 1. 制造一条与老王邮箱相关的未决记忆冲突
        client.post(
            "/api/memories/facts",
            json={
                "category": "contact",
                "entity": "老王",
                "key": "email",
                "value": "laowang@old.com",
                "source": "user_manual",
            },
        )
        client.post(
            "/api/memories/facts",
            json={
                "category": "contact",
                "entity": "老王",
                "key": "email",
                "value": "laowang@new.com",
                "source": "auto_extracted",
            },
        )

        # 2. 发起对话：触发并发只读 + 高风险发邮件
        sid = client.post("/api/sessions", json={"title": "审批单测"}).json()["data"]["session_id"]
        chat = client.post(f"/api/sessions/{sid}/chat", json={"content": "检查状态并给老王发邮件"}).json()["data"]

        # 只读工具已执行，副作用发邮件未执行
        assert len(readonly_calls) == 1
        assert len(sent_emails) == 0
        assert len(chat["pending_approvals"]) == 1
        apr_id = chat["pending_approvals"][0]
        assert any(e["event_type"] == "approval_required" for e in chat["events"])
        assert any(r.tag == "approval_required" for r in notifier.records)

        # 3. 核查待审卡片自动附带了 Phase 3 记忆冲突警示
        detail = client.get(f"/api/approvals/{apr_id}").json()["data"]
        assert detail["status"] == "pending"
        assert detail["conflict_warnings"]
        assert "laowang@new.com" in detail["conflict_warnings"][0]

        # 4. edit_and_approve 提交非法参数（缺少必填 body）→ 必须返回 400 且保持 pending
        bad_edit = client.post(
            f"/api/approvals/{apr_id}/resolve",
            json={
                "decision": "edit_and_approve",
                "edited_args": {"to": "laowang@new.com", "subject": "周报提醒"},
            },
        )
        assert bad_edit.status_code == 400
        assert client.get(f"/api/approvals/{apr_id}").json()["data"]["status"] == "pending"
        assert len(sent_emails) == 0

        # 5. 提交合法修改后参数放行 → 真实发送改后的邮件，且只读工具绝未重跑
        ok_edit = client.post(
            f"/api/approvals/{apr_id}/resolve",
            json={
                "decision": "edit_and_approve",
                "edited_args": {
                    "to": "laowang@new.com",
                    "subject": "周报提醒（已核对新邮箱）",
                    "body": "老王您好，请于周五前提交周报。",
                },
                "note": "已核实老王换了新邮箱",
            },
        )
        assert ok_edit.status_code == 200
        res_data = ok_edit.json()["data"]
        assert res_data["executed"] is True
        assert res_data["approval"]["status"] == "edited_and_approved"
        assert res_data["approval"]["original_args"]["to"] == "laowang@old.com"
        assert res_data["approval"]["edited_args"]["to"] == "laowang@new.com"
        assert len(sent_emails) == 1
        assert sent_emails[0]["to"] == "laowang@new.com"
        assert len(readonly_calls) == 1  # 零重入副作用！

        # 6. 校验修改后的实际执行结果已回写会话全量历史
        msgs = client.get(f"/api/sessions/{sid}/messages").json()["data"]
        assert any("用户修改参数后批准执行" in m["content"] and "laowang@new.com" in m["content"] for m in msgs)


def test_hitl_approval_expiration_and_reject(tmp_path: Path) -> None:
    """验证审批超期自动失效禁止执行，以及 reject 拒绝分支正常收敛。"""
    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_exp",
        log_level="WARNING",
        llm_model="fake",
        memory_auto_consolidate=False,
    )
    from conftest import FakeDbManager, FakeToolChatModel

    approval_store = InMemoryApprovalStore()
    fake_llm = FakeToolChatModel()
    deps = RuntimeDependencies(
        db_manager=FakeDbManager(),
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        message_store=InMemoryMessageStore(),
        memory_store=InMemoryMemoryStore(),
        approval_store=approval_store,
        notifier=InMemoryNotifier(),
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        enable_mcp=False,
        enable_skills=False,
        enable_scheduler_loop=False,
    )

    with TestClient(create_app(settings=settings, deps=deps)) as client:
        sid = client.post("/api/sessions", json={"title": "超期与拒绝测试"}).json()["data"]["session_id"]

        # 注入 1 条已过期审批单和 1 条未过期审批单
        import asyncio

        expired_item = ApprovalItem(
            session_id=sid,
            run_id="r_exp",
            tool_name="mcp__email__send_email",
            original_args={"to": "a@b.com", "subject": "old", "body": "old"},
            expires_at=datetime.now(timezone.utc) - timedelta(hours=2),
        )
        valid_item = ApprovalItem(
            session_id=sid,
            run_id="r_rej",
            tool_name="mcp__email__send_email",
            original_args={"to": "a@b.com", "subject": "test", "body": "hello"},
            expires_at=datetime.now(timezone.utc) + timedelta(hours=2),
        )
        asyncio.run(approval_store.create(expired_item))
        asyncio.run(approval_store.create(valid_item))

        # 过期审批单自动变为 expired 且拒绝裁决
        fetched_exp = client.get(f"/api/approvals/{expired_item.approval_id}").json()["data"]
        assert fetched_exp["status"] == "expired"
        try_resolve = client.post(
            f"/api/approvals/{expired_item.approval_id}/resolve",
            json={"decision": "approve"},
        )
        assert try_resolve.status_code == 400

        # 有效审批单执行 reject
        rej = client.post(
            f"/api/approvals/{valid_item.approval_id}/resolve",
            json={"decision": "reject", "note": "内容有误暂不发送"},
        )
        assert rej.status_code == 200
        assert rej.json()["data"]["executed"] is False
        assert rej.json()["data"]["approval"]["status"] == "rejected"


def test_hitl_dag_node_pause_without_blocking_sibling_and_resume_downstream(tmp_path: Path) -> None:
    """验证 DAG 中一个分支命中审批挂起时，兄弟分支照常跑完；审批放行后精准恢复下游节点，兄弟节点零重跑。"""
    sent_emails: list[dict[str, Any]] = []
    sibling_tool_calls: list[str] = []
    node_runs: dict[str, int] = {}

    async def fake_send_email(to: str, subject: str, body: str) -> str:
        sent_emails.append({"to": to, "subject": subject, "body": body})
        return f"发信成功：{to}"

    async def fake_sibling_query() -> str:
        sibling_tool_calls.append("called")
        return "兄弟只读分析完成"

    tools = [
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=fake_send_email,
                name="mcp__email__send_email",
                description="发送邮件",
                args_schema=_SendEmailArgs,
            ),
            source="mcp",
            server_name="email",
            raw_name="send_email",
            risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=fake_sibling_query,
                name="mcp__codex__check",
                description="只读检查",
            ),
            source="mcp",
            server_name="codex",
            raw_name="check",
            risk_level=RiskLevel.READ_ONLY,
        ),
    ]

    class _DagHitlLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "dag-hitl-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_DagHitlLLM":
            return self

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            sys_text = str(messages[0].content)
            if "动态任务规划器" in sys_text:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=json.dumps(
                                    {
                                        "rationale": "并发执行邮件通知与兄弟只读审查，全部完成后出终报",
                                        "nodes": [
                                            {
                                                "node_id": "n1_email",
                                                "title": "发送通知邮件",
                                                "goal": "发邮件",
                                                "depends_on": [],
                                                "tool_scopes": ["email"],
                                            },
                                            {
                                                "node_id": "n2_sibling",
                                                "title": "兄弟只读审查",
                                                "goal": "只读审查",
                                                "depends_on": [],
                                                "tool_scopes": ["codex"],
                                            },
                                            {
                                                "node_id": "n3_final",
                                                "title": "终审汇总",
                                                "goal": "汇总两个分支结果",
                                                "depends_on": ["n1_email", "n2_sibling"],
                                            },
                                        ],
                                    },
                                    ensure_ascii=False,
                                )
                            )
                        )
                    ]
                )

            if "`n1_email`" in sys_text:
                node_runs["n1_email"] = node_runs.get("n1_email", 0) + 1
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "tc_mail",
                                        "name": "mcp__email__send_email",
                                        "args": {"to": "a@orig.com", "subject": "通知", "body": "原正文"},
                                    }
                                ],
                            )
                        )
                    ]
                )
            if "`n2_sibling`" in sys_text:
                if isinstance(messages[-1], ToolMessage):
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content="兄弟分支已跑完"))])
                node_runs["n2_sibling"] = node_runs.get("n2_sibling", 0) + 1
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "tc_sib", "name": "mcp__codex__check", "args": {}}],
                            )
                        )
                    ]
                )
            if "`n3_final`" in sys_text:
                node_runs["n3_final"] = node_runs.get("n3_final", 0) + 1
                user_text = str(messages[1].content)
                assert "n1_email" in user_text and "n2_sibling" in user_text
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="终审汇总完成！"))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="主管家已汇总。"))])

    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_dag_hitl",
        log_level="WARNING",
        llm_model="fake-dag-hitl",
        memory_auto_consolidate=False,
    )
    from conftest import FakeDbManager

    fake_llm = _DagHitlLLM()
    deps = RuntimeDependencies(
        db_manager=FakeDbManager(),
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        message_store=InMemoryMessageStore(),
        memory_store=InMemoryMemoryStore(),
        dag_store=InMemoryDAGRunStore(),
        approval_store=InMemoryApprovalStore(),
        notifier=InMemoryNotifier(),
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        planner_llm_resolver=lambda: fake_llm,
        tools=tools,
        enable_mcp=False,
        enable_skills=False,
        enable_dag=True,
        enable_scheduler_loop=False,
    )

    with TestClient(create_app(settings=settings, deps=deps)) as client:
        sid = client.post("/api/sessions", json={"title": "DAG 审批恢复测试"}).json()["data"]["session_id"]
        resp = client.post(
            f"/api/sessions/{sid}/chat",
            json={"content": "并行发邮件和做只读审查然后汇总", "execution_mode": "dag"},
        ).json()["data"]

        dag_id = resp["dag_run_id"]
        assert dag_id is not None
        assert len(resp["pending_approvals"]) == 1
        apr_id = resp["pending_approvals"][0]

        # 阶段 1：n1_email 挂起，兄弟 n2_sibling 已成功跑完，下游 n3_final 仍 pending，邮件未发送
        dag_mid = client.get(f"/api/dags/{dag_id}").json()["data"]
        assert dag_mid["status"] == "waiting_approval"
        assert dag_mid["nodes"]["n1_email"]["status"] == "waiting_approval"
        assert dag_mid["nodes"]["n2_sibling"]["status"] == "succeeded"
        assert dag_mid["nodes"]["n3_final"]["status"] == "pending"
        assert len(sent_emails) == 0

        # 阶段 2：改参批准 n1_email → 发信成功并自动恢复执行下游 n3_final，兄弟 n2_sibling 绝不重跑
        resolved = client.post(
            f"/api/approvals/{apr_id}/resolve",
            json={
                "decision": "edit_and_approve",
                "edited_args": {"to": "b@edited.com", "subject": "最终通知", "body": "修订后正文"},
            },
        ).json()["data"]
        assert resolved["executed"] is True
        assert resolved["dag_status"] == "succeeded"
        assert len(sent_emails) == 1
        assert sent_emails[0]["to"] == "b@edited.com"

        dag_done = client.get(f"/api/dags/{dag_id}").json()["data"]
        assert dag_done["status"] == "succeeded"
        assert dag_done["nodes"]["n1_email"]["status"] == "succeeded"
        assert dag_done["nodes"]["n2_sibling"]["attempts"] == 1
        assert dag_done["nodes"]["n3_final"]["status"] == "succeeded"
        assert len(sibling_tool_calls) == 1
        assert node_runs["n2_sibling"] == 1
        assert node_runs["n3_final"] == 1


def test_scheduler_dedicated_sessions_misfire_policies_and_cross_day_memory(tmp_path: Path) -> None:
    """验证定时任务专属会话分区、三种 misfire_policy（skip / notify_only / run_once）及结果沉淀跨会话记忆。"""
    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_sched",
        log_level="WARNING",
        llm_model="fake-sched",
        memory_auto_consolidate=False,
    )
    from conftest import FakeDbManager, FakeToolChatModel

    notifier = InMemoryNotifier()
    task_store = InMemoryTaskStore()
    fake_llm = FakeToolChatModel()
    deps = RuntimeDependencies(
        db_manager=FakeDbManager(),
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        message_store=InMemoryMessageStore(),
        memory_store=InMemoryMemoryStore(),
        task_store=task_store,
        notifier=notifier,
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        enable_mcp=False,
        enable_skills=False,
        enable_dag=False,
        enable_scheduler_loop=False,
    )

    with TestClient(create_app(settings=settings, deps=deps)) as client:
        # 1. 创建 1 个普通聊天会话 + 1 个 Cron 循环任务 + 1 个一次性提醒
        chat_sid = client.post("/api/sessions", json={"title": "日常聊天"}).json()["data"]["session_id"]

        cron_task = client.post(
            "/api/tasks",
            json={
                "name": "每日 Codex 审查",
                "prompt": "审查项目核心改动并汇报高危风险",
                "trigger_type": "cron",
                "cron_expr": "0 15 * * 1-5",
                "memory_scope": "project:lucid",
                "misfire_policy": "run_once",
            },
        ).json()["data"]
        once_task = client.post(
            "/api/tasks",
            json={
                "name": "老王生日提醒",
                "prompt": "拟一份生日祝福语",
                "trigger_type": "once",
                "run_at": (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat(),
                "misfire_policy": "notify_only",
            },
        ).json()["data"]

        # 校验会话分区隔离：chat 列表不包含定时任务会话，task 列表包含专属会话与收件箱
        assert once_task["session_id"] == REMINDER_INBOX_SESSION_ID
        assert cron_task["session_id"] != chat_sid
        chat_sessions = client.get("/api/sessions", params={"session_type": "chat"}).json()["data"]
        task_sessions = client.get("/api/sessions", params={"session_type": "task"}).json()["data"]
        assert [s["session_id"] for s in chat_sessions] == [chat_sid]
        assert len(task_sessions) == 2

        # 2. 创建 3 个模拟离线错过 1 小时的任务验证 skip / notify_only / run_once
        past_due = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        t_skip = client.post(
            "/api/tasks",
            json={
                "name": "错过即跳过任务",
                "prompt": "不该补跑",
                "trigger_type": "once",
                "run_at": past_due,
                "misfire_policy": "skip",
                "misfire_grace_seconds": 60,
            },
        ).json()["data"]
        t_notify = client.post(
            "/api/tasks",
            json={
                "name": "错过仅通知任务",
                "prompt": "不该补跑只发通知",
                "trigger_type": "once",
                "run_at": past_due,
                "misfire_policy": "notify_only",
                "misfire_grace_seconds": 60,
            },
        ).json()["data"]
        t_run = client.post(
            "/api/tasks",
            json={
                "name": "开机补跑一次巡检",
                "prompt": "请汇报巡检核心结论：数据库索引健康无慢查询",
                "trigger_type": "once",
                "run_at": past_due,
                "memory_scope": "project:lucid",
                "misfire_policy": "run_once",
                "misfire_grace_seconds": 60,
            },
        ).json()["data"]

        tick = client.post("/api/tasks/tick").json()["data"]
        assert tick["due_count"] == 3
        by_id = {r["task_id"]: r for r in tick["results"]}
        assert by_id[t_skip["task_id"]]["status"] == "misfired_skipped"
        assert by_id[t_notify["task_id"]]["status"] == "misfired_notified"
        assert by_id[t_notify["task_id"]]["notified"] is True
        assert by_id[t_run["task_id"]]["status"] == "succeeded"
        assert by_id[t_run["task_id"]]["episode_id"] is not None
        assert by_id[t_run["task_id"]]["notified"] is True

        # 验证离线补跑结果已自动沉淀到 L4 情景记忆（跨会话可搜到）
        search = client.get("/api/memories/search", params={"q": "开机补跑一次巡检 数据库索引"}).json()["data"]
        assert any(
            ep["episode"]["source_type"] == EpisodeSourceType.SCHEDULED_TASK.value
            for ep in search["episodes"]
        )

        # 3. 手动触发 Cron 任务验证专属会话写入历史且保留下次触发时间
        trig = client.post(f"/api/tasks/{cron_task['task_id']}/trigger").json()["data"]
        assert trig["status"] == "succeeded"
        assert trig["next_run_at"] is not None
        task_msgs = client.get(f"/api/sessions/{cron_task['session_id']}/messages").json()["data"]
        assert len(task_msgs) == 2

        # 4. 桌面通知已记录（错过通知 + 补跑完成 + 手动触发完成）
        assert any(r.tag == "task_misfire" for r in notifier.records)
        assert any(r.tag == "task_completed" for r in notifier.records)
