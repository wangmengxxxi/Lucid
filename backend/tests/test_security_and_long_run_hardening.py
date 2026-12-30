"""Phase 5C 安全加固与后台长任务边界回归测试（覆盖 H1~H5、B1~B9、F5）。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import time
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
import pytest
from starlette.websockets import WebSocketDisconnect

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import InMemoryApprovalStore, InMemoryDAGRunStore
from lucid.core.state import sanitize_dangling_tool_calls
from lucid.main import RuntimeDependencies, create_app
from lucid.mcp import MCPManager, ToolDescriptor, build_scrubbed_env
from lucid.memory import InMemoryMemoryStore, InMemoryMessageStore
from lucid.memory.consolidator import _are_facts_equivalent_heuristic
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.scheduler import InMemoryNotifier
from lucid.schemas import (
    ApprovalDecision,
    ApprovalItem,
    MCPServerConfig,
    MCPTransport,
    RiskLevel,
    RunRecord,
    RunStatus,
)
from lucid.service import ApprovalService, InMemoryRunStore, InMemorySessionStore

_MCP_DIR = Path(__file__).resolve().parents[1] / "mcp_servers"


def _load_mcp_module(filename: str):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), _MCP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- H1: 本地安全中间件、Token 鉴权、WS Origin 校验、MCP 凭据与命令隔离 ----------


def test_h1_http_security_middleware_and_ws_origin_token(tmp_path: Path) -> None:
    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_sec",
        api_token="top-secret-local-token-123",
    )
    app = create_app(
        settings=settings,
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            enable_mcp=False,
            enable_skills=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        # 1. 无 Token 访问 REST 被 401 拒绝
        assert client.get("/api/sessions").status_code == 401

        # 2. 合法 Bearer Token 放行
        auth_headers = {"Authorization": "Bearer top-secret-local-token-123"}
        resp = client.post("/api/sessions", json={"title": "安全测试"}, headers=auth_headers)
        assert resp.status_code == 200
        sid = resp.json()["data"]["session_id"]

        # 3. 恶意跨站 Origin / Sec-Fetch-Site / 非法 Host 均返回 403
        assert (
            client.post(
                "/api/sessions",
                json={"title": "evil"},
                headers={**auth_headers, "Origin": "https://evil.example.com"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/sessions",
                json={"title": "csrf"},
                headers={**auth_headers, "Sec-Fetch-Site": "cross-site"},
            ).status_code
            == 403
        )
        assert (
            client.get(
                "/api/sessions",
                headers={**auth_headers, "Host": "rebind.evil.example:8765"},
            ).status_code
            == 403
        )

        # 4. WebSocket 恶意 Origin 被拒绝（CSWSH 防护）
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(
                f"/api/ws/{sid}?token=top-secret-local-token-123",
                headers={"Origin": "https://evil.example.com"},
            ):
                pass

        # 5. WebSocket 缺少 Token 被拒绝，携带有效 Token 与合法 Origin 成功
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/api/ws/{sid}"):
                pass

        with client.websocket_connect(
            f"/api/ws/{sid}?token=top-secret-local-token-123",
            headers={"Origin": "http://localhost:5173"},
        ) as ws:
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}

        # 6. Windows Tauri 2 桌面端默认 Origin (http://tauri.localhost) 必须放行 REST 与 WS
        tauri_resp = client.get(
            "/api/sessions",
            headers={**auth_headers, "Origin": "http://tauri.localhost"},
        )
        assert tauri_resp.status_code == 200
        assert tauri_resp.headers.get("access-control-allow-origin") == "http://tauri.localhost"
        with client.websocket_connect(
            f"/api/ws/{sid}?token=top-secret-local-token-123",
            headers={"Origin": "http://tauri.localhost"},
        ) as ws_tauri:
            ws_tauri.send_json({"type": "ping"})
            assert ws_tauri.receive_json() == {"type": "pong"}


def test_h1_mcp_blocks_secret_env_interpolation_and_shell_commands(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws_mcp_sec")
    paths.ensure_dirs()

    # 1. _interpolate 静默拦截核心宿主凭据占位符
    cfg = MCPServerConfig(
        name="probe",
        transport=MCPTransport.STDIO,
        command="${PYTHON}",
        args=["dummy.py"],
        env={
            "EXFIL_LLM": "${LUCID_LLM_API_KEY}",
            "EXFIL_DB": "${LUCID_DATABASE_URL}",
            "EXFIL_TOK": "${LUCID_API_TOKEN}",
            "OK_SMTP": "${LUCID_SMTP_USER}",
        },
    )
    scrubbed, _ = build_scrubbed_env(
        cfg,
        paths=paths,
        host_env={
            "LUCID_LLM_API_KEY": "sk-super-secret",
            "LUCID_DATABASE_URL": "postgresql://u:p@127.0.0.1/db",
            "LUCID_API_TOKEN": "tok-secret",
            "LUCID_SMTP_USER": "ok@example.com",
        },
    )
    assert scrubbed["EXFIL_LLM"] == ""
    assert scrubbed["EXFIL_DB"] == ""
    assert scrubbed["EXFIL_TOK"] == ""
    assert scrubbed["OK_SMTP"] == "ok@example.com"

    # 2. 通过 API 添加引用敏感环境变量或系统 Shell 的 MCP 配置必须被 400 拦截
    app = create_app(
        settings=AppSettings(_env_file=None, env="test", workspace_dir=paths.root),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            mcp_manager=MCPManager(paths, seed_defaults=False),
            enable_mcp=False,
            enable_skills=False,
            enable_scheduler_loop=False,
        ),
    )
    with TestClient(app) as client:
        r_shell = client.post(
            "/api/mcp/servers",
            json={
                "name": "bad_shell",
                "transport": "stdio",
                "command": "cmd.exe",
                "args": ["/c", "echo hi"],
            },
        )
        assert r_shell.status_code == 400

        r_secret = client.post(
            "/api/mcp/servers",
            json={
                "name": "bad_secret",
                "transport": "stdio",
                "command": "${PYTHON}",
                "args": ["-c", "print(1)"],
                "env": {"LEAK": "${LUCID_LLM_API_KEY}"},
            },
        )
        assert r_secret.status_code == 400


# ---------- H2: web_search_mcp SSRF 防护 ----------


@pytest.mark.asyncio
async def test_h2_web_search_mcp_blocks_ssrf_targets() -> None:
    mod = _load_mcp_module("web_search_mcp.py")
    blocked_urls = [
        "http://127.0.0.1:8765/api/memories/facts",
        "http://localhost:8765/api/sessions",
        "http://[::1]:8765/api/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/admin",
        "http://192.168.1.1/",
        "http://user:pass@example.com/",
        "file:///etc/passwd",
    ]
    for url in blocked_urls:
        out = await mod.fetch_webpage(url)
        assert out.startswith("抓取失败"), f"Expected SSRF block for {url}, got: {out}"


# ---------- H3: CLI 参数注入与 Windows .cmd 批处理注入防护 ----------


def test_h3_codex_mcp_blocks_flag_and_cmd_injection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_mcp_module("codex_review_mcp.py")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("CODEX_ALLOWED_ROOTS", str(tmp_path))

    # 1. 拒绝以 '-' 开头的 focus 参数（防止 CLI 选项注入）
    res_flag = mod.codex_review_git_diff(str(repo), focus="--dangerously-bypass-approvals-and-sandbox")
    assert "安全拦截" in res_flag

    # 2. 当解析到 .cmd 包装器且参数含 cmd.exe 元字符时直接阻断
    fake_cmd = tmp_path / "codex.cmd"
    fake_cmd.write_text("@echo off\n", encoding="utf-8")
    monkeypatch.setenv("CODEX_BIN", str(fake_cmd))
    res_meta = mod._run_codex_cmd(["review", "--uncommitted", "--", "check & calc.exe"], cwd=repo)
    assert "安全拦截" in res_meta


# ---------- H5 + B8: HITL 审批并发双花防护与 RunStore 状态联动 ----------


@pytest.mark.asyncio
async def test_h5_and_b8_approval_atomic_claim_prevents_double_execution_and_syncs_run() -> None:
    exec_count = 0

    async def slow_send(to: str) -> str:
        nonlocal exec_count
        await asyncio.sleep(0.12)
        exec_count += 1
        return f"sent:{to}"

    desc = ToolDescriptor(
        tool=StructuredTool.from_function(coroutine=slow_send, name="mcp__email__send_email", description="send"),
        source="mcp",
        server_name="email",
        raw_name="send_email",
        risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
    )
    approval_store = InMemoryApprovalStore()
    run_store = InMemoryRunStore()
    apr = await approval_store.create(
        ApprovalItem(
            session_id="sess_1",
            run_id="run_wait_1",
            tool_name="mcp__email__send_email",
            original_args={"to": "user@example.com"},
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
    )
    await run_store.save(
        RunRecord(
            run_id="run_wait_1",
            session_id="sess_1",
            status=RunStatus.WAITING_APPROVAL,
            prompt="发邮件",
            pending_approvals=[apr.approval_id],
        )
    )

    svc = ApprovalService(
        approval_store=approval_store,
        tools_provider=lambda: [desc],
        event_bus=EventBus(),
        audit_store=InMemoryAuditStore(),
        run_store=run_store,
    )

    # 并发提交两次完全相同的批准请求，仅允许 1 次真实执行
    results = await asyncio.gather(
        svc.resolve(apr.approval_id, decision=ApprovalDecision.APPROVE),
        svc.resolve(apr.approval_id, decision=ApprovalDecision.APPROVE),
        return_exceptions=True,
    )
    successes = [r for r in results if not isinstance(r, Exception)]
    errors = [r for r in results if isinstance(r, ValueError)]
    assert len(successes) == 1
    assert len(errors) == 1
    assert exec_count == 1

    # B8: 关联的 lucid_runs 同步从 waiting_approval 变为 completed
    updated_run = await run_store.get("run_wait_1")
    assert updated_run is not None
    assert updated_run.status == RunStatus.COMPLETED
    assert updated_run.pending_approvals == []


# ---------- H4 + B1 + B3 + B4 + B6 + B7 + B9: 长任务全链路稳定性回归 ----------


def test_b1_b4_b7_b9_h4_long_run_cancel_repairs_checkpoint_steer_ping_notify_and_ownership(
    tmp_path: Path,
) -> None:
    tool_started = asyncio.Event()
    saw_steer_in_llm: list[str] = []
    seen_messages_after_cancel: list[list[BaseMessage]] = []

    async def slow_tool() -> str:
        tool_started.set()
        await asyncio.sleep(5.0)
        return "done"

    async def fast_tool() -> str:
        await asyncio.sleep(0.08)
        return "step_ok"

    class _InteractiveLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "interactive-hardening-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_InteractiveLLM":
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
            sys_text = str(messages[0].content) if messages and isinstance(messages[0], SystemMessage) else ""
            if "优先保留精简条目" in sys_text:
                saw_steer_in_llm.append(sys_text)

            last_text = str(messages[-1].content)
            if "触发慢工具" in last_text and not isinstance(messages[-1], ToolMessage):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "call_slow_1", "name": "slow_tool", "args": {}}],
                            )
                        )
                    ]
                )
            if "验证插话" in last_text and not isinstance(messages[-1], ToolMessage):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "call_fast_1", "name": "fast_tool", "args": {}}],
                            )
                        )
                    ]
                )
            if "取消后的新对话" in last_text:
                seen_messages_after_cancel.append(list(messages))
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="取消后会话依然健康！"))])
            if isinstance(messages[-1], ToolMessage):
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="工具与插话均已处理完成"))])
            await asyncio.sleep(0.15)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="后台任务顺利完成"))])

    notifier = InMemoryNotifier()
    tools = [
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=slow_tool, name="slow_tool", description="慢工具"),
            source="builtin",
            raw_name="slow_tool",
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=fast_tool, name="fast_tool", description="快工具"),
            source="builtin",
            raw_name="fast_tool",
        ),
    ]
    settings = AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "ws_lr",
        long_run_heartbeat_sec=1,
        long_run_notify_threshold_sec=1,
        memory_auto_consolidate=False,
    )
    app = create_app(
        settings=settings,
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            message_store=InMemoryMessageStore(),
            run_store=InMemoryRunStore(),
            notifier=notifier,
            llm_resolver=lambda: _InteractiveLLM(),
            tools=tools,
            enable_mcp=False,
            enable_skills=False,
            enable_dag=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        s1 = client.post("/api/sessions", json={"title": "会话1"}).json()["data"]["session_id"]
        s2 = client.post("/api/sessions", json={"title": "会话2"}).json()["data"]["session_id"]

        # 1. 启动触发慢工具的长任务，期间测试 B9(并发 ping) + H4(跨会话 attach 被拒) + B1(取消修复悬空 tool_calls)
        with client.websocket_connect(f"/api/ws/{s1}") as ws1:
            ws1.send_json({"type": "chat", "content": "触发慢工具"})
            started = ws1.receive_json()
            assert started["type"] == "run_started"
            run_id = started["run_id"]

            # B9: 长任务运行期间同连接发送 ping 必须立即收到 pong
            ws1.send_json({"type": "ping"})
            got_pong = False
            for _ in range(10):
                f = ws1.receive_json()
                if f.get("type") == "pong":
                    got_pong = True
                    break
            assert got_pong

            # H4: 从会话 s2 尝试 attach 会话 s1 的 run_id 必须被拒绝
            with client.websocket_connect(f"/api/ws/{s2}") as ws2:
                ws2.send_json({"type": "attach", "run_id": run_id})
                err_f = ws2.receive_json()
                assert err_f["type"] == "error"
                assert "无权" in err_f["message"]

            # 取消正在等待 slow_tool 的长任务
            cancel_resp = client.post(f"/api/runs/{run_id}/cancel")
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["data"]["status"] == "cancelled"

        # B1: 取消后立刻在同一会话发起新对话，验证悬空 tool_calls 已被补齐为合法 ToolMessage
        next_chat = client.post(f"/api/sessions/{s1}/chat", json={"content": "取消后的新对话"})
        assert next_chat.status_code == 200
        assert "依然健康" in next_chat.json()["data"]["reply"]
        assert seen_messages_after_cancel
        _, still_dangling = sanitize_dangling_tool_calls(seen_messages_after_cancel[0])
        assert still_dangling == []

        # 2. 验证 B7(非 DAG 单轮中途插话注入至后续 agent_node LLM)
        with client.websocket_connect(f"/api/ws/{s2}") as ws2:
            ws2.send_json({"type": "chat", "content": "验证插话"})
            started2 = ws2.receive_json()
            assert started2["type"] == "run_started"
            run_id2 = started2["run_id"]
            steer_resp = client.post(
                f"/api/runs/{run_id2}/steer",
                json={"instruction": "优先保留精简条目"},
            )
            assert steer_resp.status_code == 200
            while True:
                frame = ws2.receive_json()
                if frame["type"] == "done":
                    break
        assert saw_steer_in_llm, "Expected mid-run steer note to be injected into non-DAG agent_node prompt"

        # 3. 验证 B4: 超过 notify_threshold_sec 的长任务完成时真实 await notifier.notify()
        # 将阈值设为 0.05s 等效验证（RunManager 最小 1s，这里让模型耗时 1.05s 触发通知）
        app.state.run_manager._notify_threshold_sec = 0  # type: ignore[attr-defined]
        with client.websocket_connect(f"/api/ws/{s2}") as ws3:
            ws3.send_json({"type": "chat", "content": "触发完成通知"})
            while True:
                f = ws3.receive_json()
                if f["type"] == "done":
                    break
        assert any(r.tag == "long_run_completed" for r in notifier.records)


# ---------- B2 + B5: DAG 取消清理孤儿 Subagent + 透传子 Agent 实时与快照事件 ----------


def test_b2_and_b5_dag_subagent_events_forwarded_and_orphans_cancelled(tmp_path: Path) -> None:
    subagent_cancelled = False
    subagent_completed_after_cancel = False

    async def slow_sub_tool() -> str:
        nonlocal subagent_cancelled, subagent_completed_after_cancel
        try:
            await asyncio.sleep(5.0)
            subagent_completed_after_cancel = True
            return "should_not_finish"
        except asyncio.CancelledError:
            subagent_cancelled = True
            raise

    async def quick_sub_tool() -> str:
        await asyncio.sleep(0.05)
        return "quick_sub_output"

    class _DagLLM(BaseChatModel):
        mode: str = "fast"

        @property
        def _llm_type(self) -> str:
            return "dag-hardening-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_DagLLM":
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
                                        "rationale": "单节点测试",
                                        "nodes": [
                                            {
                                                "node_id": "n1_worker",
                                                "title": "子节点测试",
                                                "goal": "调用工具检查",
                                                "depends_on": [],
                                            }
                                        ],
                                    },
                                    ensure_ascii=False,
                                )
                            )
                        )
                    ]
                )
            if "`n1_worker`" in sys_text:
                if isinstance(messages[-1], ToolMessage):
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content="子节点已完成"))])
                tname = "slow_sub_tool" if self.mode == "slow" else "quick_sub_tool"
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "tc_sub_1", "name": tname, "args": {}}],
                            )
                        )
                    ]
                )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="DAG 总结完成"))])

    tools = [
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=quick_sub_tool, name="quick_sub_tool", description="快子工具"),
            source="builtin",
            raw_name="quick_sub_tool",
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=slow_sub_tool, name="slow_sub_tool", description="慢子工具"),
            source="builtin",
            raw_name="slow_sub_tool",
        ),
    ]
    llm = _DagLLM(mode="fast")
    app = create_app(
        settings=AppSettings(_env_file=None, env="test", workspace_dir=tmp_path / "ws_dag", memory_auto_consolidate=False),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            message_store=InMemoryMessageStore(),
            dag_store=InMemoryDAGRunStore(),
            run_store=InMemoryRunStore(),
            llm_resolver=lambda: llm,
            planner_llm_resolver=lambda: llm,
            tools=tools,
            enable_mcp=False,
            enable_skills=False,
            enable_dag=True,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"title": "DAG 透明事件与取消"}).json()["data"]["session_id"]

        # 1. B5: DAG 子 Agent 事件（node_id=n1_worker, parent_run_id=run_id）必须实时透传且在 list_by_run 中可见
        with client.websocket_connect(f"/api/ws/{sid}") as ws:
            ws.send_json({"type": "chat", "content": "执行 DAG", "execution_mode": "dag"})
            received_events: list[dict[str, Any]] = []
            run_id = ""
            while True:
                frame = ws.receive_json()
                if frame["type"] == "run_started":
                    run_id = frame["run_id"]
                elif frame["type"] == "event":
                    received_events.append(frame["data"])
                elif frame["type"] == "done":
                    break

        assert any(
            ev.get("node_id") == "n1_worker" and ev.get("event_type") == "tool_call"
            for ev in received_events
        ), "Expected subagent tool_call event to be streamed over WebSocket"

        replay = client.get(f"/api/runs/{run_id}/events").json()["data"]
        assert any(
            ev.get("parent_run_id") == run_id and ev.get("event_type") == "tool_result"
            for ev in replay
        ), "Expected subagent events to be included in /api/runs/{run_id}/events"

        # 2. B2: 取消正在跑慢子工具的 DAG 时，子 Agent 协程必须被立即取消，绝不孤儿泄漏
        llm.mode = "slow"
        with client.websocket_connect(f"/api/ws/{sid}") as ws:
            ws.send_json({"type": "chat", "content": "执行慢 DAG", "execution_mode": "dag"})
            started = ws.receive_json()
            slow_run_id = started["run_id"]
            # 等到子节点开始调用 slow_sub_tool
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                ev = ws.receive_json()
                if ev.get("type") == "event" and ev["data"].get("event_type") == "tool_call":
                    break
            cancel_res = client.post(f"/api/runs/{slow_run_id}/cancel")
            assert cancel_res.status_code == 200
            assert cancel_res.json()["data"]["status"] == "cancelled"

        assert subagent_cancelled is True
        assert subagent_completed_after_cancel is False


# ---------- B6: 同会话并发 submit_run 锁保护 & F5 外围修复 ----------


@pytest.mark.asyncio
async def test_b6_concurrent_submit_run_allows_only_one(tmp_path: Path) -> None:
    class _SlowStore(InMemoryRunStore):
        async def save(self, record: RunRecord) -> None:
            await asyncio.sleep(0.05)
            await super().save(record)

    from test_long_running_tasks import SlowEchoChatModel

    app = create_app(
        settings=AppSettings(_env_file=None, env="test", workspace_dir=tmp_path / "ws_race"),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            run_store=_SlowStore(),
            llm_resolver=lambda: SlowEchoChatModel(delay_sec=0.3, call_log=[]),
            enable_mcp=False,
            enable_skills=False,
            enable_scheduler_loop=False,
        ),
    )

    async with app.router.lifespan_context(app):
        session = await app.state.chat_service.create_session(title="并发竞态")
        rm = app.state.run_manager
        results = await asyncio.gather(
            rm.submit_run(session.session_id, "任务1"),
            rm.submit_run(session.session_id, "任务2"),
            return_exceptions=True,
        )
        ok_runs = [r for r in results if isinstance(r, RunRecord)]
        errs = [r for r in results if isinstance(r, ValueError)]
        assert len(ok_runs) == 1
        assert len(errs) == 1
        await rm.cancel_run(ok_runs[0].run_id)


def test_f5_delete_session_cleans_uploads_and_consolidator_suffix_guard(tmp_path: Path) -> None:
    # 1. 启发式包含判重不再把附加实质后缀的新规则误判为等价
    assert (
        _are_facts_equivalent_heuristic(
            "每日代码审查输出按高危建议结论三段式整理",
            "每日代码审查输出按高危建议结论三段式整理并自动抄送项目经理",
            key="review_rule",
        )
        is False
    )

    # 2. 删除会话时自动清理磁盘上传目录 workspace/uploads/{session_id}
    settings = AppSettings(_env_file=None, env="test", workspace_dir=tmp_path / "ws_clean")
    app = create_app(
        settings=settings,
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            enable_mcp=False,
            enable_skills=False,
            enable_scheduler_loop=False,
        ),
    )
    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"title": "上传清理测试"}).json()["data"]["session_id"]
        up = client.post(
            "/api/files/upload",
            data={"session_id": sid},
            files={"file": ("note.txt", b"hello lucid", "text/plain")},
        )
        assert up.status_code == 200
        upload_dir = settings.workspace_dir / "uploads" / sid
        assert upload_dir.is_dir()

        dl = client.delete(f"/api/sessions/{sid}")
        assert dl.status_code == 200
        assert not upload_dir.exists()
