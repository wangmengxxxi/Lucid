"""Phase 1 端到端接口测试：会话管理、同步对话、工具透明审计、历史回放与 WebSocket 流式对话。"""

from fastapi.testclient import TestClient


def test_session_crud_and_not_found(client: TestClient) -> None:
    created = client.post("/api/sessions", json={"title": "新对话", "persona": "default"})
    assert created.status_code == 200
    session_id = created.json()["data"]["session_id"]

    listed = client.get("/api/sessions")
    assert listed.status_code == 200
    assert any(item["session_id"] == session_id for item in listed.json()["data"])

    fetched = client.get(f"/api/sessions/{session_id}")
    assert fetched.status_code == 200
    assert fetched.json()["data"]["session_id"] == session_id

    deleted = client.delete(f"/api/sessions/{session_id}")
    assert deleted.status_code == 200
    assert deleted.json()["data"]["deleted"] is True

    missing = client.get(f"/api/sessions/{session_id}")
    assert missing.status_code == 404
    assert missing.json()["code"] == 404


def test_sync_chat_with_tool_call_and_event_replay(client: TestClient) -> None:
    session_id = client.post("/api/sessions", json={}).json()["data"]["session_id"]

    # 第 1 轮：触发 calculator 工具调用，检验完整透明链路
    resp1 = client.post(f"/api/sessions/{session_id}/chat", json={"content": "请帮我计算一下"})
    assert resp1.status_code == 200
    body1 = resp1.json()["data"]
    run_id = body1["run_id"]
    assert "60" in body1["reply"]

    event_types = [e["event_type"] for e in body1["events"]]
    assert event_types == ["llm_input", "tool_call", "tool_result", "llm_input", "ai_message"]
    assert [e["step_index"] for e in body1["events"]] == [0, 1, 2, 3, 4]
    assert body1["events"][1]["payload"]["tool"] == "calculator"
    assert body1["events"][2]["payload"]["status"] == "ok"
    assert body1["events"][2]["duration_ms"] is not None

    # 校验自动生成会话标题
    session_info = client.get(f"/api/sessions/{session_id}").json()["data"]
    assert session_info["title"] == "请帮我计算一下"

    # 按 run_id 回放历史透明事件
    run_replay = client.get(f"/api/runs/{run_id}/events")
    assert run_replay.status_code == 200
    assert [e["event_type"] for e in run_replay.json()["data"]] == event_types

    # 按 session_id + event_type 过滤回放
    filtered = client.get(f"/api/sessions/{session_id}/events", params={"event_type": "tool_call"})
    assert filtered.status_code == 200
    assert len(filtered.json()["data"]) == 1

    # 第 2 轮：验证多轮记忆保持（Checkpoint 生效）
    resp2 = client.post(f"/api/sessions/{session_id}/chat", json={"content": "刚才我说的是什么？"})
    assert resp2.status_code == 200
    assert "请帮我计算一下" in resp2.json()["data"]["reply"]

    # 拉取历史消息
    history = client.get(f"/api/sessions/{session_id}/messages")
    assert history.status_code == 200
    roles = [m["role"] for m in history.json()["data"]]
    assert roles == ["human", "ai", "tool", "ai", "human", "ai"]


def test_websocket_streaming_tokens_and_transparent_events(client: TestClient) -> None:
    session_id = client.post("/api/sessions", json={"title": "WS 测试"}).json()["data"]["session_id"]

    with client.websocket_connect(f"/api/ws/{session_id}") as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}

        ws.send_json({"type": "chat", "content": "现在几点了？"})

        frames = []
        while True:
            frame = ws.receive_json()
            frames.append(frame)
            if frame["type"] == "done":
                break

    event_frames = [f["data"] for f in frames if f["type"] == "event"]
    token_frames = [f for f in frames if f["type"] == "token"]
    done_frame = frames[-1]

    assert done_frame["type"] == "done"
    assert "当前本地时间" in done_frame["reply"]
    assert "".join(f["delta"] for f in token_frames) == done_frame["reply"]
    assert [e["event_type"] for e in event_frames] == [
        "llm_input",
        "tool_call",
        "tool_result",
        "llm_input",
        "ai_message",
    ]
    assert all(e["run_id"] == done_frame["run_id"] for e in event_frames)
