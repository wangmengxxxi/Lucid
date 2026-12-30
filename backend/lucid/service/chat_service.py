"""核心对话与会话业务编排服务（类比 Spring @Service）。"""

from typing import Any, AsyncIterator, Optional
from uuid import uuid4

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage

from lucid.observability import AuditEventStore, EventBus, RunEventRecorder
from lucid.schemas import ChatMessageDTO, ChatResponse, EventType, LucidEvent, SessionInfo

from .session_store import SessionStore


class SessionNotFoundError(LookupError):
    """会话不存在异常。"""


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""


class ChatService:
    """编排会话管理、LangGraph 对话调用、透明事件流记录与历史回放。"""

    def __init__(
        self,
        *,
        graph: Any,
        session_store: SessionStore,
        audit_store: AuditEventStore,
        event_bus: EventBus,
        checkpointer: Any = None,
    ) -> None:
        self._graph = graph
        self._session_store = session_store
        self._audit_store = audit_store
        self._event_bus = event_bus
        self._checkpointer = checkpointer

    # ---------- 会话 CRUD ----------

    async def create_session(self, *, title: str = "新对话", persona: str = "default") -> SessionInfo:
        return await self._session_store.create(title=title, persona=persona)

    async def list_sessions(self, *, limit: int = 100) -> list[SessionInfo]:
        return await self._session_store.list_all(limit=limit)

    async def get_session(self, session_id: str) -> SessionInfo:
        info = await self._session_store.get(session_id)
        if info is None:
            raise SessionNotFoundError(f"未找到会话: {session_id}")
        return info

    async def delete_session(self, session_id: str) -> None:
        deleted = await self._session_store.delete(session_id)
        if not deleted:
            raise SessionNotFoundError(f"未找到会话: {session_id}")
        await self._audit_store.delete_by_session(session_id)
        if self._checkpointer is not None and hasattr(self._checkpointer, "adelete_thread"):
            await self._checkpointer.adelete_thread(session_id)

    # ---------- 历史消息与透明事件回放 ----------

    async def get_messages(self, session_id: str) -> list[ChatMessageDTO]:
        await self.get_session(session_id)
        snapshot = await self._graph.aget_state({"configurable": {"thread_id": session_id}})
        raw_messages: list[BaseMessage] = []
        if snapshot is not None and getattr(snapshot, "values", None):
            raw_messages = snapshot.values.get("messages", []) or []

        result: list[ChatMessageDTO] = []
        for msg in raw_messages:
            if isinstance(msg, HumanMessage):
                result.append(ChatMessageDTO(role="human", content=_extract_text(msg.content)))
            elif isinstance(msg, AIMessage):
                result.append(
                    ChatMessageDTO(
                        role="ai",
                        content=_extract_text(msg.content),
                        tool_calls=list(getattr(msg, "tool_calls", None) or []),
                    )
                )
            elif isinstance(msg, ToolMessage):
                result.append(
                    ChatMessageDTO(
                        role="tool",
                        content=_extract_text(msg.content),
                        name=msg.name,
                    )
                )
        return result

    async def list_session_events(
        self,
        session_id: str,
        *,
        event_type: Optional[EventType] = None,
        limit: int = 200,
    ) -> list[LucidEvent]:
        await self.get_session(session_id)
        return await self._audit_store.list_by_session(session_id, event_type=event_type, limit=limit)

    async def list_run_events(self, run_id: str) -> list[LucidEvent]:
        return await self._audit_store.list_by_run(run_id)

    # ---------- 同步对话（Swagger / HTTP 调试与调用） ----------

    async def chat(self, session_id: str, content: str) -> ChatResponse:
        session = await self.get_session(session_id)
        run_id = f"run_{uuid4().hex[:12]}"
        recorder = RunEventRecorder(
            session_id=session_id,
            run_id=run_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )
        config = {
            "configurable": {
                "thread_id": session_id,
                "run_id": run_id,
                "persona": session.persona,
                "recorder": recorder,
                "pinned_tools": set(),
            }
        }

        final_state = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=content)]},
            config=config,
        )

        reply = self._extract_last_ai_reply(final_state.get("messages", []))
        await self._auto_touch_session(session, content)
        return ChatResponse(
            session_id=session_id,
            run_id=run_id,
            reply=reply,
            events=recorder.events,
        )

    # ---------- 流式对话（WebSocket 打字机输出 + 同步透明事件广播） ----------

    async def stream_chat(self, session_id: str, content: str) -> AsyncIterator[dict[str, Any]]:
        session = await self.get_session(session_id)
        run_id = f"run_{uuid4().hex[:12]}"
        recorder = RunEventRecorder(
            session_id=session_id,
            run_id=run_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )
        config = {
            "configurable": {
                "thread_id": session_id,
                "run_id": run_id,
                "persona": session.persona,
                "recorder": recorder,
                "pinned_tools": set(),
            }
        }

        streamed_chunks: list[str] = []
        last_full_reply = ""

        async for mode, chunk in self._graph.astream(
            {"messages": [HumanMessage(content=content)]},
            config=config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                message_chunk, metadata = chunk
                node_name = (metadata or {}).get("langgraph_node")
                if node_name == "agent" and isinstance(message_chunk, (AIMessageChunk, AIMessage)):
                    if getattr(message_chunk, "tool_call_chunks", None) or getattr(
                        message_chunk, "tool_calls", None
                    ):
                        continue
                    delta = _extract_text(message_chunk.content)
                    if delta:
                        streamed_chunks.append(delta)
                        yield {"type": "token", "run_id": run_id, "delta": delta}
            elif mode == "updates" and isinstance(chunk, dict):
                agent_update = chunk.get("agent")
                if isinstance(agent_update, dict):
                    msgs = agent_update.get("messages", [])
                    candidate = self._extract_last_ai_reply(msgs)
                    if candidate:
                        last_full_reply = candidate

        final_reply = "".join(streamed_chunks) or last_full_reply
        # 兼容非流式替身模型：若底层模型未触发 messages chunk，则回退发送完整回复帧
        if not streamed_chunks and final_reply:
            yield {"type": "token", "run_id": run_id, "delta": final_reply}

        await self._auto_touch_session(session, content)
        yield {"type": "done", "run_id": run_id, "reply": final_reply}

    async def _auto_touch_session(self, session: SessionInfo, user_content: str) -> None:
        auto_title: Optional[str] = None
        if session.title == "新对话":
            cleaned = " ".join(user_content.strip().split())
            if cleaned:
                auto_title = cleaned[:24] + ("..." if len(cleaned) > 24 else "")
        await self._session_store.touch(session.session_id, new_title=auto_title)

    @staticmethod
    def _extract_last_ai_reply(messages: list[BaseMessage]) -> str:
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
                text = _extract_text(msg.content)
                if text:
                    return text
        return ""
