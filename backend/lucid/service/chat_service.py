"""核心对话与会话业务编排服务（类比 Spring @Service）：含全量消息解耦落盘与 L2 软阈值异步维护。"""

import asyncio
import logging
import shutil
import time
from typing import Any, AsyncIterator, Callable, Literal, Optional
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import (
    ApprovalStore,
    DAGOrchestrator,
    DAGRunStore,
    PromptBuilder,
    extract_llm_usage,
    list_workspace_directory,
    normalize_workspace_dir,
    preview_workspace_file,
)
from lucid.core.state import (
    estimate_messages_tokens,
    estimate_text_tokens,
    fold_old_tool_messages,
    sanitize_dangling_tool_calls,
    split_into_turns,
    trim_context_messages,
)
from lucid.memory import MessageStore
from lucid.observability import AuditEventStore, EventBus, RunEventRecorder
from lucid.schemas import (
    ChatMessageDTO,
    ChatResponse,
    EventType,
    LucidEvent,
    SessionInfo,
    StructuredSummary,
    WorkspaceFilePreviewDTO,
    WorkspaceTreeResponse,
)

from .memory_service import MemoryService
from .session_store import SessionStore

logger = logging.getLogger("lucid.service.chat")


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


def _lc_message_to_dto(msg: BaseMessage, *, run_id: Optional[str] = None) -> Optional[ChatMessageDTO]:
    if isinstance(msg, HumanMessage):
        return ChatMessageDTO(role="human", content=_extract_text(msg.content), run_id=run_id)
    if isinstance(msg, AIMessage):
        return ChatMessageDTO(
            role="ai",
            content=_extract_text(msg.content),
            tool_calls=list(getattr(msg, "tool_calls", None) or []),
            run_id=run_id,
        )
    if isinstance(msg, ToolMessage):
        art_id = (getattr(msg, "additional_kwargs", None) or {}).get("artifact_id")
        return ChatMessageDTO(
            role="tool",
            content=_extract_text(msg.content),
            name=msg.name,
            run_id=run_id,
            artifact_id=art_id,
        )
    return None


class ChatService:
    """编排会话管理、LangGraph 对话调用、独立全量消息存档、L2 异步摘要与透明事件流回放。"""

    def __init__(
        self,
        *,
        graph: Any,
        session_store: SessionStore,
        audit_store: AuditEventStore,
        event_bus: EventBus,
        checkpointer: Any = None,
        message_store: Optional[MessageStore] = None,
        memory_service: Optional[MemoryService] = None,
        dag_orchestrator: Optional[DAGOrchestrator] = None,
        dag_store: Optional[DAGRunStore] = None,
        approval_store: Optional[ApprovalStore] = None,
        llm_resolver: Optional[Callable[[], BaseChatModel]] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        settings: Optional[AppSettings] = None,
        paths: Optional[WorkspacePaths] = None,
    ) -> None:
        self._graph = graph
        self._session_store = session_store
        self._audit_store = audit_store
        self._event_bus = event_bus
        self._checkpointer = checkpointer
        self._message_store = message_store
        self._memory_service = memory_service
        self._dag_orchestrator = dag_orchestrator
        self._dag_store = dag_store
        self._approval_store = approval_store
        self._llm_resolver = llm_resolver
        self._prompt_builder = prompt_builder
        self._settings = settings
        self._paths = paths
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    # ---------- 会话 CRUD ----------

    async def create_session(
        self,
        *,
        title: str = "新对话",
        persona: str = "default",
        session_type: Literal["chat", "task"] = "chat",
        task_id: Optional[str] = None,
        workspace_path: Optional[str] = None,
    ) -> SessionInfo:
        normalized_ws = normalize_workspace_dir(workspace_path)
        return await self._session_store.create(
            title=title,
            persona=persona,
            session_type=session_type,
            task_id=task_id,
            workspace_path=normalized_ws,
        )

    async def update_session_workspace(
        self, session_id: str, workspace_path: Optional[str]
    ) -> SessionInfo:
        await self.get_session(session_id)
        normalized_ws = normalize_workspace_dir(workspace_path)
        updated = await self._session_store.set_workspace_path(session_id, normalized_ws)
        if updated is None:
            raise SessionNotFoundError(f"未找到会话: {session_id}")
        return updated

    async def list_session_workspace_files(
        self, session_id: str, *, subdir: str = ""
    ) -> WorkspaceTreeResponse:
        session = await self.get_session(session_id)
        if not session.workspace_path:
            raise ValueError("当前对话尚未绑定本地工作区目录")
        return await asyncio.to_thread(
            list_workspace_directory, session.workspace_path, subdir=subdir
        )

    async def preview_session_workspace_file(
        self,
        session_id: str,
        *,
        path: str,
        start_line: int = 1,
        end_line: int = 240,
    ) -> WorkspaceFilePreviewDTO:
        session = await self.get_session(session_id)
        if not session.workspace_path:
            raise ValueError("当前对话尚未绑定本地工作区目录")
        return await asyncio.to_thread(
            preview_workspace_file,
            session.workspace_path,
            path,
            start_line=start_line,
            end_line=end_line,
        )

    async def list_sessions(
        self,
        *,
        limit: int = 100,
        session_type: Optional[Literal["chat", "task"]] = None,
    ) -> list[SessionInfo]:
        return await self._session_store.list_all(limit=limit, session_type=session_type)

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
        if self._message_store is not None:
            await self._message_store.delete_by_session(session_id)
        if self._memory_service is not None:
            await self._memory_service.delete_session_artifacts(session_id)
        if self._dag_store is not None:
            await self._dag_store.delete_by_session(session_id)
        if self._approval_store is not None:
            await self._approval_store.delete_by_session(session_id)
        if self._checkpointer is not None and hasattr(self._checkpointer, "adelete_thread"):
            await self._checkpointer.adelete_thread(session_id)
        # F5: 同步清理该会话的磁盘上传附件目录（防残留敏感文件）
        if self._paths is not None:
            safe_sid = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in session_id).strip("._")[:64]
            if safe_sid:
                upload_dir = (self._paths.uploads_dir / safe_sid).resolve()
                if upload_dir.is_relative_to(self._paths.uploads_dir.resolve()) and upload_dir.is_dir():
                    shutil.rmtree(upload_dir, ignore_errors=True)

    async def repair_interrupted_checkpoint(self, session_id: str) -> int:
        """B1: 若任务在工具执行阶段被取消或超时，为尾部悬空 AIMessage(tool_calls) 补齐占位 ToolMessage。"""
        if not hasattr(self._graph, "aget_state") or not hasattr(self._graph, "aupdate_state"):
            return 0
        snapshot = await self._graph.aget_state({"configurable": {"thread_id": session_id}})
        if snapshot is None or not getattr(snapshot, "values", None):
            return 0
        raw_messages: list[BaseMessage] = list(snapshot.values.get("messages", []) or [])
        if not raw_messages:
            return 0
        # 仅在消息尾部存在未配对的 AIMessage(tool_calls) 时追加补齐（避免插入中间错序）
        last_ai_idx = len(raw_messages) - 1
        while last_ai_idx >= 0 and isinstance(raw_messages[last_ai_idx], ToolMessage):
            last_ai_idx -= 1
        if last_ai_idx < 0 or not isinstance(raw_messages[last_ai_idx], AIMessage):
            return 0
        tail_slice = raw_messages[last_ai_idx:]
        _, synthesized = sanitize_dangling_tool_calls(tail_slice)
        if not synthesized:
            return 0
        await self._graph.aupdate_state(
            {"configurable": {"thread_id": session_id}},
            {"messages": synthesized},
            as_node="tools",
        )
        logger.info("Repaired %d dangling tool_call(s) on session=%s", len(synthesized), session_id)
        return len(synthesized)

    # ---------- 历史消息与透明事件回放 ----------

    async def get_messages(self, session_id: str) -> list[ChatMessageDTO]:
        await self.get_session(session_id)
        # 优先从独立全量消息表读取，即使工作记忆 Checkpoint 已执行 RemoveMessage 裁剪，前端历史仍 100% 完整
        if self._message_store is not None:
            stored = await self._message_store.list_by_session(session_id)
            if stored:
                return stored

        snapshot = await self._graph.aget_state({"configurable": {"thread_id": session_id}})
        raw_messages: list[BaseMessage] = []
        if snapshot is not None and getattr(snapshot, "values", None):
            raw_messages = snapshot.values.get("messages", []) or []

        result: list[ChatMessageDTO] = []
        for msg in raw_messages:
            dto = _lc_message_to_dto(msg)
            if dto is not None:
                result.append(dto)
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

    async def chat(
        self,
        session_id: str,
        content: str,
        *,
        execution_mode: Literal["auto", "direct", "dag"] = "auto",
    ) -> ChatResponse:
        session = await self.get_session(session_id)
        run_id = f"run_{uuid4().hex[:12]}"
        recorder = RunEventRecorder(
            session_id=session_id,
            run_id=run_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )

        # 显式 dag 模式：直通 Planner + 动态 DAG 并发执行 + 主管家统一人格汇总
        if execution_mode == "dag" and self._dag_orchestrator is not None:
            reply, dag_run_id, pending_approvals = await self._execute_direct_dag(
                session=session,
                content=content,
                run_id=run_id,
                recorder=recorder,
                memory_scope=session.memory_scope,
            )
            return ChatResponse(
                session_id=session_id,
                run_id=run_id,
                reply=reply,
                dag_run_id=dag_run_id,
                pending_approvals=pending_approvals,
                events=recorder.events,
            )

        turn_context: dict[str, Any] = {}
        dag_run_ids: list[str] = []
        configurable: dict[str, Any] = {
            "thread_id": session_id,
            "display_session_id": session_id,
            "run_id": run_id,
            "persona": session.persona,
            "recorder": recorder,
            "pinned_tools": set(),
            "execution_mode": execution_mode,
            "memory_scope": session.memory_scope,
            "turn_context": turn_context,
            "dag_run_ids": dag_run_ids,
            "workspace_path": session.workspace_path,
        }
        max_steps = self._settings.agent_max_steps if self._settings else 16
        config = {"configurable": configurable, "recursion_limit": max(40, max_steps * 2 + 8)}

        before_ids = await self._snapshot_message_ids(session_id)
        final_state = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=content)]},
            config=config,
        )

        reply = self._extract_last_ai_reply(final_state.get("messages", []))
        new_dtos = await self._persist_turn_messages(
            session_id=session_id,
            run_id=run_id,
            before_ids=before_ids,
            after_messages=final_state.get("messages", []),
        )
        await self._auto_touch_session(session, content)
        self._schedule_post_turn_maintenance(
            session_id=session_id,
            run_id=run_id,
            new_messages=new_dtos,
            memory_scope=session.memory_scope,
        )

        resolved_dag_id = turn_context.get("dag_run_id") or (dag_run_ids[-1] if dag_run_ids else None)
        pending_approvals = list(dict.fromkeys(turn_context.get("pending_approvals") or []))
        return ChatResponse(
            session_id=session_id,
            run_id=run_id,
            reply=reply,
            dag_run_id=resolved_dag_id,
            pending_approvals=pending_approvals,
            events=recorder.events,
        )

    # ---------- 主动定时任务独立隔离执行入口（独立 thread_id + 归档至专属任务会话） ----------

    async def run_scheduled_task(
        self,
        *,
        task_id: str,
        task_name: str,
        display_session_id: str,
        prompt: str,
        persona: str = "default",
        execution_mode: Literal["auto", "direct", "dag"] = "auto",
        memory_scope: str = "global",
    ) -> ChatResponse:
        """由 HeartbeatScheduler 调用：使用独立隔离执行 thread_id 推理，结果与事件归档至绑定展示会话。"""
        session = await self.get_session(display_session_id)
        run_id = f"trun_{uuid4().hex[:12]}"
        exec_thread_id = f"taskrun_{task_id}_{run_id}"
        recorder = RunEventRecorder(
            session_id=display_session_id,
            run_id=run_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )

        if execution_mode == "dag" and self._dag_orchestrator is not None:
            reply, dag_run_id, pending_approvals = await self._execute_direct_dag(
                session=session,
                content=prompt,
                run_id=run_id,
                recorder=recorder,
                memory_scope=memory_scope,
                sync_checkpoint=False,
            )
            return ChatResponse(
                session_id=display_session_id,
                run_id=run_id,
                reply=reply,
                dag_run_id=dag_run_id,
                pending_approvals=pending_approvals,
                events=recorder.events,
            )

        turn_context: dict[str, Any] = {}
        dag_run_ids: list[str] = []
        configurable: dict[str, Any] = {
            "thread_id": exec_thread_id,
            "display_session_id": display_session_id,
            "run_id": run_id,
            "persona": persona or session.persona,
            "recorder": recorder,
            "pinned_tools": set(),
            "execution_mode": execution_mode,
            "memory_scope": memory_scope,
            "turn_context": turn_context,
            "dag_run_ids": dag_run_ids,
        }
        max_steps = self._settings.agent_max_steps if self._settings else 16
        final_state = await self._graph.ainvoke(
            {"messages": [HumanMessage(content=f"[定时任务：{task_name}]\n{prompt}")]},
            config={"configurable": configurable, "recursion_limit": max(40, max_steps * 2 + 8)},
        )
        reply = self._extract_last_ai_reply(final_state.get("messages", []))
        if self._message_store is not None:
            await self._message_store.append_many(
                display_session_id,
                [
                    ChatMessageDTO(role="human", content=f"[定时触发：{task_name}] {prompt}", run_id=run_id),
                    ChatMessageDTO(role="ai", content=reply, run_id=run_id),
                ],
                run_id=run_id,
            )
        await self._session_store.touch(display_session_id)
        resolved_dag_id = turn_context.get("dag_run_id") or (dag_run_ids[-1] if dag_run_ids else None)
        pending_approvals = list(dict.fromkeys(turn_context.get("pending_approvals") or []))
        return ChatResponse(
            session_id=display_session_id,
            run_id=run_id,
            reply=reply,
            dag_run_id=resolved_dag_id,
            pending_approvals=pending_approvals,
            events=recorder.events,
        )

    # ---------- 流式对话（WebSocket 打字机输出 + 同步透明事件广播） ----------

    async def stream_chat(
        self,
        session_id: str,
        content: str,
        *,
        execution_mode: Literal["auto", "direct", "dag"] = "auto",
        run_id: Optional[str] = None,
        steer_notes: Optional[list[str]] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        session = await self.get_session(session_id)
        resolved_run_id = run_id or f"run_{uuid4().hex[:12]}"
        recorder = RunEventRecorder(
            session_id=session_id,
            run_id=resolved_run_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )

        if execution_mode == "dag" and self._dag_orchestrator is not None:
            reply, dag_run_id, pending_approvals = await self._execute_direct_dag(
                session=session,
                content=content,
                run_id=resolved_run_id,
                recorder=recorder,
                memory_scope=session.memory_scope,
                steer_notes=steer_notes,
            )
            if reply:
                yield {"type": "token", "run_id": resolved_run_id, "delta": reply}
            done_f: dict[str, Any] = {
                "type": "done",
                "run_id": resolved_run_id,
                "reply": reply,
                "dag_run_id": dag_run_id,
            }
            if pending_approvals:
                done_f["pending_approvals"] = pending_approvals
            yield done_f
            return

        turn_context: dict[str, Any] = {}
        if steer_notes is not None:
            turn_context["steer_notes"] = steer_notes
        dag_run_ids: list[str] = []
        configurable: dict[str, Any] = {
            "thread_id": session_id,
            "display_session_id": session_id,
            "run_id": resolved_run_id,
            "persona": session.persona,
            "recorder": recorder,
            "pinned_tools": set(),
            "execution_mode": execution_mode,
            "memory_scope": session.memory_scope,
            "turn_context": turn_context,
            "dag_run_ids": dag_run_ids,
            "workspace_path": session.workspace_path,
        }
        max_steps = self._settings.agent_max_steps if self._settings else 16
        config = {"configurable": configurable, "recursion_limit": max(40, max_steps * 2 + 8)}

        before_ids = await self._snapshot_message_ids(session_id)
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
                        yield {"type": "token", "run_id": resolved_run_id, "delta": delta}
            elif mode == "updates" and isinstance(chunk, dict):
                agent_update = chunk.get("agent")
                if isinstance(agent_update, dict):
                    msgs = agent_update.get("messages", [])
                    candidate = self._extract_last_ai_reply(msgs)
                    if candidate:
                        last_full_reply = candidate

        final_reply = "".join(streamed_chunks) or last_full_reply
        if not streamed_chunks and final_reply:
            yield {"type": "token", "run_id": resolved_run_id, "delta": final_reply}

        snapshot = await self._graph.aget_state({"configurable": {"thread_id": session_id}})
        after_messages = (
            list(snapshot.values.get("messages", []) or [])
            if (snapshot is not None and getattr(snapshot, "values", None))
            else []
        )
        new_dtos = await self._persist_turn_messages(
            session_id=session_id,
            run_id=resolved_run_id,
            before_ids=before_ids,
            after_messages=after_messages,
        )
        await self._auto_touch_session(session, content)
        self._schedule_post_turn_maintenance(
            session_id=session_id,
            run_id=resolved_run_id,
            new_messages=new_dtos,
            memory_scope=session.memory_scope,
        )
        done_frame: dict[str, Any] = {"type": "done", "run_id": resolved_run_id, "reply": final_reply}
        resolved_dag_id = turn_context.get("dag_run_id") or (dag_run_ids[-1] if dag_run_ids else None)
        if resolved_dag_id:
            done_frame["dag_run_id"] = resolved_dag_id
        pending_approvals = list(dict.fromkeys(turn_context.get("pending_approvals") or []))
        if pending_approvals:
            done_frame["pending_approvals"] = pending_approvals
        yield done_frame

    async def resume_dag_run(
        self,
        *,
        session_id: str,
        run_id: str,
        dag_run_id: str,
        original_prompt: str,
        steer_notes: Optional[list[str]] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """从中断的持久化 DAG 断点恢复执行，复用全部已完成节点并由主管家汇总最终回复。"""
        session = await self.get_session(session_id)
        if self._dag_orchestrator is None:
            raise ValueError("当前未启用动态 DAG 编排器，无法从 DAG 断点恢复")

        recorder = RunEventRecorder(
            session_id=session_id,
            run_id=run_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )
        record = await self._dag_orchestrator.resume_interrupted_dag(
            dag_run_id=dag_run_id,
            recorder=recorder,
            steer_notes=steer_notes,
            memory_scope=session.memory_scope,
            workspace_path=session.workspace_path,
        )
        if record is None:
            raise ValueError(f"未找到可恢复的 DAG 运行记录：{dag_run_id}")

        pending_approvals = [
            n.pending_approval_id for n in record.nodes.values() if n.pending_approval_id
        ]
        reply = record.final_summary
        if self._llm_resolver is not None:
            sys_text = (
                self._prompt_builder.build_system_prompt(persona_name=session.persona)
                if self._prompt_builder is not None
                else "你是 Lucid，请以清晰、克制的管家风格汇总以下断点续跑完成后的多 Agent 执行结论。"
            )
            steer_extra = ""
            if steer_notes:
                steer_extra = "\n\n用户中途补充指令：\n" + "\n".join(f"- {s}" for s in steer_notes if s.strip())
            agg_msgs: list[BaseMessage] = [
                SystemMessage(content=sys_text),
                HumanMessage(
                    content=(
                        f"用户原始请求：{original_prompt}{steer_extra}\n\n"
                        f"以下为从断点恢复并执行完毕的动态 DAG 黑板汇总结果，请整合成清晰的最终回复：\n\n"
                        f"{record.final_summary}"
                    )
                ),
            ]
            t0 = time.perf_counter()
            resp = await self._llm_resolver().ainvoke(agg_msgs)
            dur_ms = int((time.perf_counter() - t0) * 1000)
            candidate = _extract_text(resp.content).strip() if isinstance(resp, AIMessage) else _extract_text(resp).strip()
            if candidate:
                reply = candidate
            agg_model = self._settings.llm_model if self._settings else "unknown"
            agg_usage = extract_llm_usage(
                resp,
                model_name=agg_model,
                duration_ms=dur_ms,
                fallback_input_tokens=estimate_messages_tokens(agg_msgs),
                fallback_output_tokens=estimate_text_tokens(reply),
            )
            await recorder.emit(
                event_type=EventType.AI_MESSAGE,
                summary=f"生成断点续跑汇总回复（{len(reply)} 字）",
                duration_ms=dur_ms,
                payload={
                    "content": reply,
                    "dag_run_id": record.dag_run_id,
                    "usage": agg_usage.to_payload(),
                    "run_usage": {
                        "llm_calls": 1,
                        "input_tokens": agg_usage.input_tokens,
                        "output_tokens": agg_usage.output_tokens,
                        "total_tokens": agg_usage.total_tokens,
                        "cached_tokens": agg_usage.cached_tokens,
                        "has_real_usage": not agg_usage.is_estimated,
                        **(
                            {"estimated_cost_usd": agg_usage.estimated_cost_usd}
                            if agg_usage.estimated_cost_usd is not None
                            else {}
                        ),
                    },
                },
            )

        if reply:
            yield {"type": "token", "run_id": run_id, "delta": reply}

        # B8: 补齐崩溃前尚未落盘的用户提问，并同步 Checkpoint 与后置维护，保证续跑上下文一致
        new_dtos: list[ChatMessageDTO] = []
        if self._message_store is not None:
            existing_msgs = await self._message_store.list_by_session(session.session_id)
            has_human_for_run = any(m.role == "human" and m.run_id == run_id for m in existing_msgs)
            if not has_human_for_run and original_prompt.strip():
                new_dtos.append(ChatMessageDTO(role="human", content=original_prompt, run_id=run_id))
            new_dtos.append(ChatMessageDTO(role="ai", content=reply, run_id=run_id))
            await self._message_store.append_many(session.session_id, new_dtos, run_id=run_id)
        if hasattr(self._graph, "aupdate_state"):
            try:
                await self._graph.aupdate_state(
                    {"configurable": {"thread_id": session.session_id}},
                    {"messages": [HumanMessage(content=original_prompt), AIMessage(content=reply)]},
                    as_node="agent",
                )
            except Exception:
                logger.debug("跳过断点续跑 DAG 的 Checkpoint 状态同步", exc_info=True)
        await self._auto_touch_session(session, original_prompt)
        self._schedule_post_turn_maintenance(
            session_id=session.session_id,
            run_id=run_id,
            new_messages=new_dtos,
            memory_scope=session.memory_scope,
        )
        done_frame: dict[str, Any] = {
            "type": "done",
            "run_id": run_id,
            "reply": reply,
            "dag_run_id": record.dag_run_id,
        }
        if pending_approvals:
            done_frame["pending_approvals"] = pending_approvals
        yield done_frame

    async def _execute_direct_dag(
        self,
        *,
        session: SessionInfo,
        content: str,
        run_id: str,
        recorder: RunEventRecorder,
        memory_scope: Optional[str] = None,
        sync_checkpoint: bool = True,
        steer_notes: Optional[list[str]] = None,
    ) -> tuple[str, str, list[str]]:
        """显式 execution_mode='dag' 直通路径：前置召回 → 动态 DAG 执行 → 主管家 Aggregator 汇总。"""
        assert self._dag_orchestrator is not None
        effective_scope = memory_scope or session.memory_scope
        recalled_block = ""
        if self._memory_service is not None:
            t_rec = time.perf_counter()
            bundle = await self._memory_service.recall_for_turn(content, scope=effective_scope)
            rec_ms = int((time.perf_counter() - t_rec) * 1000)
            recalled_block = bundle.prompt_block
            if bundle.recall_items or bundle.conflict_warnings:
                await recorder.emit(
                    event_type=EventType.MEMORY_RECALL,
                    summary=f"召回 {len(bundle.recall_items)} 条长期记忆",
                    duration_ms=rec_ms,
                    payload={
                        "retrieval_mode": bundle.retrieval_mode,
                        "count": len(bundle.recall_items),
                        "items": [i.model_dump(mode="json") for i in bundle.recall_items],
                        "conflict_warnings": bundle.conflict_warnings,
                    },
                )

        record = await self._dag_orchestrator.plan_and_execute(
            goal=content,
            session_id=session.session_id,
            run_id=run_id,
            recorder=recorder,
            recalled_memory=recalled_block,
            memory_scope=effective_scope,
            steer_notes=steer_notes,
            workspace_path=session.workspace_path,
        )
        pending_approvals = [
            n.pending_approval_id for n in record.nodes.values() if n.pending_approval_id
        ]

        # 主管家 Aggregator 统一人格汇总
        reply = record.final_summary
        if self._llm_resolver is not None:
            sys_text = (
                self._prompt_builder.build_system_prompt(
                    persona_name=session.persona,
                    recalled_memory=recalled_block,
                )
                if self._prompt_builder is not None
                else "你是 Lucid，请以清晰、克制的管家风格汇总以下多 Agent 执行结论。"
            )
            steer_extra = ""
            if steer_notes:
                cleaned_steers = [s.strip() for s in steer_notes if s and s.strip()]
                if cleaned_steers:
                    steer_extra = "\n\n【用户在运行中途追加的补充/纠偏指令（务必优先遵守）】\n" + "\n".join(
                        f"- {s}" for s in cleaned_steers
                    )
            agg_msgs: list[BaseMessage] = [
                SystemMessage(content=sys_text),
                HumanMessage(
                    content=(
                        f"用户原始请求：{content}{steer_extra}\n\n"
                        f"以下是动态 DAG 多 Agent 并发执行得到的黑板汇总报告，请为用户整合成最终清晰回复"
                        f"（若有节点处于 waiting_approval，请醒目告知审批 ID 与待确认事项）：\n\n"
                        f"{record.final_summary}"
                    )
                ),
            ]
            model_name = self._settings.llm_model if self._settings else "unknown"
            await recorder.emit(
                event_type=EventType.LLM_INPUT,
                summary=f"主管家汇总 DAG 结论（模型 {model_name}）",
                payload={
                    "model": model_name,
                    "phase": "dag_aggregator",
                    "dag_run_id": record.dag_run_id,
                    "estimated_tokens": estimate_messages_tokens(agg_msgs),
                },
            )
            t0 = time.perf_counter()
            resp = await self._llm_resolver().ainvoke(agg_msgs)
            dur_ms = int((time.perf_counter() - t0) * 1000)
            candidate = _extract_text(resp.content).strip() if isinstance(resp, AIMessage) else _extract_text(resp).strip()
            if candidate:
                reply = candidate
            agg_usage = extract_llm_usage(
                resp,
                model_name=model_name,
                duration_ms=dur_ms,
                fallback_input_tokens=estimate_messages_tokens(agg_msgs),
                fallback_output_tokens=estimate_text_tokens(reply),
            )
            await recorder.emit(
                event_type=EventType.AI_MESSAGE,
                summary=f"生成 DAG 汇总回复（{len(reply)} 字）",
                duration_ms=dur_ms,
                payload={
                    "content": reply,
                    "dag_run_id": record.dag_run_id,
                    "usage": agg_usage.to_payload(),
                    "run_usage": {
                        "llm_calls": 1,
                        "input_tokens": agg_usage.input_tokens,
                        "output_tokens": agg_usage.output_tokens,
                        "total_tokens": agg_usage.total_tokens,
                        "cached_tokens": agg_usage.cached_tokens,
                        "has_real_usage": not agg_usage.is_estimated,
                        **(
                            {"estimated_cost_usd": agg_usage.estimated_cost_usd}
                            if agg_usage.estimated_cost_usd is not None
                            else {}
                        ),
                    },
                },
            )

        new_dtos = [
            ChatMessageDTO(role="human", content=content, run_id=run_id),
            ChatMessageDTO(role="ai", content=reply, run_id=run_id),
        ]
        if self._message_store is not None:
            await self._message_store.append_many(session.session_id, new_dtos, run_id=run_id)
        if sync_checkpoint and hasattr(self._graph, "aupdate_state"):
            try:
                await self._graph.aupdate_state(
                    {"configurable": {"thread_id": session.session_id}},
                    {"messages": [HumanMessage(content=content), AIMessage(content=reply)]},
                    as_node="agent",
                )
            except Exception:
                logger.debug("跳过直通 DAG 的 Checkpoint 状态同步", exc_info=True)

        await self._auto_touch_session(session, content)
        if sync_checkpoint:
            self._schedule_post_turn_maintenance(
                session_id=session.session_id,
                run_id=run_id,
                new_messages=new_dtos,
                memory_scope=effective_scope,
            )
        return reply, record.dag_run_id, pending_approvals

    # ---------- L2 软阈值异步维护与优雅停机 ----------

    async def drain_background_tasks(self, *, timeout: float = 5.0) -> None:
        """等待所有正在进行的 L2 后台压缩/记忆提炼任务结束（用于测试确定性验证与优雅停机）。"""
        if not self._bg_tasks:
            return
        pending = list(self._bg_tasks)
        done, still_pending = await asyncio.wait(pending, timeout=timeout)
        for task in still_pending:
            task.cancel()
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)

    def _schedule_post_turn_maintenance(
        self,
        *,
        session_id: str,
        run_id: str,
        new_messages: list[ChatMessageDTO],
        memory_scope: str = "global",
    ) -> None:
        if self._memory_service is None:
            return
        auto_consolidate = self._settings.memory_auto_consolidate if self._settings else True
        if not auto_consolidate:
            return

        task = asyncio.create_task(
            self._run_post_turn_maintenance(
                session_id=session_id,
                run_id=run_id,
                new_messages=new_messages,
                memory_scope=memory_scope,
            )
        )
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _run_post_turn_maintenance(
        self,
        *,
        session_id: str,
        run_id: str,
        new_messages: list[ChatMessageDTO],
        memory_scope: str = "global",
    ) -> None:
        assert self._memory_service is not None
        try:
            # 1. L2 软阈值异步摘要压缩（避免在下一轮用户输入时同步阻塞）
            await self._try_soft_async_compress(session_id=session_id, parent_run_id=run_id)

            # 2. 后台长期记忆提炼与冲突消解（按会话所属项目或全局作用域精准入库）
            if new_messages:
                report = await self._memory_service.consolidate_messages(
                    session_id=session_id,
                    messages=new_messages,
                    scope=memory_scope or "global",
                    run_id=run_id,
                )
                changed = (
                    report.facts_added
                    + report.facts_updated
                    + report.facts_conflicted
                    + report.episodes_created
                    + report.episodes_merged
                )
                if changed > 0:
                    bg_recorder = RunEventRecorder(
                        session_id=session_id,
                        run_id=f"mem_{uuid4().hex[:10]}",
                        parent_run_id=run_id,
                        event_bus=self._event_bus,
                        audit_store=self._audit_store,
                    )
                    await bg_recorder.emit(
                        event_type=EventType.SYSTEM_ACTION,
                        summary=(
                            f"后台提炼记忆完成：新增事实 {report.facts_added}、更新 {report.facts_updated}、"
                            f"冲突待审 {report.facts_conflicted}、情景记忆 {report.episodes_created + report.episodes_merged}"
                        ),
                        payload={"action": "memory_consolidate", **report.model_dump(mode="json")},
                    )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("L2 后台记忆维护异常 session_id=%s", session_id)

    async def _try_soft_async_compress(self, *, session_id: str, parent_run_id: str) -> None:
        if self._memory_service is None or not hasattr(self._graph, "aupdate_state"):
            return
        soft_turns = self._settings.context_soft_trigger_turns if self._settings else 12
        keep_turns = self._settings.context_keep_turns if self._settings else 8
        budget = self._settings.context_budget_tokens if self._settings else 16000
        soft_ratio = self._settings.context_soft_token_ratio if self._settings else 0.70
        soft_tokens = int(budget * soft_ratio)

        snapshot = await self._graph.aget_state({"configurable": {"thread_id": session_id}})
        if snapshot is None or not getattr(snapshot, "values", None):
            return
        raw_messages: list[BaseMessage] = list(snapshot.values.get("messages", []) or [])
        turns = split_into_turns(raw_messages)
        folded_view, _, _ = fold_old_tool_messages(raw_messages)
        est_tokens = estimate_messages_tokens(folded_view)

        if len(turns) < soft_turns and est_tokens <= soft_tokens:
            return

        _, discarded = trim_context_messages(
            raw_messages,
            trigger_turns=soft_turns,
            keep_turns=keep_turns,
            max_tokens=soft_tokens,
        )
        if not discarded:
            return

        raw_struct = snapshot.values.get("summary_struct")
        existing_struct = (
            StructuredSummary.model_validate(raw_struct)
            if isinstance(raw_struct, dict) and raw_struct
            else StructuredSummary(goal=str(snapshot.values.get("summary") or "")[:200])
        )
        discarded_turns = len(split_into_turns(discarded))
        new_struct = await self._memory_service.consolidator.update_structured_summary(
            existing=existing_struct,
            discarded_messages=discarded,
            newly_covered_turns=discarded_turns,
        )
        remove_cmds = [RemoveMessage(id=m.id) for m in discarded if getattr(m, "id", None)]
        updates: dict[str, Any] = {
            "summary_struct": new_struct.model_dump(mode="json"),
            "summary": new_struct.render_prompt(),
        }
        if remove_cmds:
            updates["messages"] = remove_cmds

        await self._graph.aupdate_state(
            {"configurable": {"thread_id": session_id}},
            updates,
            as_node="agent",
        )
        bg_recorder = RunEventRecorder(
            session_id=session_id,
            run_id=f"cmp_{uuid4().hex[:10]}",
            parent_run_id=parent_run_id,
            event_bus=self._event_bus,
            audit_store=self._audit_store,
        )
        await bg_recorder.emit(
            event_type=EventType.SYSTEM_ACTION,
            summary=f"L2 软阈值异步摘要完成，归档 {len(discarded)} 条旧消息（已覆盖至第 {new_struct.covered_until_turn} 轮）",
            payload={
                "action": "context_soft_compress",
                "discarded_count": len(discarded),
                "discarded_turns": discarded_turns,
                "covered_until_turn": new_struct.covered_until_turn,
            },
        )

    # ---------- 辅助方法 ----------

    async def _snapshot_message_ids(self, session_id: str) -> set[str]:
        if self._message_store is None:
            return set()
        snapshot = await self._graph.aget_state({"configurable": {"thread_id": session_id}})
        if snapshot is None or not getattr(snapshot, "values", None):
            return set()
        msgs = snapshot.values.get("messages", []) or []
        return {str(m.id) for m in msgs if getattr(m, "id", None)}

    async def _persist_turn_messages(
        self,
        *,
        session_id: str,
        run_id: str,
        before_ids: set[str],
        after_messages: list[BaseMessage],
    ) -> list[ChatMessageDTO]:
        new_dtos: list[ChatMessageDTO] = []
        for msg in after_messages:
            mid = getattr(msg, "id", None)
            if mid is not None and str(mid) in before_ids:
                continue
            dto = _lc_message_to_dto(msg, run_id=run_id)
            if dto is not None:
                new_dtos.append(dto)
        if self._message_store is not None and new_dtos:
            await self._message_store.append_many(session_id, new_dtos, run_id=run_id)
        return new_dtos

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
