"""Pytest 共享夹具：提供隔离的临时工作区、内存态 RuntimeDependencies 与可流式替身大模型。"""

import asyncio
from pathlib import Path
import sys
from typing import Any, AsyncIterator, Iterator, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import MemorySaver
import pytest

from lucid.config import AppSettings
from lucid.main import RuntimeDependencies, create_app
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.service import InMemorySessionStore

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


class FakeDbManager:
    """单元测试用数据库探针替身。"""

    async def ping(self) -> bool:
        return True


class FakeToolChatModel(BaseChatModel):
    """确定性替身大模型：支持工具调用循环与逐段流式输出，无需外部 API Key。"""

    @property
    def _llm_type(self) -> str:
        return "fake-lucid-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolChatModel":
        return self

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=f"已根据工具确认：{last.content}")
        if isinstance(last, HumanMessage):
            text = str(last.content)
            if "计算" in text:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_calc_1",
                            "name": "calculator",
                            "args": {"expression": "(12 + 8) * 3"},
                        }
                    ],
                )
            if "几点" in text or "时间" in text:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_time_1",
                            "name": "get_current_time",
                            "args": {},
                        }
                    ],
                )
            if "记住" in text:
                return AIMessage(content=f"好的，我记下了：{text}")
            # 多轮上下文回显验证：检查历史消息是否保留
            human_history = [str(m.content) for m in messages if isinstance(m, HumanMessage)]
            if "刚才我说" in text and len(human_history) >= 2:
                return AIMessage(content=f"你上一轮说的是：{human_history[-2]}")
            return AIMessage(content=f"Lucid 收到：{text}")
        return AIMessage(content="Lucid 已就绪。")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        ai_msg = self._decide(messages)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        ai_msg = self._decide(messages)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        ai_msg = self._decide(messages)
        if ai_msg.tool_calls:
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": tc["name"],
                            "args": str(tc["args"]),
                            "id": tc["id"],
                            "index": idx,
                        }
                        for idx, tc in enumerate(ai_msg.tool_calls)
                    ],
                )
            )
            yield chunk
            return
        text = str(ai_msg.content)
        mid = max(1, len(text) // 2)
        for part in (text[:mid], text[mid:]):
            if not part:
                continue
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=part))
            if run_manager is not None:
                await run_manager.on_llm_new_token(part, chunk=chunk)
            yield chunk


@pytest.fixture()
def test_settings(tmp_path: Path) -> AppSettings:
    """每个测试使用独立临时 workspace，避免污染本地数据目录。"""
    return AppSettings(
        _env_file=None,
        env="test",
        workspace_dir=tmp_path / "workspace",
        log_level="WARNING",
        llm_model="fake-gpt",
    )


@pytest.fixture()
def fake_deps() -> RuntimeDependencies:
    """内存态完整依赖注入容器（零外部 DB / LLM / 子进程依赖，保证常规单测毫秒级完成）。"""
    fake_llm = FakeToolChatModel()
    return RuntimeDependencies(
        db_manager=FakeDbManager(),
        checkpointer=MemorySaver(),
        session_store=InMemorySessionStore(),
        audit_store=InMemoryAuditStore(),
        event_bus=EventBus(),
        llm_resolver=lambda: fake_llm,
        enable_mcp=False,
        enable_skills=False,
    )


@pytest.fixture()
def client(test_settings: AppSettings, fake_deps: RuntimeDependencies) -> Iterator[TestClient]:
    """带完整 FastAPI lifespan 的测试客户端。"""
    app = create_app(settings=test_settings, deps=fake_deps)
    with TestClient(app) as test_client:
        yield test_client
