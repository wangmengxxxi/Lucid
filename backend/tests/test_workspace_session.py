"""Phase 6B 会话绑定本地工作区（类 Codex / Antigravity 选目录对话、沙盒读搜与 HITL 写入）端到端测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver

from lucid.config import AppSettings
from lucid.core import InMemoryApprovalStore
from lucid.main import RuntimeDependencies, create_app
from lucid.memory import InMemoryMessageStore
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.scheduler import InMemoryNotifier
from lucid.service import InMemorySessionStore


def test_session_workspace_crud_tree_preview_and_security(tmp_path: Path) -> None:
    project_dir = tmp_path / "demo_repo"
    (project_dir / "src").mkdir(parents=True)
    (project_dir / ".git").mkdir()
    (project_dir / "src" / "app.py").write_text("def greet():\n    return 'hello lucid'\n", encoding="utf-8")
    (project_dir / ".env").write_text("SECRET_KEY=super-secret\n", encoding="utf-8")
    (project_dir / ".env.example").write_text("SECRET_KEY=\n", encoding="utf-8")
    (project_dir / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("top secret outside", encoding="utf-8")

    app = create_app(
        settings=AppSettings(_env_file=None, env="test", workspace_dir=tmp_path / "lucid_ws"),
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
        # 1. 无效目录返回 400
        bad = client.post("/api/sessions", json={"workspace_path": str(tmp_path / "nonexistent")})
        assert bad.status_code == 400

        # 2. 携带 workspace_path 新建会话：保留「新对话」便于同文件夹多会话按首句自动命名，同时派生稳定项目记忆作用域
        created = client.post("/api/sessions", json={"workspace_path": str(project_dir)})
        assert created.status_code == 200
        sess = created.json()["data"]
        sid = sess["session_id"]
        assert sess["title"] == "新对话"
        assert Path(sess["workspace_path"]).resolve() == project_dir.resolve()
        assert sess["memory_scope"].startswith("project:demo_repo_")

        # 同一项目文件夹可继续添加第二个独立会话，共享相同 memory_scope
        created2 = client.post("/api/sessions", json={"workspace_path": str(project_dir)})
        assert created2.status_code == 200
        sess2 = created2.json()["data"]
        assert sess2["session_id"] != sid
        assert sess2["memory_scope"] == sess["memory_scope"]

        # 3. 目录树自动跳过 .git，包含 src 与 .env.example
        tree = client.get(f"/api/sessions/{sid}/workspace/files").json()["data"]
        names = [e["name"] for e in tree["entries"]]
        assert "src" in names
        assert ".env.example" in names
        assert ".git" not in names

        # 4. 正常读取源码文件 & 模板文件
        preview = client.get(
            f"/api/sessions/{sid}/workspace/file", params={"path": "src/app.py"}
        )
        assert preview.status_code == 200
        assert "hello lucid" in preview.json()["data"]["content"]

        ex_preview = client.get(
            f"/api/sessions/{sid}/workspace/file", params={"path": ".env.example"}
        )
        assert ex_preview.status_code == 200

        # 5. 安全拦截：禁止读取 .env 与路径穿越读取工作区外文件
        assert (
            client.get(f"/api/sessions/{sid}/workspace/file", params={"path": ".env"}).status_code
            == 403
        )
        assert (
            client.get(
                f"/api/sessions/{sid}/workspace/file", params={"path": "../outside.txt"}
            ).status_code
            == 403
        )

        # 6. 解绑工作区后不再允许访问文件树，记忆作用域回落为 global
        unbound = client.patch(f"/api/sessions/{sid}/workspace", json={"workspace_path": None})
        assert unbound.status_code == 200
        assert unbound.json()["data"]["workspace_path"] is None
        assert unbound.json()["data"]["memory_scope"] == "global"
        assert client.get(f"/api/sessions/{sid}/workspace/files").status_code == 400


def test_agent_reads_searches_and_hitl_writes_mounted_workspace(tmp_path: Path) -> None:
    repo = tmp_path / "my_project"
    repo.mkdir()
    (repo / "main.py").write_text("VALUE = 42\nprint('lucid_marker_token')\n", encoding="utf-8")

    observed_tool_names_per_call: list[list[str]] = []

    class _WorkspaceAgentLLM(BaseChatModel):
        bound_names: list[str] = []

        @property
        def _llm_type(self) -> str:
            return "workspace-agent-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_WorkspaceAgentLLM":
            names = [getattr(t, "name", "") for t in (tools or [])]
            return _WorkspaceAgentLLM(bound_names=names)

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            observed_tool_names_per_call.append(list(self.bound_names))
            sys_text = str(messages[0].content) if messages and isinstance(messages[0], SystemMessage) else ""
            last_msg = messages[-1]

            if "普通闲聊" in str(last_msg.content):
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="你好！"))])

            if "读取并修改项目" in str(last_msg.content) and not isinstance(last_msg, ToolMessage):
                assert "my_project" in sys_text
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {"id": "tc_ls", "name": "list_workspace_files", "args": {}},
                                    {"id": "tc_grep", "name": "search_workspace_text", "args": {"query": "lucid_marker_token"}},
                                    {"id": "tc_read", "name": "read_workspace_file", "args": {"path": "main.py"}},
                                    {
                                        "id": "tc_write",
                                        "name": "write_workspace_file",
                                        "args": {"path": "NOTES.md", "content": "# 项目笔记\n已核验 main.py\n"},
                                    },
                                ],
                            )
                        )
                    ]
                )

            if isinstance(last_msg, ToolMessage):
                tool_texts = "\n".join(str(m.content) for m in messages if isinstance(m, ToolMessage))
                assert "lucid_marker_token" in tool_texts
                assert "VALUE = 42" in tool_texts
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(content="已完成只读分析，新建 NOTES.md 已提交审批。")
                        )
                    ]
                )

            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="完成"))])

    app = create_app(
        settings=AppSettings(
            _env_file=None,
            env="test",
            workspace_dir=tmp_path / "lucid_ws",
            memory_auto_consolidate=False,
        ),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            message_store=InMemoryMessageStore(),
            approval_store=InMemoryApprovalStore(),
            notifier=InMemoryNotifier(),
            event_bus=EventBus(),
            llm_resolver=lambda: _WorkspaceAgentLLM(),
            enable_mcp=False,
            enable_skills=False,
            enable_dag=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        # 1. 普通无工作区会话：不注入 4 个工作区工具，避免挤占工具预算
        plain_sid = client.post("/api/sessions", json={"title": "普通对话"}).json()["data"]["session_id"]
        client.post(f"/api/sessions/{plain_sid}/chat", json={"content": "普通闲聊"})
        assert "read_workspace_file" not in observed_tool_names_per_call[-1]

        # 2. 挂载本地目录的会话：自动注入 4 个工作区工具；读/搜自动放行，写入被 HITL 拦截审批
        ws_sid = client.post("/api/sessions", json={"workspace_path": str(repo)}).json()["data"]["session_id"]
        chat = client.post(f"/api/sessions/{ws_sid}/chat", json={"content": "读取并修改项目"}).json()["data"]
        assert "read_workspace_file" in observed_tool_names_per_call[-1]
        assert not (repo / "NOTES.md").exists()  # 审批前绝不落盘
        assert len(chat["pending_approvals"]) == 1

        # 3. 人工批准写入后，精准写入该会话绑定的工作区目录
        apr_id = chat["pending_approvals"][0]
        resolved = client.post(f"/api/approvals/{apr_id}/resolve", json={"decision": "approve"})
        assert resolved.status_code == 200
        assert resolved.json()["data"]["executed"] is True
        assert (repo / "NOTES.md").is_file()
        assert "已核验 main.py" in (repo / "NOTES.md").read_text(encoding="utf-8")


def test_project_memory_isolation_and_global_fusion(tmp_path: Path) -> None:
    """验证以文件夹为项目的跨会话项目记忆复用、与 global 融合以及跨项目/普通对话严格隔离。"""
    repo_a = tmp_path / "alpha_proj"
    repo_b = tmp_path / "beta_proj"
    repo_a.mkdir()
    repo_b.mkdir()

    seen_system_prompts: list[str] = []

    class _MemoryEchoLLM(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "project-memory-echo"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_MemoryEchoLLM":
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
            seen_system_prompts.append(sys_text)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="收到"))])

    app = create_app(
        settings=AppSettings(
            _env_file=None,
            env="test",
            workspace_dir=tmp_path / "lucid_ws",
            memory_auto_consolidate=False,
        ),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            message_store=InMemoryMessageStore(),
            event_bus=EventBus(),
            llm_resolver=lambda: _MemoryEchoLLM(),
            enable_mcp=False,
            enable_skills=False,
            enable_dag=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        sess_a1 = client.post("/api/sessions", json={"workspace_path": str(repo_a)}).json()["data"]
        sess_a2 = client.post("/api/sessions", json={"workspace_path": str(repo_a)}).json()["data"]
        sess_b1 = client.post("/api/sessions", json={"workspace_path": str(repo_b)}).json()["data"]
        sess_plain = client.post("/api/sessions", json={"title": "普通对话"}).json()["data"]

        scope_a = sess_a1["memory_scope"]
        scope_b = sess_b1["memory_scope"]
        assert scope_a == sess_a2["memory_scope"]
        assert scope_a != scope_b
        assert sess_plain["memory_scope"] == "global"

        # 写入全局偏好 + 项目 A 专属架构事实 + 项目 B 专属架构事实
        assert client.post(
            "/api/memories/facts",
            json={
                "scope": "global",
                "category": "preference",
                "entity": "用户",
                "key": "reply_lang",
                "value": "默认简体中文回复",
                "pinned": True,
            },
        ).status_code == 200
        assert client.post(
            "/api/memories/facts",
            json={
                "scope": scope_a,
                "category": "project",
                "entity": "AlphaEngine",
                "key": "packaging",
                "value": "使用 PyInstaller 打包兼容 Win7",
            },
        ).status_code == 200
        assert client.post(
            "/api/memories/facts",
            json={
                "scope": scope_b,
                "category": "project",
                "entity": "BetaService",
                "key": "packaging",
                "value": "使用 Docker Alpine 镜像发布",
            },
        ).status_code == 200

        # 1. 项目 A 的第二个会话提问：同时召回项目 A 记忆与全局置顶偏好，且不串入项目 B 记忆
        client.post(f"/api/sessions/{sess_a2['session_id']}/chat", json={"content": "检查 AlphaEngine 打包配置"})
        prompt_a = seen_system_prompts[-1]
        assert "使用 PyInstaller 打包兼容 Win7" in prompt_a
        assert "默认简体中文回复" in prompt_a
        assert "Docker Alpine" not in prompt_a

        # 2. 项目 B 会话提问：召回项目 B 记忆与全局偏好，不串入项目 A 记忆
        client.post(f"/api/sessions/{sess_b1['session_id']}/chat", json={"content": "检查 BetaService 打包配置"})
        prompt_b = seen_system_prompts[-1]
        assert "Docker Alpine" in prompt_b
        assert "默认简体中文回复" in prompt_b
        assert "PyInstaller" not in prompt_b

        # 3. 普通无工作区会话提问：仅召回全局记忆，不串入任何项目专属记忆
        client.post(f"/api/sessions/{sess_plain['session_id']}/chat", json={"content": "聊一下打包方案 AlphaEngine"})
        prompt_plain = seen_system_prompts[-1]
        assert "默认简体中文回复" in prompt_plain
        assert "PyInstaller" not in prompt_plain
        assert "Docker Alpine" not in prompt_plain

        # 4. 按 scope 筛选 REST 接口准确返回各项目记忆
        facts_a = client.get("/api/memories/facts", params={"scope": scope_a}).json()["data"]
        assert len(facts_a) == 1
        assert facts_a[0]["entity"] == "AlphaEngine"


def test_memory_scope_hardening_subagent_consolidator_audit_guard_and_recall(tmp_path: Path) -> None:
    """专项回归测试：验证 7 项项目级记忆隔离与冲突治理修复全部生效。"""
    import asyncio
    import json

    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel

    from lucid.config import WorkspacePaths
    from lucid.core import ApprovalGuard, DAGOrchestrator, DAGPlanner, InMemoryDAGRunStore, SubagentRunner
    from lucid.mcp import ToolDescriptor
    from lucid.memory import (
        InMemoryArtifactStore,
        InMemoryMemoryStore,
        MemoryConsolidator,
        MemoryRecallEngine,
        NullEmbeddingClient,
        ProfileStore,
        create_memory_tools,
    )
    from lucid.memory.memory_store import L2_PROFILE_CONFLICT_REF
    from lucid.schemas import (
        ApprovalDecision,
        ChatMessageDTO,
        FactCategory,
        FactSource,
        NodeStatus,
        PlanNode,
        RiskLevel,
        SubagentResult,
        SubagentTask,
        TaskPlan,
    )
    from lucid.service import ApprovalService, MemoryService

    async def _run() -> None:
        ws_paths = WorkspacePaths(tmp_path / "ws")
        ws_paths.ensure_dirs()
        mem_store = InMemoryMemoryStore()
        profile_store = ProfileStore(ws_paths)
        artifact_store = InMemoryArtifactStore(ws_paths.artifacts_dir)
        emb = NullEmbeddingClient()
        recall_engine = MemoryRecallEngine(memory_store=mem_store, embedding_client=emb)
        mem_service = MemoryService(
            memory_store=mem_store,
            profile_store=profile_store,
            artifact_store=artifact_store,
            recall_engine=recall_engine,
            consolidator=MemoryConsolidator(memory_store=mem_store, embedding_client=emb),
            embedding_client=emb,
        )

        scope_a = "project:alpha_aaaa1111"
        scope_b = "project:beta_bbbb2222"

        # 预置数据：全局锁定事实 + 项目 A 事实 + 项目 B 事实 + 项目 B 未决冲突
        locked_global = (
            await mem_service.upsert_fact(
                entity="Lucid",
                key="deploy_policy",
                value="禁止未经审核直推生产",
                category=FactCategory.RULE,
                scope="global",
                source=FactSource.USER_MANUAL,
                locked=True,
                pinned=True,
            )
        ).fact
        await mem_service.upsert_fact(
            entity="Backend",
            key="workspace_root",
            value="F:/alpha_repo",
            category=FactCategory.ASSET,
            scope=scope_a,
            source=FactSource.USER_EXPLICIT,
        )
        await mem_service.upsert_fact(
            entity="Backend",
            key="workspace_path",
            value="F:/beta_repo",
            category=FactCategory.ASSET,
            scope=scope_b,
            source=FactSource.USER_EXPLICIT,
        )
        # 在项目 B 写入一条冲突提案（含关键词 target_file），校验项目 A 的 ApprovalGuard 不会串台预警
        beta_conflict_base = (
            await mem_service.upsert_fact(
                entity="TargetFile",
                key="output_path",
                value="beta_old.md",
                category=FactCategory.ASSET,
                scope=scope_b,
                source=FactSource.USER_MANUAL,
                locked=True,
            )
        ).fact
        await mem_store.create_conflict_proposal(
            entity="TargetFile",
            key="output_path",
            value="beta_new.md",
            category=FactCategory.ASSET,
            scope=scope_b,
            conflict_with=beta_conflict_base.fact_id,
        )

        # ---- 1. 记忆体检（全部范围）：不同项目的同名实体 alias 键严禁跨项目误报 ----
        report = await mem_service.audit_memories(scope=None)
        assert report.findings == [], f"跨项目不应误报冲突或重复键，实际：{report.findings}"

        # ---- 2. create_conflict_proposal 按 scope 隔离去重（跨项目 L2 冲突互不吞并） ----
        p1 = await mem_store.create_conflict_proposal(
            entity="User",
            key="reply_style",
            value="只用英文回复",
            category=FactCategory.PREFERENCE,
            scope=scope_a,
            conflict_with=L2_PROFILE_CONFLICT_REF,
        )
        p2 = await mem_store.create_conflict_proposal(
            entity="User",
            key="reply_style",
            value="只用英文回复",
            category=FactCategory.PREFERENCE,
            scope=scope_b,
            conflict_with=L2_PROFILE_CONFLICT_REF,
        )
        p1_dup = await mem_store.create_conflict_proposal(
            entity="User",
            key="reply_style",
            value="只用英文回复",
            category=FactCategory.PREFERENCE,
            scope=scope_a,
            conflict_with=L2_PROFILE_CONFLICT_REF,
        )
        assert p1.fact.fact_id != p2.fact.fact_id
        assert p1_dup.fact.fact_id == p1.fact.fact_id

        # ---- 3. 召回层权威保护：项目内未锁定 AUTO_EXTRACTED 不得压过全局 locked=True ----
        weak_proj = (
            await mem_store.upsert_fact(
                entity="Lucid",
                key="deploy_policy",
                value="允许随手裸推生产",
                category=FactCategory.RULE,
                scope=scope_a,
                source=FactSource.AUTO_EXTRACTED,
                locked=False,
            )
        ).fact
        recall_engine = MemoryRecallEngine(memory_store=mem_store, embedding_client=NullEmbeddingClient())
        bundle_protected = await recall_engine.recall_for_query(
            "检查 Lucid 的 deploy_policy 规范", scope=scope_a, force_trigger=True
        )
        deploy_hits = [sf.fact for sf in bundle_protected.facts if sf.fact.key == "deploy_policy"]
        assert len(deploy_hits) == 1
        assert deploy_hits[0].fact_id == locked_global.fact_id
        assert deploy_hits[0].value == "禁止未经审核直推生产"

        # 用户显式锁定项目规则后，项目专属规则可正常覆盖全局
        await mem_store.update_fact(weak_proj.fact_id, locked=True, actor="user")
        bundle_override = await recall_engine.recall_for_query(
            "检查 Lucid 的 deploy_policy 规范", scope=scope_a, force_trigger=True
        )
        deploy_hits_after = [sf.fact for sf in bundle_override.facts if sf.fact.key == "deploy_policy"]
        assert len(deploy_hits_after) == 1
        assert deploy_hits_after[0].fact_id == weak_proj.fact_id
        # 清理以便后续测试干净
        await mem_store.delete_fact(weak_proj.fact_id)

        # ---- 4. Consolidator：项目会话中 contact→global 分流、跨 global 去重与锁定全局冲突保护 ----
        class _FakeConsolidatorLLM(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "fake-consolidator"

            def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
                raise NotImplementedError

            async def _agenerate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
                payload = {
                    "facts": [
                        {
                            "category": "contact",
                            "entity": "王总",
                            "key": "email",
                            "value": "wang@example.com",
                            "cardinality": "single",
                            "confidence": 0.95,
                        },
                        {
                            # 与全局锁定事实 deploy_policy 矛盾，应挂起冲突而非静默落库
                            "category": "rule",
                            "entity": "Lucid",
                            "key": "deploy_policy",
                            "value": "允许跳过评审直接发布",
                            "cardinality": "single",
                            "confidence": 0.85,
                        },
                        {
                            # 与全局已存在的值语义等价，应跳过防重复
                            "category": "rule",
                            "entity": "Lucid",
                            "key": "deploy_policy",
                            "value": "禁止未经审核直推生产",
                            "cardinality": "single",
                            "confidence": 0.9,
                        },
                        {
                            "category": "project",
                            "entity": "AlphaApp",
                            "key": "build_cmd",
                            "value": "npm run tauri build",
                            "cardinality": "single",
                            "confidence": 0.9,
                        },
                    ],
                    "episodes": [],
                }
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=json.dumps(payload, ensure_ascii=False)))]
                )

        consolidator = MemoryConsolidator(
            memory_store=mem_store,
            embedding_client=NullEmbeddingClient(),
            llm_resolver=lambda: _FakeConsolidatorLLM(),
        )
        crep = await consolidator.consolidate_messages(
            session_id="sess_alpha_1",
            messages=[
                ChatMessageDTO(role="human", content="王总邮箱是 wang@example.com，AlphaApp 打包命令是 npm run tauri build。"),
                ChatMessageDTO(role="ai", content="好的，已记下。"),
            ],
            scope=scope_a,
        )
        assert crep.facts_added == 2  # contact→global + AlphaApp→scope_a
        assert crep.facts_conflicted == 1  # 与全局锁定 deploy_policy 冲突

        global_contacts = await mem_store.list_facts(scope="global", category=FactCategory.CONTACT)
        assert any(f.entity == "王总" and f.value == "wang@example.com" for f in global_contacts)
        proj_a_contacts = await mem_store.list_facts(scope=scope_a, category=FactCategory.CONTACT)
        assert proj_a_contacts == []
        proj_a_facts = await mem_store.list_facts(scope=scope_a)
        assert any(f.entity == "AlphaApp" and f.key == "build_cmd" for f in proj_a_facts)
        assert not any(f.key == "deploy_policy" for f in proj_a_facts)  # 不得静默覆盖写入 active
        proj_a_conflicts = await mem_store.list_conflicts(scope=scope_a)
        assert any(c.proposal.key == "deploy_policy" and c.proposal.conflict_with == locked_global.fact_id for c in proj_a_conflicts)

        # ---- 5. SubagentRunner 透传 memory_scope（query_facts 严禁串读项目 B；ApprovalGuard 隔离项目 B 冲突） ----
        approval_store = InMemoryApprovalStore()
        guard = ApprovalGuard(approval_store=approval_store, memory_service=mem_service)

        class _WriteArgs(BaseModel):
            path: str

        def _fake_write(path: str) -> str:
            return f"wrote {path}"

        write_desc = ToolDescriptor(
            tool=StructuredTool.from_function(
                func=_fake_write,
                name="write_workspace_file",
                description="写入工作区文件",
                args_schema=_WriteArgs,
            ),
            source="builtin",
            raw_name="write_workspace_file",
            risk_level=RiskLevel.WRITE,
        )
        mem_tools = [
            ToolDescriptor(
                tool=t,
                source="builtin",
                raw_name=t.name,
                risk_level=RiskLevel.READ_ONLY,
            )
            for t in create_memory_tools(mem_service)
        ]
        all_descs = [*mem_tools, write_desc]
        observed_query_output: list[str] = []

        class _SubagentSpyLLM(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "subagent-spy"

            def bind_tools(self, tools: Any, **kwargs: Any) -> "_SubagentSpyLLM":
                return self

            def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
                raise NotImplementedError

            async def _agenerate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
                last = messages[-1]
                if not isinstance(last, ToolMessage):
                    return ChatResult(
                        generations=[
                            ChatGeneration(
                                message=AIMessage(
                                    content="",
                                    tool_calls=[
                                        {"id": "tc_q", "name": "query_facts", "args": {"entity": "Backend"}},
                                    ],
                                )
                            )
                        ]
                    )
                for m in messages:
                    if isinstance(m, ToolMessage) and m.name == "query_facts":
                        observed_query_output.append(str(m.content))
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {"id": "tc_w", "name": "write_workspace_file", "args": {"path": "beta_old.md"}},
                                ],
                            )
                        )
                    ]
                )

        runner = SubagentRunner(
            llm_resolver=lambda: _SubagentSpyLLM(),
            tools_provider=lambda: all_descs,
            event_bus=EventBus(),
            audit_store=InMemoryAuditStore(),
            approval_guard=guard,
        )
        node = PlanNode(
            node_id="n1",
            title="核查并写入",
            goal="查询 Backend 事实并写入文件",
            tool_scopes=["query_facts", "write_workspace_file"],
        )
        sub_res = await runner.run(
            SubagentTask(
                dag_run_id="dag_test_scope",
                parent_run_id="run_test_scope",
                session_id="sess_alpha_1",
                node=node,
                overall_goal="测试项目隔离",
                memory_scope=scope_a,
                workspace_path=str(tmp_path),
            )
        )
        assert observed_query_output
        assert "F:/alpha_repo" in observed_query_output[0]
        assert "F:/beta_repo" not in observed_query_output[0]  # 严禁跨项目串读！
        assert sub_res.pending_approval_id is not None
        apr = await approval_store.get(sub_res.pending_approval_id)
        assert apr is not None
        # 项目 B 的 TargetFile 冲突严禁串台预警到项目 A 的审批单！
        assert apr.conflict_warnings == []

        # ---- 6. DAG 断点恢复与审批恢复保留 memory_scope 与 workspace_path ----
        session_store = InMemorySessionStore()
        proj_dir = tmp_path / "alpha_proj_dir"
        proj_dir.mkdir()
        sess_obj = await session_store.create(title="项目 DAG 会话", workspace_path=str(proj_dir))
        captured_tasks: list[SubagentTask] = []

        class _CapturingRunner:
            async def run(self, task: SubagentTask, *, attempt: int = 1) -> SubagentResult:
                captured_tasks.append(task)
                if task.node.node_id == "n_approve":
                    apr_item = await guard.intercept_if_needed(
                        desc=write_desc,
                        tool_args={"path": "out.txt"},
                        tool_call_id="tc_dag_apr",
                        session_id=task.session_id,
                        run_id="sub_n_approve",
                        parent_run_id=task.parent_run_id,
                        dag_run_id=task.dag_run_id,
                        node_id=task.node.node_id,
                        memory_scope=task.memory_scope,
                    )
                    assert apr_item is not None
                    return SubagentResult(
                        node_id=task.node.node_id,
                        status=NodeStatus.WAITING_APPROVAL,
                        summary="等待审批",
                        pending_approval_id=apr_item.approval_id,
                    )
                return SubagentResult(
                    node_id=task.node.node_id,
                    status=NodeStatus.SUCCEEDED,
                    summary=f"done {task.node.node_id}",
                )

        dag_store = InMemoryDAGRunStore()
        orch = DAGOrchestrator(
            planner=DAGPlanner(llm_resolver=lambda: _SubagentSpyLLM()),
            subagent_runner=_CapturingRunner(),  # type: ignore[arg-type]
            dag_store=dag_store,
            tools_provider=lambda: all_descs,
        )
        plan = TaskPlan(
            goal="审批后下游继续保持项目作用域",
            nodes=[
                PlanNode(node_id="n_approve", title="写入节点", goal="写入"),
                PlanNode(
                    node_id="n_down",
                    title="下游汇总",
                    goal="汇总",
                    depends_on=["n_approve"],
                ),
            ],
        )
        dag_rec = await orch.plan_and_execute(
            goal=plan.goal,
            session_id=sess_obj.session_id,
            run_id="run_dag_1",
            predefined_plan=plan,
            memory_scope=sess_obj.memory_scope,
            workspace_path=sess_obj.workspace_path,
        )
        apr_id_dag = dag_rec.nodes["n_approve"].pending_approval_id
        assert apr_id_dag is not None

        apr_service = ApprovalService(
            approval_store=approval_store,
            tools_provider=lambda: all_descs,
            event_bus=EventBus(),
            audit_store=InMemoryAuditStore(),
            dag_orchestrator=orch,
            session_store=session_store,
        )
        await apr_service.resolve(apr_id_dag, decision=ApprovalDecision.APPROVE)
        down_tasks = [t for t in captured_tasks if t.node.node_id == "n_down"]
        assert len(down_tasks) == 1
        assert down_tasks[0].memory_scope == sess_obj.memory_scope
        assert down_tasks[0].workspace_path == sess_obj.workspace_path

        # 断点续跑也透传 memory_scope
        captured_tasks.clear()
        dag_rec2 = await dag_store.get(dag_rec.dag_run_id)
        assert dag_rec2 is not None
        dag_rec2.nodes["n_down"].status = NodeStatus.FAILED
        await dag_store.save(dag_rec2)
        await orch.resume_interrupted_dag(
            dag_run_id=dag_rec.dag_run_id,
            memory_scope=sess_obj.memory_scope,
            workspace_path=sess_obj.workspace_path,
        )
        resumed_down = [t for t in captured_tasks if t.node.node_id == "n_down"]
        assert len(resumed_down) == 1
        assert resumed_down[0].memory_scope == sess_obj.memory_scope
        assert resumed_down[0].workspace_path == sess_obj.workspace_path

    asyncio.run(_run())
