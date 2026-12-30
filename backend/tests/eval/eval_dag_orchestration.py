"""Lucid 动态 DAG 多 Agent 编排、断点续跑与 HITL 非阻塞隔离量化评测套件（35+ 场景基准，零外依）。

运行方式：
    cd backend
    .\\.venv\\Scripts\\python.exe tests/eval/eval_dag_orchestration.py

评测九大维度（35+ 独立子场景，返回结构化 dict 供 run_all_evals.py 汇总）：
1. 规划期能力目录瘦身与禁权隐身
2. 12 类对抗非法拓扑静态校验拦截（各类环/超深度/超节点/重ID/幻觉依赖/非法Skill/超Skill上限/非法Scope）
3. 10 类角色节点多 Skill + 多 MCP 最小权限零越权裁剪
4. 3 种典型拓扑（3路扇出 / 5节点菱形 / 6节点双层混合）串行 vs 并发实测加速比
5. 动态条件跳过 4 类分支准确率（== 命中 / == 未命中 / != 命中 / 缺字段安全不跳过）
6. 局部 Replan 恢复率 + 上游零重跑 + 有界 Replan 上限防死循环
7. 崩溃恢复 & 节点级 Checkpoint 断点续跑（已完成 3/4 节点零重跑 + 续跑提速比）
8. 并发 HITL 非阻塞隔离 + edit_and_approve 改参精准放行
9. 并发 HITL 拒绝（reject）零副作用 + 审批态洁净收口
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Optional

_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from lucid.config import WorkspacePaths
from lucid.core import (
    ApprovalGuard,
    DAGOrchestrator,
    DAGPlanner,
    InMemoryApprovalStore,
    InMemoryDAGRunStore,
    PlanValidationError,
    SubagentRunner,
    assemble_scoped_tools,
    build_capability_catalog,
    validate_task_plan,
)
from lucid.mcp import ToolDescriptor
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.schemas import (
    ApprovalDecision,
    DAGNodeRecord,
    DAGRunRecord,
    DAGRunStatus,
    FailurePolicy,
    NodeStatus,
    PlanNode,
    RiskLevel,
    TaskPlan,
)
from lucid.service import ApprovalService
from lucid.skills import SkillRegistry


class _SendMailArgs(BaseModel):
    to: str = Field(..., min_length=3)
    subject: str = Field(..., min_length=1)
    body: str = Field(default="")


async def run_eval(*, quiet: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lucid_dag_eval_") as tmp:
        paths = WorkspacePaths(root=Path(tmp) / "workspace")
        paths.ensure_dirs()
        skill_reg = SkillRegistry(paths, seed_defaults=True)
        skill_reg.startup()

        sent_mails: list[dict[str, Any]] = []

        async def _noop(**kwargs: Any) -> str:
            return "ok"

        async def _send_mail(to: str, subject: str, body: str = "") -> str:
            sent_mails.append({"to": to, "subject": subject, "body": body})
            return f"已发送邮件至 {to}（主题：{subject}）"

        descs = [
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="query_facts", description="只读查长期精确事实"),
                source="builtin",
                raw_name="query_facts",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="search_memories", description="只读检索长期记忆"),
                source="builtin",
                raw_name="search_memories",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="upsert_fact", description="写入长期精确事实"),
                source="builtin",
                raw_name="upsert_fact",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="delete_fact", description="删除长期精确事实"),
                source="builtin",
                raw_name="delete_fact",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="delegate_dag_plan", description="嵌套触发 DAG 编排"),
                source="builtin",
                raw_name="delegate_dag_plan",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(
                    coroutine=_noop,
                    name="mcp__codex__codex_review_git_diff",
                    description="调用本地 Codex CLI 对白名单目录执行只读代码审查",
                ),
                source="mcp",
                server_name="codex",
                raw_name="codex_review_git_diff",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(
                    coroutine=_noop,
                    name="mcp__claude_code__claude_review_repo",
                    description="调用本地 Claude Code CLI 执行只读架构审查",
                ),
                source="mcp",
                server_name="claude_code",
                raw_name="claude_review_repo",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(
                    coroutine=_noop,
                    name="mcp__web_search__web_search",
                    description="联网搜索最新技术文档与资料摘要",
                ),
                source="mcp",
                server_name="web_search",
                raw_name="web_search",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(
                    coroutine=_noop,
                    name="mcp__antigravity__atg_open_in_ide",
                    description="在本地 IDE 打开文件定位行号",
                ),
                source="mcp",
                server_name="antigravity",
                raw_name="atg_open_in_ide",
                risk_level=RiskLevel.WRITE,
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(
                    coroutine=_noop,
                    name="mcp__email__create_email_draft",
                    description="保存本地邮件草稿供人工审阅",
                ),
                source="mcp",
                server_name="email",
                raw_name="create_email_draft",
                risk_level=RiskLevel.WRITE,
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(
                    coroutine=_send_mail,
                    name="mcp__email__send_email",
                    description="通过 SMTP 发送外部邮件（高风险副作用）",
                    args_schema=_SendMailArgs,
                ),
                source="mcp",
                server_name="email",
                raw_name="send_email",
                risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
            ),
        ]

        # ---------- 1. 能力目录瘦身与禁权隐身 ----------
        catalog, avail_skills, avail_scopes = build_capability_catalog(descs, skill_registry=skill_reg)
        ok1 = (
            "codex" in catalog
            and "daily-code-review" in avail_skills
            and "upsert_fact" not in catalog
            and "delete_fact" not in catalog
            and "delegate_dag_plan" not in catalog
        )
        checks.append(
            {
                "name": "规划期能力目录瘦身与禁权隐身",
                "passed": ok1,
                "cases": 1,
                "score": f"目录 {len(catalog)} 字 / {len(avail_scopes)} Scope / {len(avail_skills)} Skill",
                "detail": "彻底隐藏写/删记忆与递归编排工具",
            }
        )

        # ---------- 2. 12 类对抗非法拓扑静态校验拦截 ----------
        bad_plans = [
            # 1. 双节点环
            TaskPlan(goal="双节点环", nodes=[PlanNode(node_id="a", title="a", goal="a", depends_on=["b"]), PlanNode(node_id="b", title="b", goal="b", depends_on=["a"])]),
            # 2. 三节点环
            TaskPlan(goal="三节点环", nodes=[PlanNode(node_id="a", title="a", goal="a", depends_on=["c"]), PlanNode(node_id="b", title="b", goal="b", depends_on=["a"]), PlanNode(node_id="c", title="c", goal="c", depends_on=["b"])]),
            # 3. 含合法入口的四节点尾部环
            TaskPlan(goal="尾部环", nodes=[PlanNode(node_id="r", title="r", goal="r"), PlanNode(node_id="x", title="x", goal="x", depends_on=["r", "z"]), PlanNode(node_id="y", title="y", goal="y", depends_on=["x"]), PlanNode(node_id="z", title="z", goal="z", depends_on=["y"])]),
            # 4. 自环
            TaskPlan(goal="自环", nodes=[PlanNode(node_id="a", title="a", goal="a", depends_on=["a"])]),
            # 5. 超最大深度 (depth=4 > max_depth=3)
            TaskPlan(goal="超深度", nodes=[PlanNode(node_id="n1", title="1", goal="1"), PlanNode(node_id="n2", title="2", goal="2", depends_on=["n1"]), PlanNode(node_id="n3", title="3", goal="3", depends_on=["n2"]), PlanNode(node_id="n4", title="4", goal="4", depends_on=["n3"])]),
            # 6. 超最大节点数 (5 > max_nodes=4)
            TaskPlan(goal="超节点数", nodes=[PlanNode(node_id=f"n{i}", title=f"{i}", goal=f"{i}") for i in range(5)]),
            # 7. 重复 node_id
            TaskPlan(goal="重复ID", nodes=[PlanNode(node_id="dup", title="1", goal="1"), PlanNode(node_id="dup", title="2", goal="2")]),
            # 8. 幻觉前置依赖
            TaskPlan(goal="幻觉依赖", nodes=[PlanNode(node_id="n1", title="1", goal="1", depends_on=["ghost_node"])]),
            # 9. 幻觉 input_ref
            TaskPlan(goal="幻觉引用", nodes=[PlanNode(node_id="n1", title="1", goal="1", input_refs=["nonexistent_ref"])]),
            # 10. 未知 Skill
            TaskPlan(goal="非法Skill", nodes=[PlanNode(node_id="n1", title="1", goal="1", skills=["fake-admin-skill"])]),
            # 11. 单节点 Skill 超上限 (3 > max_skills_per_node=2)
            TaskPlan(goal="Skill超上限", nodes=[PlanNode(node_id="n1", title="1", goal="1", skills=["web-research", "daily-code-review", "extra-3"])]),
            # 12. 未授权非法 MCP scope
            TaskPlan(goal="非法Scope", nodes=[PlanNode(node_id="n1", title="1", goal="1", tool_scopes=["root_shell_mcp"])]),
        ]
        blocked = 0
        for bp in bad_plans:
            try:
                validate_task_plan(
                    bp,
                    max_nodes=4,
                    max_depth=3,
                    max_skills_per_node=2,
                    available_skills=avail_skills,
                    available_scopes=avail_scopes,
                    strict_capabilities=True,
                )
            except PlanValidationError:
                blocked += 1
        checks.append(
            {
                "name": "Kahn 静态拓扑与白名单安全拦截",
                "passed": blocked == len(bad_plans),
                "cases": len(bad_plans),
                "score": f"{blocked}/{len(bad_plans)} ({blocked / len(bad_plans) * 100:.1f}%)",
                "detail": "拦截双/三/四节点环、自环、超深/超限、重ID、幻觉依赖/引用与非法能力",
            }
        )

        # ---------- 3. 10 类角色节点多 Skill + 多 MCP 最小权限零越权 ----------
        scope_cases = [
            (PlanNode(node_id="s1", title="Codex审查", goal="审查", skills=["daily-code-review"], tool_scopes=["codex"]), {"mcp__codex__codex_review_git_diff"}, {"mcp__email__send_email", "mcp__web_search__web_search", "upsert_fact", "delete_fact", "delegate_dag_plan"}),
            (PlanNode(node_id="s2", title="Claude审查", goal="审查", tool_scopes=["claude_code"]), {"mcp__claude_code__claude_review_repo"}, {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "upsert_fact"}),
            (PlanNode(node_id="s3", title="联网调研", goal="调研", skills=["web-research"], tool_scopes=["web_search"]), {"mcp__web_search__web_search"}, {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "upsert_fact"}),
            (PlanNode(node_id="s4", title="仅草稿", goal="起草", tool_scopes=["create_email_draft"]), {"mcp__email__create_email_draft"}, {"mcp__email__send_email", "upsert_fact"}),
            (PlanNode(node_id="s5", title="精准单工具", goal="发送", tool_scopes=["mcp__email__send_email"]), {"mcp__email__send_email"}, {"mcp__email__create_email_draft", "mcp__codex__codex_review_git_diff", "upsert_fact"}),
            (PlanNode(node_id="s6", title="IDE跳转", goal="定位", tool_scopes=["antigravity"]), {"mcp__antigravity__atg_open_in_ide"}, {"mcp__email__send_email", "mcp__web_search__web_search", "delete_fact"}),
            (PlanNode(node_id="s7", title="双路审查", goal="双审", tool_scopes=["codex", "claude_code"]), {"mcp__codex__codex_review_git_diff", "mcp__claude_code__claude_review_repo"}, {"mcp__email__send_email", "mcp__web_search__web_search", "upsert_fact"}),
            (PlanNode(node_id="s8", title="技能推荐回退", goal="调研", skills=["web-research"], tool_scopes=[]), {"mcp__web_search__web_search"}, {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "upsert_fact"}),
            (PlanNode(node_id="s9", title="纯文字汇总", goal="汇总", skills=[], tool_scopes=[]), {"query_facts", "search_memories"}, {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "mcp__web_search__web_search", "upsert_fact", "delete_fact"}),
            (PlanNode(node_id="s10", title="未知Scope降级", goal="空权限", skills=[], tool_scopes=["unknown_server"]), {"query_facts"}, {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "mcp__web_search__web_search", "upsert_fact"}),
        ]
        scope_ok = 0
        for node_spec, must_have, must_not_have in scope_cases:
            granted = {d.name for d in assemble_scoped_tools(node_spec, descs, skill_registry=skill_reg)}
            if must_have.issubset(granted) and not (granted & must_not_have):
                scope_ok += 1
        checks.append(
            {
                "name": "10 类角色节点最小权限零越权",
                "passed": scope_ok == len(scope_cases),
                "cases": len(scope_cases),
                "score": f"{scope_ok}/{len(scope_cases)} ({scope_ok / len(scope_cases) * 100:.1f}%)",
                "detail": "多 Skill/MCP 严格按白名单授权，零写记忆/零副作用越权",
            }
        )

        # ---------- 4~9. 动态 DAG 执行器综合压测 ----------
        runs_counter: dict[str, int] = {}

        class _EvalDAGLLM(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "eval-dag-llm"

            def bind_tools(self, tools: Any, **kwargs: Any) -> "_EvalDAGLLM":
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
                sys_t = str(messages[0].content)
                all_t = "\n".join(str(m.content) for m in messages)
                if "Local Replanner" in sys_t:
                    # 针对无限坏节点用例，故意继续产出失败节点验证有界 max_replans 熔断
                    if "n_loop_bad" in all_t:
                        idx = runs_counter.get("_replan_loop", 0) + 1
                        runs_counter["_replan_loop"] = idx
                        return ChatResult(
                            generations=[
                                ChatGeneration(
                                    message=AIMessage(
                                        content=json.dumps(
                                            {
                                                "rationale": f"第 {idx} 次尝试替换坏节点",
                                                "nodes": [
                                                    {
                                                        "node_id": f"n_loop_bad_{idx}",
                                                        "title": f"仍失败节点{idx}",
                                                        "goal": "继续失败",
                                                        "depends_on": ["n_loop_ok"],
                                                        "on_failure": "replan",
                                                        "max_retries": 0,
                                                    }
                                                ],
                                            },
                                            ensure_ascii=False,
                                        )
                                    )
                                )
                            ]
                        )
                    return ChatResult(
                        generations=[
                            ChatGeneration(
                                message=AIMessage(
                                    content=json.dumps(
                                        {
                                            "rationale": "替换失败节点为只读降级恢复节点",
                                            "nodes": [
                                                {
                                                    "node_id": "n_recover",
                                                    "title": "降级恢复节点",
                                                    "goal": "完成替代收集",
                                                    "depends_on": ["n_ok"],
                                                }
                                            ],
                                        },
                                        ensure_ascii=False,
                                    )
                                )
                            )
                        ]
                    )

                for nid in (
                    "f1", "f2", "f3", "f_join",
                    "d_root", "d1", "d2", "d3", "d_join",
                    "m1", "m2", "m3", "m4", "m5", "m_join",
                    "n_chk0", "n_mail0", "n_chk2", "n_mail2",
                    "n_neq_src", "n_neq_dst", "n_miss_src", "n_miss_dst",
                    "n_ok", "n_bad", "n_recover",
                    "n_loop_ok", "n_loop_bad", "n_loop_bad_1", "n_loop_bad_2",
                    "c1", "c2", "c3", "c_join",
                    "h_mail", "h_review", "h_join",
                    "r_mail", "r_review", "r_join",
                ):
                    if f"`{nid}`" in sys_t:
                        runs_counter[nid] = runs_counter.get(nid, 0) + 1
                        if nid in ("f1", "f2", "f3"):
                            await asyncio.sleep(0.14)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} 完成"))])
                        if nid in ("d1", "d2", "d3", "c1", "c2", "c3", "m1", "m2", "m3", "m4", "m5"):
                            await asyncio.sleep(0.10)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} 完成"))])
                        if nid in ("f_join", "d_root", "d_join", "c_join", "m_join"):
                            await asyncio.sleep(0.03)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} 汇总完毕"))])
                        if nid == "n_chk0":
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='0高危 <!-- FLAGS: {"high_risk_count": 0} -->'))])
                        if nid == "n_chk2":
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='2高危 <!-- FLAGS: {"high_risk_count": 2} -->'))])
                        if nid == "n_neq_src":
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content='已跳过 <!-- FLAGS: {"status": "clean"} -->'))])
                        if nid == "n_miss_src":
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="未附带任何 flags 字段"))])
                        if nid in ("n_bad", "n_loop_bad", "n_loop_bad_1", "n_loop_bad_2"):
                            raise RuntimeError(f"simulated failure in {nid}")
                        if nid in ("h_mail", "r_mail"):
                            return ChatResult(
                                generations=[
                                    ChatGeneration(
                                        message=AIMessage(
                                            content="",
                                            tool_calls=[
                                                {
                                                    "id": f"tc_eval_{nid}",
                                                    "name": "mcp__email__send_email",
                                                    "args": {"to": "draft_wrong@corp.cn", "subject": "周报", "body": "原正文"},
                                                }
                                            ],
                                        )
                                    )
                                ]
                            )
                        if nid in ("h_review", "r_review"):
                            await asyncio.sleep(0.06)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="只读审查完成，无高危"))])
                        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} done"))])
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

        llm = _EvalDAGLLM()
        bus = EventBus()
        audit_store = InMemoryAuditStore()
        dag_store = InMemoryDAGRunStore()
        approval_store = InMemoryApprovalStore()
        guard = ApprovalGuard(approval_store=approval_store, confirm_local_write=True)

        def _make_orch(max_conc: int, *, with_guard: bool = False, max_replans: int = 2) -> DAGOrchestrator:
            return DAGOrchestrator(
                planner=DAGPlanner(llm_resolver=lambda: llm),
                subagent_runner=SubagentRunner(
                    llm_resolver=lambda: llm,
                    tools_provider=lambda: descs,
                    event_bus=bus,
                    audit_store=audit_store,
                    approval_guard=guard if with_guard else None,
                ),
                dag_store=dag_store,
                tools_provider=lambda: descs,
                max_concurrency=max_conc,
                max_replans=max_replans,
            )

        # ---------- 4. 3 种拓扑串行 vs 并发实测加速比 ----------
        fanout_plan = TaskPlan(
            goal="三路扇出",
            nodes=[
                PlanNode(node_id="f1", title="路1", goal="路1"),
                PlanNode(node_id="f2", title="路2", goal="路2"),
                PlanNode(node_id="f3", title="路3", goal="路3"),
                PlanNode(node_id="f_join", title="汇总", goal="汇总", depends_on=["f1", "f2", "f3"]),
            ],
        )
        diamond_plan = TaskPlan(
            goal="五节点菱形",
            nodes=[
                PlanNode(node_id="d_root", title="入口", goal="入口"),
                PlanNode(node_id="d1", title="分支1", goal="分支1", depends_on=["d_root"]),
                PlanNode(node_id="d2", title="分支2", goal="分支2", depends_on=["d_root"]),
                PlanNode(node_id="d3", title="分支3", goal="分支3", depends_on=["d_root"]),
                PlanNode(node_id="d_join", title="终汇", goal="终汇", depends_on=["d1", "d2", "d3"]),
            ],
        )
        wide_plan = TaskPlan(
            goal="六节点双层混合拓扑",
            nodes=[
                PlanNode(node_id="m1", title="A1", goal="A1"),
                PlanNode(node_id="m2", title="A2", goal="A2"),
                PlanNode(node_id="m3", title="A3", goal="A3"),
                PlanNode(node_id="m4", title="B1", goal="B1", depends_on=["m1"]),
                PlanNode(node_id="m5", title="B2", goal="B2", depends_on=["m2"]),
                PlanNode(node_id="m_join", title="终汇", goal="终汇", depends_on=["m3", "m4", "m5"]),
            ],
        )

        async def _bench_pair(plan: TaskPlan, tag: str) -> tuple[int, int, float, bool]:
            ts = time.perf_counter()
            await _make_orch(1).plan_and_execute(goal=tag, session_id="eval", run_id=f"ser_{tag}", predefined_plan=plan)
            s_ms = int((time.perf_counter() - ts) * 1000)
            tp = time.perf_counter()
            rec = await _make_orch(3).plan_and_execute(goal=tag, session_id="eval", run_id=f"par_{tag}", predefined_plan=plan)
            p_ms = int((time.perf_counter() - tp) * 1000)
            return s_ms, p_ms, round(s_ms / max(1, p_ms), 2), rec.status == DAGRunStatus.SUCCEEDED

        ser1, par1, sp1, ok_f = await _bench_pair(fanout_plan, "fanout")
        ser2, par2, sp2, ok_d = await _bench_pair(diamond_plan, "diamond")
        ser3, par3, sp3, ok_w = await _bench_pair(wide_plan, "wide6")

        ok_speed = ok_f and ok_d and ok_w and sp1 >= 2.0 and sp2 >= 1.7 and sp3 >= 1.65
        checks.append(
            {
                "name": "3 种拓扑串行 vs 并发实测加速比",
                "passed": ok_speed,
                "cases": 3,
                "score": f"扇出 {sp1}x | 菱形 {sp2}x | 6节点 {sp3}x",
                "detail": f"扇出 {ser1}→{par1}ms; 菱形 {ser2}→{par2}ms; 6节点 {ser3}→{par3}ms",
            }
        )

        # ---------- 5. 动态条件跳过 4 分支 ----------
        orch_main = _make_orch(3)
        r_sk0 = await orch_main.plan_and_execute(
            goal="==命中跳过",
            session_id="eval",
            run_id="r_sk0",
            predefined_plan=TaskPlan(
                goal="==命中",
                nodes=[
                    PlanNode(node_id="n_chk0", title="检0", goal="检0"),
                    PlanNode(node_id="n_mail0", title="告警0", goal="告警0", depends_on=["n_chk0"], skip_if_upstream_flag="n_chk0.high_risk_count==0"),
                ],
            ),
        )
        r_sk2 = await orch_main.plan_and_execute(
            goal="==未命中执行",
            session_id="eval",
            run_id="r_sk2",
            predefined_plan=TaskPlan(
                goal="==未命中",
                nodes=[
                    PlanNode(node_id="n_chk2", title="检2", goal="检2"),
                    PlanNode(node_id="n_mail2", title="告警2", goal="告警2", depends_on=["n_chk2"], skip_if_upstream_flag="n_chk2.high_risk_count==0"),
                ],
            ),
        )
        r_neq = await orch_main.plan_and_execute(
            goal="!=命中跳过",
            session_id="eval",
            run_id="r_neq",
            predefined_plan=TaskPlan(
                goal="!=命中",
                nodes=[
                    PlanNode(node_id="n_neq_src", title="源", goal="源"),
                    PlanNode(node_id="n_neq_dst", title="目标", goal="目标", depends_on=["n_neq_src"], skip_if_upstream_flag="n_neq_src.status!=dirty"),
                ],
            ),
        )
        r_miss = await orch_main.plan_and_execute(
            goal="缺字段安全不跳过",
            session_id="eval",
            run_id="r_miss",
            predefined_plan=TaskPlan(
                goal="缺字段",
                nodes=[
                    PlanNode(node_id="n_miss_src", title="源", goal="源"),
                    PlanNode(node_id="n_miss_dst", title="目标", goal="目标", depends_on=["n_miss_src"], skip_if_upstream_flag="n_miss_src.high_risk_count==0"),
                ],
            ),
        )
        cond_hits = sum(
            [
                r_sk0.nodes["n_mail0"].status == NodeStatus.SKIPPED and runs_counter.get("n_mail0", 0) == 0,
                r_sk2.nodes["n_mail2"].status == NodeStatus.SUCCEEDED and runs_counter.get("n_mail2", 0) == 1,
                r_neq.nodes["n_neq_dst"].status == NodeStatus.SKIPPED and runs_counter.get("n_neq_dst", 0) == 0,
                r_miss.nodes["n_miss_dst"].status == NodeStatus.SUCCEEDED and runs_counter.get("n_miss_dst", 0) == 1,
            ]
        )
        checks.append(
            {
                "name": "动态条件跳过 4 分支准确率",
                "passed": cond_hits == 4,
                "cases": 4,
                "score": f"{cond_hits}/4 ({cond_hits / 4 * 100:.1f}%)",
                "detail": "==命中/==未命中/!=命中/缺字段安全兜底全通过",
            }
        )

        # ---------- 6. 局部 Replan 恢复 + 有界 Replan 上限防死循环 ----------
        rec_rep = await orch_main.plan_and_execute(
            goal="局部重规划",
            session_id="eval",
            run_id="r_rep",
            predefined_plan=TaskPlan(
                goal="局部重规划",
                nodes=[
                    PlanNode(node_id="n_ok", title="成功前置", goal="前置"),
                    PlanNode(node_id="n_bad", title="失败节点", goal="失败", depends_on=["n_ok"], on_failure=FailurePolicy.REPLAN, max_retries=0),
                ],
            ),
        )
        rec_bounded = await _make_orch(3, max_replans=2).plan_and_execute(
            goal="有界Replan防死循环",
            session_id="eval",
            run_id="r_bound",
            predefined_plan=TaskPlan(
                goal="有界Replan",
                nodes=[
                    PlanNode(node_id="n_loop_ok", title="前置", goal="前置"),
                    PlanNode(node_id="n_loop_bad", title="持续失败", goal="持续失败", depends_on=["n_loop_ok"], on_failure=FailurePolicy.REPLAN, max_retries=0),
                ],
            ),
        )
        ok_rep = (
            rec_rep.replan_count == 1
            and runs_counter.get("n_ok") == 1
            and rec_rep.nodes["n_recover"].status == NodeStatus.SUCCEEDED
            and rec_bounded.replan_count == 2
            and runs_counter.get("n_loop_ok") == 1
            and rec_bounded.status in (DAGRunStatus.FAILED, DAGRunStatus.PARTIAL_SUCCEEDED)
        )
        checks.append(
            {
                "name": "局部 Replan 恢复 + 有界防死循环",
                "passed": ok_rep,
                "cases": 2,
                "score": f"正常恢复 replan=1 | 上限熔断 replan={rec_bounded.replan_count}/2",
                "detail": "上游节点均仅跑 1 次，超 max_replans 硬停止防死循环",
            }
        )

        # ---------- 7. 崩溃恢复：DAG 节点级 Checkpoint 断点续跑 ----------
        ckpt_plan = TaskPlan(
            goal="崩溃断点续跑实测",
            nodes=[
                PlanNode(node_id="c1", title="采集1", goal="采集1"),
                PlanNode(node_id="c2", title="采集2", goal="采集2"),
                PlanNode(node_id="c3", title="采集3", goal="采集3"),
                PlanNode(node_id="c_join", title="终稿汇总", goal="汇总", depends_on=["c1", "c2", "c3"]),
            ],
        )
        t_cold = time.perf_counter()
        await _make_orch(1).plan_and_execute(goal="冷启动", session_id="eval", run_id="r_cold", predefined_plan=ckpt_plan)
        cold_ms = int((time.perf_counter() - t_cold) * 1000)

        for k in ("c1", "c2", "c3", "c_join"):
            runs_counter[k] = 0
        now = datetime.now(timezone.utc)
        interrupted_rec = DAGRunRecord(
            dag_run_id="dag_eval_ckpt",
            session_id="eval",
            run_id="r_ckpt",
            goal="崩溃断点续跑实测",
            status=DAGRunStatus.RUNNING,
            plan=ckpt_plan,
            nodes={
                "c1": DAGNodeRecord(node_id="c1", title="采集1", goal="采集1", status=NodeStatus.SUCCEEDED, summary="c1 cached", completed_at=now),
                "c2": DAGNodeRecord(node_id="c2", title="采集2", goal="采集2", status=NodeStatus.SUCCEEDED, summary="c2 cached", completed_at=now),
                "c3": DAGNodeRecord(node_id="c3", title="采集3", goal="采集3", status=NodeStatus.SUCCEEDED, summary="c3 cached", completed_at=now),
                "c_join": DAGNodeRecord(node_id="c_join", title="终稿汇总", goal="汇总", depends_on=["c1", "c2", "c3"], status=NodeStatus.RUNNING),
            },
            blackboard={
                "c1": {"status": "succeeded", "summary": "c1 cached"},
                "c2": {"status": "succeeded", "summary": "c2 cached"},
                "c3": {"status": "succeeded", "summary": "c3 cached"},
            },
        )
        await dag_store.save(interrupted_rec)

        t_res = time.perf_counter()
        resumed_rec = await orch_main.resume_interrupted_dag(
            dag_run_id="dag_eval_ckpt",
            steer_notes=["汇总时优先突出高危项"],
        )
        resume_ms = int((time.perf_counter() - t_res) * 1000)
        resume_speedup = round(cold_ms / max(1, resume_ms), 2)
        reexecuted_done = runs_counter["c1"] + runs_counter["c2"] + runs_counter["c3"]
        ok_ckpt = (
            resumed_rec is not None
            and resumed_rec.status == DAGRunStatus.SUCCEEDED
            and reexecuted_done == 0
            and runs_counter["c_join"] == 1
        )
        checks.append(
            {
                "name": "崩溃恢复 & DAG 节点级断点续跑",
                "passed": ok_ckpt,
                "cases": 1,
                "score": f"已完成重跑 {reexecuted_done}/3 | 提速 {resume_speedup}x",
                "detail": f"冷重跑 {cold_ms}ms vs 断点续跑 {resume_ms}ms（100% 复用落盘黑板）",
            }
        )

        # ---------- 8. 并发 HITL 非阻塞隔离 + edit_and_approve 改参续跑 ----------
        orch_hitl = _make_orch(3, with_guard=True)
        hitl_plan = TaskPlan(
            goal="并行审查与发邮件审批隔离",
            nodes=[
                PlanNode(node_id="h_mail", title="发邮件", goal="发邮件", tool_scopes=["email"]),
                PlanNode(node_id="h_review", title="只读审查", goal="只读审查", tool_scopes=["codex"]),
                PlanNode(node_id="h_join", title="最终总结", goal="总结", depends_on=["h_mail", "h_review"]),
            ],
        )
        rec_wait = await orch_hitl.plan_and_execute(goal="并行审批", session_id="eval_hitl", run_id="r_hitl", predefined_plan=hitl_plan)
        non_blocking_ok = (
            rec_wait.status == DAGRunStatus.WAITING_APPROVAL
            and rec_wait.nodes["h_mail"].status == NodeStatus.WAITING_APPROVAL
            and rec_wait.nodes["h_review"].status == NodeStatus.SUCCEEDED
            and len(sent_mails) == 0
        )
        pending_list = await approval_store.list_approvals(dag_run_id=rec_wait.dag_run_id)
        apr_svc = ApprovalService(
            approval_store=approval_store,
            tools_provider=lambda: descs,
            event_bus=bus,
            audit_store=audit_store,
            dag_orchestrator=orch_hitl,
        )
        resolve_res = await apr_svc.resolve(
            pending_list[0].approval_id,
            decision=ApprovalDecision.EDIT_AND_APPROVE,
            edited_args={"to": "verified_boss@corp.cn", "subject": "周报（已校对）", "body": "审核后正文"},
            note="修正收件人后放行",
        )
        rec_final = await dag_store.get(rec_wait.dag_run_id)
        ok_hitl = (
            non_blocking_ok
            and resolve_res.executed is True
            and len(sent_mails) == 1
            and sent_mails[0]["to"] == "verified_boss@corp.cn"
            and rec_final is not None
            and rec_final.status == DAGRunStatus.SUCCEEDED
            and rec_final.nodes["h_join"].status == NodeStatus.SUCCEEDED
        )
        checks.append(
            {
                "name": "并发 HITL 非阻塞隔离 + 改参续跑",
                "passed": ok_hitl,
                "cases": 1,
                "score": "只读分支 0 阻塞 | 改参放行 100%" if ok_hitl else "FAIL",
                "detail": f"审批前发信=0，改参后精准发往 {sent_mails[0]['to'] if sent_mails else 'none'} 并推进终节点",
            }
        )

        # ---------- 9. 并发 HITL 拒绝（reject）零副作用 ----------
        reject_plan = TaskPlan(
            goal="拒绝审批不执行副作用",
            nodes=[
                PlanNode(node_id="r_mail", title="发邮件", goal="发邮件", tool_scopes=["email"]),
                PlanNode(node_id="r_review", title="只读审查", goal="只读审查", tool_scopes=["codex"]),
                PlanNode(node_id="r_join", title="总结", goal="总结", depends_on=["r_mail", "r_review"]),
            ],
        )
        rec_rej_wait = await orch_hitl.plan_and_execute(goal="审批拒绝测试", session_id="eval_rej", run_id="r_rej", predefined_plan=reject_plan)
        rej_pending = await approval_store.list_approvals(dag_run_id=rec_rej_wait.dag_run_id)
        mails_before_rej = len(sent_mails)
        rej_res = await apr_svc.resolve(
            rej_pending[0].approval_id,
            decision=ApprovalDecision.REJECT,
            note="收件人未确认，取消外发",
        )
        ok_rej = (
            rec_rej_wait.nodes["r_review"].status == NodeStatus.SUCCEEDED
            and rej_res.executed is False
            and len(sent_mails) == mails_before_rej
        )
        checks.append(
            {
                "name": "并发 HITL 拒绝（reject）零副作用",
                "passed": ok_rej,
                "cases": 1,
                "score": "外发副作用 0 次执行 | 只读正常产出" if ok_rej else "FAIL",
                "detail": "拒绝后严格取消外部副作用并保留同层只读审查产物",
            }
        )

    passed = sum(1 for c in checks if c["passed"])
    total_samples = sum(int(c["cases"]) for c in checks)
    total_ms = int((time.perf_counter() - t0) * 1000)

    report = {
        "suite": "dag_and_hitl",
        "passed": passed,
        "total": len(checks),
        "total_samples": total_samples,
        "pass_rate": round(passed / len(checks) * 100, 1),
        "elapsed_ms": total_ms,
        "metrics": {
            "bad_plans_blocked": blocked,
            "bad_plans_total": len(bad_plans),
            "bad_plans_blocked_rate": round(blocked / len(bad_plans) * 100, 1),
            "least_privilege_ok": scope_ok,
            "least_privilege_total": len(scope_cases),
            "least_privilege_rate": round(scope_ok / len(scope_cases) * 100, 1),
            "speedup_3way_fanout": sp1,
            "speedup_5node_diamond": sp2,
            "speedup_6node_wide": sp3,
            "fanout_serial_ms": ser1,
            "fanout_parallel_ms": par1,
            "diamond_serial_ms": ser2,
            "diamond_parallel_ms": par2,
            "wide6_serial_ms": ser3,
            "wide6_parallel_ms": par3,
            "checkpoint_resume_speedup": resume_speedup,
            "checkpoint_cold_ms": cold_ms,
            "checkpoint_resume_ms": resume_ms,
        },
        "checks": checks,
    }

    if not quiet:
        print(f"=== Lucid 动态 DAG 编排、断点续跑与 HITL 隔离量化评测（{len(checks)} 项指标 / {total_samples} 个场景）===")
        for idx, c in enumerate(checks, 1):
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"[{mark}] #{idx} {c['name']:<26} | {c['score']:<34} | {c['detail']}")
        print("-" * 98)
        print(f"总通过率: {passed}/{len(checks)} ({report['pass_rate']}%) | 场景总数: {total_samples} | 总耗时: {total_ms}ms")
    return report


if __name__ == "__main__":
    res = asyncio.run(run_eval())
    if res["passed"] != res["total"]:
        sys.exit(1)
