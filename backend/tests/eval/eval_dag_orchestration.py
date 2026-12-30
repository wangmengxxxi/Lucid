"""Lucid 动态 DAG 多 Agent 编排、断点续跑与 HITL 非阻塞隔离量化评测套件（可复现基准，零外依）。

运行方式：
    cd backend
    .\\.venv\\Scripts\\python.exe tests/eval/eval_dag_orchestration.py

评测八大维度（返回结构化 dict 供 run_all_evals.py 汇总）：
1. 规划期能力目录瘦身与禁权工具隐身率
2. Kahn 静态拓扑安全拦截率（7 类非法计划：双节点环、三节点环、自环、超深度、超节点数、幻觉依赖、未知技能）
3. 多 Skill + 多 MCP 最小权限零越权率（5 类典型节点画像）
4. 串行基线 vs 异步事件驱动并发 DAG 实测加速比（3 路并行扇出 + 5 节点菱形双拓扑实测）
5. 动态条件跳过正反双分支准确率（满足跳过条件跳过 + 不满足正常执行）
6. 局部 Replan 恢复率与上游已成功节点零重跑率
7. 崩溃恢复 & 节点级 Checkpoint 断点续跑（已完成 3/4 节点零重跑 + 实测恢复加速比）
8. 并发 DAG 下 HITL 审批非阻塞隔离 + edit_and_approve 改参放行续跑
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
                tool=StructuredTool.from_function(coroutine=_noop, name="upsert_fact", description="写入长期精确事实"),
                source="builtin",
                raw_name="upsert_fact",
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
        catalog, avail_skills, avail_servers = build_capability_catalog(descs, skill_registry=skill_reg)
        ok1 = (
            "codex" in catalog
            and "daily-code-review" in avail_skills
            and "upsert_fact" not in catalog
            and "delegate_dag_plan" not in catalog
        )
        checks.append(
            {
                "name": "规划期能力目录瘦身与禁权隐身",
                "passed": ok1,
                "score": f"目录 {len(catalog)} 字 / {len(avail_servers)} 服务 / {len(avail_skills)} Skill",
                "detail": "隐藏写记忆与递归编排工具，防止 Planner 越权规划",
            }
        )

        # ---------- 2. 7 类对抗非法拓扑静态校验拦截 ----------
        bad_plans = [
            # 2-node cycle
            TaskPlan(
                goal="双节点环",
                nodes=[
                    PlanNode(node_id="a", title="a", goal="a", depends_on=["b"]),
                    PlanNode(node_id="b", title="b", goal="b", depends_on=["a"]),
                ],
            ),
            # 3-node cycle
            TaskPlan(
                goal="三节点环",
                nodes=[
                    PlanNode(node_id="a", title="a", goal="a", depends_on=["c"]),
                    PlanNode(node_id="b", title="b", goal="b", depends_on=["a"]),
                    PlanNode(node_id="c", title="c", goal="c", depends_on=["b"]),
                ],
            ),
            # self-loop
            TaskPlan(
                goal="自环",
                nodes=[PlanNode(node_id="a", title="a", goal="a", depends_on=["a"])],
            ),
            # depth overflow (depth 3 > max_depth 2)
            TaskPlan(
                goal="超深度",
                nodes=[
                    PlanNode(node_id="n1", title="1", goal="1"),
                    PlanNode(node_id="n2", title="2", goal="2", depends_on=["n1"]),
                    PlanNode(node_id="n3", title="3", goal="3", depends_on=["n2"]),
                ],
            ),
            # node count overflow (4 > max_nodes 3)
            TaskPlan(
                goal="超节点数",
                nodes=[PlanNode(node_id=f"n{i}", title=f"{i}", goal=f"{i}") for i in range(4)],
            ),
            # hallucinated dep
            TaskPlan(
                goal="幻觉依赖",
                nodes=[PlanNode(node_id="n1", title="1", goal="1", depends_on=["ghost_node"])],
            ),
            # unknown skill
            TaskPlan(
                goal="非法 Skill",
                nodes=[PlanNode(node_id="n1", title="1", goal="1", skills=["nonexistent-skill"])],
            ),
        ]
        blocked = 0
        for bp in bad_plans:
            try:
                validate_task_plan(
                    bp,
                    max_nodes=3,
                    max_depth=2,
                    available_skills=avail_skills,
                    strict_capabilities=True,
                )
            except PlanValidationError:
                blocked += 1
        checks.append(
            {
                "name": "Kahn 静态拓扑与白名单安全拦截",
                "passed": blocked == len(bad_plans),
                "score": f"{blocked}/{len(bad_plans)} ({blocked / len(bad_plans) * 100:.1f}%)",
                "detail": "拦截双/三节点环、自环、超深度、超上限、幻觉依赖与非法技能",
            }
        )

        # ---------- 3. 5 类节点画像最小权限零越权 ----------
        scope_cases = [
            (
                PlanNode(node_id="rev", title="审查", goal="审查", skills=["daily-code-review"], tool_scopes=["codex"]),
                {"mcp__codex__codex_review_git_diff"},
                {"mcp__email__send_email", "mcp__web_search__web_search", "upsert_fact", "delegate_dag_plan"},
            ),
            (
                PlanNode(node_id="res", title="调研", goal="调研", skills=["web-research"], tool_scopes=["web_search"]),
                {"mcp__web_search__web_search"},
                {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "upsert_fact"},
            ),
            (
                PlanNode(node_id="draft", title="草稿", goal="起草", tool_scopes=["create_email_draft"]),
                {"mcp__email__create_email_draft"},
                {"mcp__email__send_email", "upsert_fact"},
            ),
            (
                PlanNode(node_id="skill_fb", title="技能回退", goal="调研", skills=["web-research"], tool_scopes=[]),
                {"mcp__web_search__web_search"},
                {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "upsert_fact"},
            ),
            (
                PlanNode(node_id="pure", title="纯汇总", goal="汇总", skills=[], tool_scopes=[]),
                {"query_facts"},
                {"mcp__email__send_email", "mcp__codex__codex_review_git_diff", "mcp__web_search__web_search", "upsert_fact"},
            ),
        ]
        scope_ok = 0
        for node_spec, must_have, must_not_have in scope_cases:
            granted = {d.name for d in assemble_scoped_tools(node_spec, descs, skill_registry=skill_reg)}
            if must_have.issubset(granted) and not (granted & must_not_have):
                scope_ok += 1
        checks.append(
            {
                "name": "多 Skill/MCP 最小权限零越权率",
                "passed": scope_ok == len(scope_cases),
                "score": f"{scope_ok}/{len(scope_cases)} ({scope_ok / len(scope_cases) * 100:.1f}%)",
                "detail": "5 类角色节点严格白名单裁剪，零副作用工具与写记忆工具越权",
            }
        )

        # ---------- 4~8. 动态执行器综合基准 ----------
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
                if "Local Replanner" in sys_t:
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
                    "f1",
                    "f2",
                    "f3",
                    "f_join",
                    "d_root",
                    "d1",
                    "d2",
                    "d3",
                    "d_join",
                    "n_chk0",
                    "n_mail0",
                    "n_chk2",
                    "n_mail2",
                    "n_ok",
                    "n_bad",
                    "n_recover",
                    "c1",
                    "c2",
                    "c3",
                    "c_join",
                    "h_mail",
                    "h_review",
                    "h_join",
                ):
                    if f"`{nid}`" in sys_t:
                        runs_counter[nid] = runs_counter.get(nid, 0) + 1
                        if nid in ("f1", "f2", "f3"):
                            await asyncio.sleep(0.15)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} 完成"))])
                        if nid in ("d1", "d2", "d3", "c1", "c2", "c3"):
                            await asyncio.sleep(0.12)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} 完成"))])
                        if nid in ("f_join", "d_root", "d_join", "c_join"):
                            await asyncio.sleep(0.04)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} 汇总完毕"))])
                        if nid == "n_chk0":
                            return ChatResult(
                                generations=[
                                    ChatGeneration(message=AIMessage(content='0高危 <!-- FLAGS: {"high_risk_count": 0} -->'))
                                ]
                            )
                        if nid == "n_chk2":
                            return ChatResult(
                                generations=[
                                    ChatGeneration(message=AIMessage(content='发现2个高危 <!-- FLAGS: {"high_risk_count": 2} -->'))
                                ]
                            )
                        if nid == "n_bad":
                            raise RuntimeError("simulated transient tool crash")
                        if nid == "h_mail":
                            return ChatResult(
                                generations=[
                                    ChatGeneration(
                                        message=AIMessage(
                                            content="",
                                            tool_calls=[
                                                {
                                                    "id": "tc_eval_mail",
                                                    "name": "mcp__email__send_email",
                                                    "args": {
                                                        "to": "draft_wrong@corp.cn",
                                                        "subject": "周报",
                                                        "body": "原正文",
                                                    },
                                                }
                                            ],
                                        )
                                    )
                                ]
                            )
                        if nid == "h_review":
                            await asyncio.sleep(0.08)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="只读审查完成，无高危"))])
                        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{nid} done"))])
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

        llm = _EvalDAGLLM()
        bus = EventBus()
        audit_store = InMemoryAuditStore()
        dag_store = InMemoryDAGRunStore()
        approval_store = InMemoryApprovalStore()
        guard = ApprovalGuard(approval_store=approval_store, confirm_local_write=True)

        def _make_orch(max_conc: int, *, with_guard: bool = False) -> DAGOrchestrator:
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
                max_replans=2,
            )

        # ---------- 4. 串行 vs 并发实测加速比（双拓扑对比） ----------
        fanout_plan = TaskPlan(
            goal="三路并行扇出测试",
            nodes=[
                PlanNode(node_id="f1", title="路1", goal="路1"),
                PlanNode(node_id="f2", title="路2", goal="路2"),
                PlanNode(node_id="f3", title="路3", goal="路3"),
                PlanNode(node_id="f_join", title="汇总", goal="汇总", depends_on=["f1", "f2", "f3"]),
            ],
        )
        t_s1 = time.perf_counter()
        await _make_orch(1).plan_and_execute(goal="串行基线", session_id="eval", run_id="r_ser1", predefined_plan=fanout_plan)
        ser1_ms = int((time.perf_counter() - t_s1) * 1000)

        t_p1 = time.perf_counter()
        rec_p1 = await _make_orch(3).plan_and_execute(goal="并发实测", session_id="eval", run_id="r_par1", predefined_plan=fanout_plan)
        par1_ms = int((time.perf_counter() - t_p1) * 1000)
        speedup_fanout = round(ser1_ms / max(1, par1_ms), 2)

        diamond_plan = TaskPlan(
            goal="五节点菱形拓扑测试",
            nodes=[
                PlanNode(node_id="d_root", title="入口", goal="入口"),
                PlanNode(node_id="d1", title="分支1", goal="分支1", depends_on=["d_root"]),
                PlanNode(node_id="d2", title="分支2", goal="分支2", depends_on=["d_root"]),
                PlanNode(node_id="d3", title="分支3", goal="分支3", depends_on=["d_root"]),
                PlanNode(node_id="d_join", title="终汇", goal="终汇", depends_on=["d1", "d2", "d3"]),
            ],
        )
        t_s2 = time.perf_counter()
        await _make_orch(1).plan_and_execute(goal="菱形串行", session_id="eval", run_id="r_ser2", predefined_plan=diamond_plan)
        ser2_ms = int((time.perf_counter() - t_s2) * 1000)

        t_p2 = time.perf_counter()
        rec_p2 = await _make_orch(3).plan_and_execute(goal="菱形并发", session_id="eval", run_id="r_par2", predefined_plan=diamond_plan)
        par2_ms = int((time.perf_counter() - t_p2) * 1000)
        speedup_diamond = round(ser2_ms / max(1, par2_ms), 2)

        ok_speedup = (
            rec_p1.status == DAGRunStatus.SUCCEEDED
            and rec_p2.status == DAGRunStatus.SUCCEEDED
            and speedup_fanout >= 2.0
            and speedup_diamond >= 1.7
        )
        checks.append(
            {
                "name": "串行 vs 并发 DAG 实测加速比",
                "passed": ok_speedup,
                "score": f"3路扇出 {speedup_fanout}x | 5节点菱形 {speedup_diamond}x",
                "detail": f"扇出 {ser1_ms}ms→{par1_ms}ms；菱形 {ser2_ms}ms→{par2_ms}ms",
            }
        )

        # ---------- 5. 条件跳过正反双分支 ----------
        orch_main = _make_orch(3)
        rec_skip_true = await orch_main.plan_and_execute(
            goal="零高危应跳过",
            session_id="eval",
            run_id="r_sk0",
            predefined_plan=TaskPlan(
                goal="零高危",
                nodes=[
                    PlanNode(node_id="n_chk0", title="检0", goal="检0"),
                    PlanNode(
                        node_id="n_mail0",
                        title="告警0",
                        goal="告警0",
                        depends_on=["n_chk0"],
                        skip_if_upstream_flag="n_chk0.high_risk_count==0",
                    ),
                ],
            ),
        )
        rec_skip_false = await orch_main.plan_and_execute(
            goal="有高危须执行",
            session_id="eval",
            run_id="r_sk2",
            predefined_plan=TaskPlan(
                goal="有高危",
                nodes=[
                    PlanNode(node_id="n_chk2", title="检2", goal="检2"),
                    PlanNode(
                        node_id="n_mail2",
                        title="告警2",
                        goal="告警2",
                        depends_on=["n_chk2"],
                        skip_if_upstream_flag="n_chk2.high_risk_count==0",
                    ),
                ],
            ),
        )
        ok_cond = (
            rec_skip_true.nodes["n_mail0"].status == NodeStatus.SKIPPED
            and runs_counter.get("n_mail0", 0) == 0
            and rec_skip_false.nodes["n_mail2"].status == NodeStatus.SUCCEEDED
            and runs_counter.get("n_mail2", 0) == 1
        )
        checks.append(
            {
                "name": "动态条件跳过正反双分支准确率",
                "passed": ok_cond,
                "score": "2/2 (100.0%)" if ok_cond else "FAIL",
                "detail": "high_risk=0 自动 SKIPPED，high_risk=2 正常执行",
            }
        )

        # ---------- 6. 局部 Replan 恢复且上游零重跑 ----------
        rec_rep = await orch_main.plan_and_execute(
            goal="局部重规划",
            session_id="eval",
            run_id="r_rep",
            predefined_plan=TaskPlan(
                goal="局部重规划",
                nodes=[
                    PlanNode(node_id="n_ok", title="成功前置", goal="前置"),
                    PlanNode(
                        node_id="n_bad",
                        title="失败节点",
                        goal="失败",
                        depends_on=["n_ok"],
                        on_failure=FailurePolicy.REPLAN,
                        max_retries=0,
                    ),
                ],
            ),
        )
        ok_rep = (
            rec_rep.replan_count == 1
            and runs_counter.get("n_ok") == 1
            and rec_rep.nodes["n_recover"].status == NodeStatus.SUCCEEDED
        )
        checks.append(
            {
                "name": "局部 Replan 恢复与上游零重跑",
                "passed": ok_rep,
                "score": f"replan={rec_rep.replan_count}, n_ok 仅跑 {runs_counter.get('n_ok')} 次",
                "detail": "仅替换失败分支，已成功前置节点 0 次重复执行",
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
        # 先测冷启动全跑耗时（串行/3路各跑一次对照）
        t_cold = time.perf_counter()
        await _make_orch(1).plan_and_execute(goal="冷启动重跑", session_id="eval", run_id="r_cold", predefined_plan=ckpt_plan)
        cold_ms = int((time.perf_counter() - t_cold) * 1000)

        # 构造模拟崩溃快照：c1/c2/c3 已成功落盘，仅 c_join 处于中断态
        runs_counter["c1"] = 0
        runs_counter["c2"] = 0
        runs_counter["c3"] = 0
        runs_counter["c_join"] = 0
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
                "score": f"已完成节点重跑 {reexecuted_done}/3 | 续跑提速 {resume_speedup}x",
                "detail": f"冷重跑 {cold_ms}ms vs 断点续跑 {resume_ms}ms（100% 复用已完成黑板）",
            }
        )

        # ---------- 8. 并发 DAG HITL 非阻塞隔离 + edit_and_approve 改参恢复 ----------
        orch_hitl = _make_orch(3, with_guard=True)
        hitl_plan = TaskPlan(
            goal="并行审查与发邮件审批隔离",
            nodes=[
                PlanNode(node_id="h_mail", title="发邮件", goal="发邮件", tool_scopes=["email"]),
                PlanNode(node_id="h_review", title="只读审查", goal="只读审查", tool_scopes=["codex"]),
                PlanNode(node_id="h_join", title="最终总结", goal="总结", depends_on=["h_mail", "h_review"]),
            ],
        )
        rec_wait = await orch_hitl.plan_and_execute(
            goal="并行审批测试",
            session_id="eval_hitl",
            run_id="r_hitl",
            predefined_plan=hitl_plan,
        )
        # 关键验证：h_mail 挂起等待审批，同时同层只读分支 h_review 已不被阻塞直接 SUCCEEDED！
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
                "score": "只读分支 0 阻塞 | 改参精准放行" if ok_hitl else "FAIL",
                "detail": f"审批前发送数=0，改参后实际发往 {sent_mails[0]['to'] if sent_mails else 'none'} 并推进终节点完成",
            }
        )

    passed = sum(1 for c in checks if c["passed"])
    total_ms = int((time.perf_counter() - t0) * 1000)

    report = {
        "suite": "dag_and_hitl",
        "passed": passed,
        "total": len(checks),
        "pass_rate": round(passed / len(checks) * 100, 1),
        "elapsed_ms": total_ms,
        "metrics": {
            "bad_plans_blocked_rate": round(blocked / len(bad_plans) * 100, 1),
            "least_privilege_rate": round(scope_ok / len(scope_cases) * 100, 1),
            "speedup_3way_fanout": speedup_fanout,
            "speedup_5node_diamond": speedup_diamond,
            "fanout_serial_ms": ser1_ms,
            "fanout_parallel_ms": par1_ms,
            "diamond_serial_ms": ser2_ms,
            "diamond_parallel_ms": par2_ms,
            "checkpoint_resume_speedup": resume_speedup,
            "checkpoint_cold_ms": cold_ms,
            "checkpoint_resume_ms": resume_ms,
        },
        "checks": checks,
    }

    if not quiet:
        print(f"=== Lucid 动态 DAG 编排、断点续跑与 HITL 隔离量化评测（共 {len(checks)} 项）===")
        for idx, c in enumerate(checks, 1):
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"[{mark}] #{idx} {c['name']:<24} | {c['score']:<34} | {c['detail']}")
        print("-" * 94)
        print(f"总通过率: {passed}/{len(checks)} ({report['pass_rate']}%) | 总耗时: {total_ms}ms")
    return report


if __name__ == "__main__":
    res = asyncio.run(run_eval())
    if res["passed"] != res["total"]:
        sys.exit(1)
