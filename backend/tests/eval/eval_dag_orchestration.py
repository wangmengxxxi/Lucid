"""Lucid Phase 4A 动态 DAG 多 Agent 编排自动化评测脚本。

运行方式：
    cd backend
    .\\.venv\\Scripts\\python.exe tests/eval/eval_dag_orchestration.py

评测维度（6 项可量化指标）：
1. 规划期能力目录瘦身与防越权隐身（不暴露写记忆/递归工具，仅列在线 MCP 摘要）
2. Kahn 静态拓扑校验 100% 拦截率（循环依赖、超最大深度、非法依赖）
3. 多 Skill 预装 + 多 MCP 最小权限零越权率（审查节点零 email 权限，全节点零写记忆权限）
4. 菱形并行 DAG 真实并发加速效果
5. 动态条件跳过准确率（上游高危数为 0 自动跳过告警分支）
6. 局部 Replan 恢复率与已成功节点零重跑率
"""

import asyncio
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

from lucid.config import WorkspacePaths
from lucid.core import (
    DAGOrchestrator,
    DAGPlanner,
    InMemoryDAGRunStore,
    PlanValidationError,
    SubagentRunner,
    assemble_scoped_tools,
    build_capability_catalog,
    validate_task_plan,
)
from lucid.mcp import ToolDescriptor
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.schemas import DAGRunStatus, FailurePolicy, NodeStatus, PlanNode, RiskLevel, TaskPlan
from lucid.skills import SkillRegistry


async def run_eval() -> None:
    t0 = time.perf_counter()
    results: list[tuple[str, bool, str]] = []

    with tempfile.TemporaryDirectory(prefix="lucid_dag_eval_") as tmp:
        paths = WorkspacePaths(root=Path(tmp) / "workspace")
        paths.ensure_dirs()
        skill_reg = SkillRegistry(paths, seed_defaults=True)
        skill_reg.startup()

        async def _noop(**kwargs: Any) -> str:
            return "ok"

        descs = [
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="query_facts", description="只读查事实"),
                source="builtin",
                raw_name="query_facts",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="upsert_fact", description="写事实"),
                source="builtin",
                raw_name="upsert_fact",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="delegate_dag_plan", description="嵌套编排"),
                source="builtin",
                raw_name="delegate_dag_plan",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="mcp__codex__review", description="只读审查"),
                source="mcp",
                server_name="codex",
                raw_name="review",
            ),
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_noop, name="mcp__email__send_email", description="发邮件"),
                source="mcp",
                server_name="email",
                raw_name="send_email",
                risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
            ),
        ]

        # 指标 1：能力目录瘦身与防越权隐身
        catalog, avail_skills, _ = build_capability_catalog(descs, skill_registry=skill_reg)
        ok1 = (
            "codex" in catalog
            and "daily-code-review" in avail_skills
            and "upsert_fact" not in catalog
            and "delegate_dag_plan" not in catalog
        )
        results.append(("规划期能力目录瘦身与隔离", ok1, f"目录长度 {len(catalog)} 字，含 {len(avail_skills)} 个 Skill"))

        # 指标 2：Kahn 环检测与深度/依赖拦截
        blocked = 0
        bad_plans = [
            TaskPlan(
                goal="环",
                nodes=[
                    PlanNode(node_id="a", title="a", goal="a", depends_on=["b"]),
                    PlanNode(node_id="b", title="b", goal="b", depends_on=["a"]),
                ],
            ),
            TaskPlan(
                goal="过深",
                nodes=[
                    PlanNode(node_id="n1", title="1", goal="1"),
                    PlanNode(node_id="n2", title="2", goal="2", depends_on=["n1"]),
                    PlanNode(node_id="n3", title="3", goal="3", depends_on=["n2"]),
                ],
            ),
            TaskPlan(
                goal="幻觉依赖",
                nodes=[PlanNode(node_id="n1", title="1", goal="1", depends_on=["missing"])],
            ),
        ]
        for bp in bad_plans:
            try:
                validate_task_plan(bp, max_depth=2)
            except PlanValidationError:
                blocked += 1
        ok2 = blocked == len(bad_plans)
        results.append(("静态无环/深度/依赖拦截", ok2, f"拦截 {blocked}/{len(bad_plans)} 个非法计划"))

        # 指标 3：多 Skill + 多 MCP 最小权限零越权
        review_node = PlanNode(
            node_id="n_rev",
            title="审查",
            goal="只读审查",
            skills=["daily-code-review"],
            tool_scopes=["codex"],
        )
        scoped = {d.name for d in assemble_scoped_tools(review_node, descs, skill_registry=skill_reg)}
        ok3 = (
            "mcp__codex__review" in scoped
            and "mcp__email__send_email" not in scoped
            and "upsert_fact" not in scoped
            and "delegate_dag_plan" not in scoped
        )
        results.append(("多 Skill/MCP 最小权限零越权", ok3, f"授权工具数={len(scoped)}"))

        # 指标 4/5/6：并发提速 + 条件跳过 + 局部 Replan 零重跑
        runs_counter: dict[str, int] = {}

        class _EvalLLM(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "eval-dag-llm"

            def bind_tools(self, tools: Any, **kwargs: Any) -> "_EvalLLM":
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
                                            "rationale": "替换失败节点",
                                            "nodes": [
                                                {
                                                    "node_id": "n_recover",
                                                    "title": "替代节点",
                                                    "goal": "恢复执行",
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
                for key in ("n_p1", "n_p2", "n_join", "n_check", "n_mail", "n_ok", "n_bad", "n_recover"):
                    if f"`{key}`" in sys_t:
                        runs_counter[key] = runs_counter.get(key, 0) + 1
                        if key in ("n_p1", "n_p2"):
                            await asyncio.sleep(0.12)
                            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{key} ok"))])
                        if key == "n_check":
                            return ChatResult(
                                generations=[
                                    ChatGeneration(
                                        message=AIMessage(content='0高危 <!-- FLAGS: {"high_risk_count": 0} -->')
                                    )
                                ]
                            )
                        if key == "n_bad":
                            raise RuntimeError("boom")
                        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"{key} done"))])
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

        llm = _EvalLLM()
        orch = DAGOrchestrator(
            planner=DAGPlanner(llm_resolver=lambda: llm),
            subagent_runner=SubagentRunner(
                llm_resolver=lambda: llm,
                tools_provider=lambda: [],
                event_bus=EventBus(),
                audit_store=InMemoryAuditStore(),
            ),
            dag_store=InMemoryDAGRunStore(),
            tools_provider=lambda: [],
            max_concurrency=3,
            max_replans=2,
        )

        # 指标 4：并发加速
        t_par = time.perf_counter()
        rec_par = await orch.plan_and_execute(
            goal="并行测试",
            session_id="eval",
            run_id="r_par",
            predefined_plan=TaskPlan(
                goal="并行测试",
                nodes=[
                    PlanNode(node_id="n_p1", title="P1", goal="P1"),
                    PlanNode(node_id="n_p2", title="P2", goal="P2"),
                    PlanNode(node_id="n_join", title="汇总", goal="汇总", depends_on=["n_p1", "n_p2"]),
                ],
            ),
        )
        par_ms = int((time.perf_counter() - t_par) * 1000)
        ok4 = rec_par.status == DAGRunStatus.SUCCEEDED and par_ms < 220
        results.append(("菱形并行 DAG 真实并发加速", ok4, f"2×120ms 并行总耗时={par_ms}ms"))

        # 指标 5：条件跳过
        rec_skip = await orch.plan_and_execute(
            goal="条件跳过",
            session_id="eval",
            run_id="r_skip",
            predefined_plan=TaskPlan(
                goal="条件跳过",
                nodes=[
                    PlanNode(node_id="n_check", title="检查", goal="检查"),
                    PlanNode(
                        node_id="n_mail",
                        title="告警邮件",
                        goal="发邮件",
                        depends_on=["n_check"],
                        skip_if_upstream_flag="n_check.high_risk_count==0",
                    ),
                ],
            ),
        )
        ok5 = rec_skip.nodes["n_mail"].status == NodeStatus.SKIPPED and runs_counter.get("n_mail", 0) == 0
        results.append(("动态条件跳过准确率", ok5, f"n_mail={rec_skip.nodes['n_mail'].status.value}"))

        # 指标 6：局部 Replan 恢复且零重跑
        rec_rep = await orch.plan_and_execute(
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
        ok6 = (
            rec_rep.replan_count == 1
            and runs_counter.get("n_ok") == 1
            and rec_rep.nodes["n_recover"].status == NodeStatus.SUCCEEDED
        )
        results.append(
            ("局部 Replan 恢复与零重跑", ok6, f"replan={rec_rep.replan_count}, n_ok执行次数={runs_counter.get('n_ok')}")
        )

    passed = sum(1 for _, ok, _ in results if ok)
    total_ms = int((time.perf_counter() - t0) * 1000)

    print(f"=== Lucid Phase 4A 动态 DAG 多 Agent 编排自动化评测（共 {len(results)} 项）===")
    for idx, (name, ok, detail) in enumerate(results, 1):
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] #{idx} {name:<18} | {detail}")
    print("-" * 74)
    print(f"总通过率: {passed}/{len(results)} ({passed / len(results) * 100:.1f}%) | 总耗时: {total_ms}ms")
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_eval())
