"""动态 DAG 事件驱动并发调度引擎（支持条件跳过、自动重试、降级、有界局部 Replan 与主管家自升维工具）。"""

import asyncio
from contextlib import suppress
from datetime import datetime, timezone
import logging
import re
import time
from typing import Any, Callable, Optional, Sequence
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from lucid.mcp import ToolDescriptor
from lucid.observability import RunEventRecorder
from lucid.schemas import (
    DAGNodeRecord,
    DAGRunRecord,
    DAGRunStatus,
    EventType,
    FailurePolicy,
    NodeStatus,
    PlanNode,
    SubagentResult,
    SubagentTask,
    TaskPlan,
)
from lucid.skills import SkillRegistry

from .dag_store import DAGRunStore
from .planner import DAGPlanner, validate_task_plan
from .subagent import SubagentRunner

logger = logging.getLogger("lucid.core.dag_executor")

_SKIP_EXPR_RE = re.compile(
    r"^\s*([a-zA-Z0-9_-]+)\.([a-zA-Z0-9_]+)\s*(==|!=|<=|>=|<|>)\s*(.+?)\s*$"
)


def _coerce_literal(raw: str) -> Any:
    val = raw.strip().strip("'\"")
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def evaluate_skip_condition(expr: Optional[str], blackboard: dict[str, dict[str, Any]]) -> bool:
    """无 eval 安全解析下游条件跳过表达式，例如 'n1_review.high_risk_count==0'。"""
    if not expr or not expr.strip():
        return False
    match = _SKIP_EXPR_RE.match(expr)
    if not match:
        return False
    ref_node_id, flag_key, op, raw_expected = match.groups()
    entry = blackboard.get(ref_node_id)
    if not isinstance(entry, dict):
        return False
    flags = entry.get("flags")
    if not isinstance(flags, dict) or flag_key not in flags:
        return False

    actual = flags[flag_key]
    expected = _coerce_literal(raw_expected)
    try:
        if op == "==":
            return actual == expected
        if op == "!=":
            return actual != expected
        if op == "<":
            return float(actual) < float(expected)
        if op == "<=":
            return float(actual) <= float(expected)
        if op == ">":
            return float(actual) > float(expected)
        if op == ">=":
            return float(actual) >= float(expected)
    except (TypeError, ValueError):
        return False
    return False


class DAGOrchestrator:
    """协调 Planner、SubagentRunner、共享黑板与 DAGRunStore 的动态任务图执行引擎。"""

    def __init__(
        self,
        *,
        planner: DAGPlanner,
        subagent_runner: SubagentRunner,
        dag_store: DAGRunStore,
        tools_provider: Callable[[], Sequence[ToolDescriptor]],
        skill_registry: Optional[SkillRegistry] = None,
        max_concurrency: int = 3,
        max_replans: int = 2,
    ) -> None:
        self._planner = planner
        self._subagent = subagent_runner
        self._store = dag_store
        self._tools_provider = tools_provider
        self._skill_registry = skill_registry
        self._max_concurrency = max(1, max_concurrency)
        self._max_replans = max(0, max_replans)

    async def preview_plan(
        self,
        *,
        goal: str,
        context_summary: str = "",
        recalled_memory: str = "",
    ) -> tuple[TaskPlan, list[str], int, str]:
        """仅生成并校验 DAG 计划不执行，供调试与评测使用。"""
        descriptors = list(self._tools_provider())
        return await self._planner.create_plan(
            goal=goal,
            descriptors=descriptors,
            skill_registry=self._skill_registry,
            context_summary=context_summary,
            recalled_memory=recalled_memory,
        )

    async def plan_and_execute(
        self,
        *,
        goal: str,
        session_id: str,
        run_id: str,
        recorder: Optional[RunEventRecorder] = None,
        context_summary: str = "",
        recalled_memory: str = "",
        memory_scope: Optional[str] = None,
        predefined_plan: Optional[TaskPlan] = None,
        steer_notes: Optional[list[str]] = None,
        workspace_path: Optional[str] = None,
    ) -> DAGRunRecord:
        """端到端规划（或执行预定义计划）并并发推进整个 DAG，实时落盘轨迹与发射透明事件。"""
        t_start = time.perf_counter()
        descriptors = list(self._tools_provider())

        if predefined_plan is not None:
            plan = predefined_plan.model_copy(deep=True)
            topo_order, max_depth = validate_task_plan(
                plan,
                max_nodes=self._planner._max_nodes,
                max_depth=self._planner._max_depth,
                max_skills_per_node=self._planner._max_skills_per_node,
            )
        else:
            plan, topo_order, max_depth, _ = await self._planner.create_plan(
                goal=goal,
                descriptors=descriptors,
                skill_registry=self._skill_registry,
                context_summary=context_summary,
                recalled_memory=recalled_memory,
            )

        dag_run_id = f"dag_{uuid4().hex[:12]}"
        node_records: dict[str, DAGNodeRecord] = {
            n.node_id: DAGNodeRecord(
                node_id=n.node_id,
                title=n.title,
                goal=n.goal,
                depends_on=list(n.depends_on),
                skills=list(n.skills),
                tool_scopes=list(n.tool_scopes),
                status=NodeStatus.PENDING,
            )
            for n in plan.nodes
        }
        record = DAGRunRecord(
            dag_run_id=dag_run_id,
            session_id=session_id,
            run_id=run_id,
            goal=goal,
            status=DAGRunStatus.RUNNING,
            plan=plan,
            nodes=node_records,
            blackboard={},
            replan_count=0,
        )
        await self._store.save(record)

        if recorder is not None:
            await recorder.emit(
                event_type=EventType.DAG_PLAN_CREATED,
                summary=f"DAG 规划完成：{len(plan.nodes)} 个节点（最大深度 {max_depth}），思路：{plan.rationale or '按依赖并行推进'}",
                payload={
                    "dag_run_id": dag_run_id,
                    "plan_id": plan.plan_id,
                    "topo_order": topo_order,
                    "max_depth": max_depth,
                    "nodes": [
                        {
                            "node_id": n.node_id,
                            "title": n.title,
                            "depends_on": n.depends_on,
                            "skills": n.skills,
                            "tool_scopes": n.tool_scopes,
                            "skip_if_upstream_flag": n.skip_if_upstream_flag,
                            "on_failure": n.on_failure.value,
                        }
                        for n in plan.nodes
                    ],
                },
            )

        # 事件驱动并发拓扑调度循环（与 resume_after_approval / resume_interrupted_dag 复用同一调度核心）
        await self._drive_execution(
            record=record,
            recorder=recorder,
            recalled_memory=recalled_memory,
            memory_scope=memory_scope,
            t_start=t_start,
            steer_notes=steer_notes,
            workspace_path=workspace_path,
        )
        return record

    async def resume_interrupted_dag(
        self,
        *,
        dag_run_id: str,
        recorder: Optional[RunEventRecorder] = None,
        steer_notes: Optional[list[str]] = None,
        memory_scope: Optional[str] = None,
        workspace_path: Optional[str] = None,
    ) -> Optional[DAGRunRecord]:
        """从中断/失败的持久化 DAG 快照断点续跑：保留所有已完成节点的黑板与产物，仅重跑未完成分支。"""
        record = await self._store.get(dag_run_id)
        if record is None:
            return None

        reused_nodes: list[str] = []
        reset_nodes: list[str] = []
        for nid, nrec in record.nodes.items():
            if nrec.status in (NodeStatus.SUCCEEDED, NodeStatus.SKIPPED, NodeStatus.WAITING_APPROVAL):
                reused_nodes.append(nid)
            else:
                # 将中断时卡在 running/ready/failed 的节点重置为 pending 以重新调度
                nrec.status = NodeStatus.PENDING
                nrec.error = None
                nrec.completed_at = None
                reset_nodes.append(nid)

        record.status = DAGRunStatus.RUNNING
        await self._store.save(record)

        if recorder is not None:
            await recorder.emit(
                event_type=EventType.SYSTEM_ACTION,
                summary=(
                    f"从断点续跑动态 DAG `{dag_run_id}`：复用 {len(reused_nodes)} 个已完成节点，"
                    f"继续执行 {len(reset_nodes)} 个待完成节点"
                ),
                payload={
                    "action": "dag_resume_checkpoint",
                    "dag_run_id": dag_run_id,
                    "reused_nodes": reused_nodes,
                    "reset_nodes": reset_nodes,
                },
            )

        t_start = time.perf_counter()
        await self._drive_execution(
            record=record,
            recorder=recorder,
            recalled_memory="",
            memory_scope=memory_scope,
            t_start=t_start,
            base_duration_ms=record.duration_ms or 0,
            steer_notes=steer_notes,
            workspace_path=workspace_path,
        )
        return record

    async def resume_after_approval(
        self,
        *,
        dag_run_id: str,
        node_id: str,
        approval: Any,
        approved: bool,
        exec_status: str = "ok",
        final_args: Optional[dict[str, Any]] = None,
        tool_output: str = "",
        memory_scope: Optional[str] = None,
        workspace_path: Optional[str] = None,
        recorder: Optional[RunEventRecorder] = None,
    ) -> Optional[DAGRunRecord]:
        """从 PG 持久化快照恢复处于 waiting_approval 的 DAG 节点并继续推进全部剩余下游分支。"""
        record = await self._store.get(dag_run_id)
        if record is None:
            return None
        nrec = record.nodes.get(node_id)
        if nrec is None:
            return record

        t_start = time.perf_counter()
        now = datetime.now(timezone.utc)
        nrec.pending_approval_id = None
        nrec.completed_at = now

        if not approved:
            if approval.status.value == "rejected":
                nrec.status = NodeStatus.SKIPPED
                nrec.summary = f"用户拒绝执行 `{approval.tool_name}`：{tool_output}"
            else:
                nrec.status = NodeStatus.FAILED
                nrec.error = tool_output
                nrec.summary = f"审批放行执行失败：{tool_output[:240]}"
        else:
            nrec.status = NodeStatus.SUCCEEDED
            edit_note = "（已按修改后参数执行）" if approval.edited_args is not None else ""
            nrec.summary = f"人工审批放行 `{approval.tool_name}`{edit_note}成功：{' '.join(tool_output.split())[:260]}"

        record.blackboard[node_id] = {
            "status": nrec.status.value,
            "summary": nrec.summary,
            "output": tool_output,
            "artifact_id": nrec.artifact_id,
            "flags": dict(nrec.flags),
            "approved_args": final_args,
            "error": nrec.error,
        }
        record.status = DAGRunStatus.RUNNING
        await self._store.save(record)

        if recorder is not None:
            await recorder.emit(
                event_type=EventType.DAG_NODE_COMPLETED,
                node_id=node_id,
                summary=f"审批裁决完成，子节点 `{node_id}` 状态更新为 `{nrec.status.value}`",
                payload={
                    "dag_run_id": dag_run_id,
                    "node_id": node_id,
                    "approval_id": approval.approval_id,
                    "status": nrec.status.value,
                    "summary": nrec.summary,
                },
            )

        await self._drive_execution(
            record=record,
            recorder=recorder,
            recalled_memory="",
            memory_scope=memory_scope,
            t_start=t_start,
            base_duration_ms=record.duration_ms or 0,
            workspace_path=workspace_path,
        )
        return record

    async def _drive_execution(
        self,
        *,
        record: DAGRunRecord,
        recorder: Optional[RunEventRecorder],
        recalled_memory: str,
        memory_scope: Optional[str],
        t_start: float,
        base_duration_ms: int = 0,
        steer_notes: Optional[list[str]] = None,
        workspace_path: Optional[str] = None,
    ) -> None:
        dag_run_id = record.dag_run_id
        session_id = record.session_id
        run_id = record.run_id
        goal = record.goal

        node_map: dict[str, PlanNode] = {n.node_id: n for n in record.plan.nodes}
        completed_results: dict[str, SubagentResult] = {
            nid: SubagentResult(
                node_id=nid,
                status=r.status,
                summary=r.summary,
                output=str((record.blackboard.get(nid) or {}).get("output", "")),
                artifact_id=r.artifact_id,
                flags=dict(r.flags),
                error=r.error,
                pending_approval_id=r.pending_approval_id,
                attempts=r.attempts,
            )
            for nid, r in record.nodes.items()
            if r.status in (NodeStatus.SUCCEEDED, NodeStatus.FAILED, NodeStatus.SKIPPED, NodeStatus.WAITING_APPROVAL)
        }
        semaphore = asyncio.Semaphore(self._max_concurrency)
        running_tasks: dict[asyncio.Task[SubagentResult], str] = {}
        attempts_by_node: dict[str, int] = {nid: record.nodes[nid].attempts for nid in node_map if nid in record.nodes}
        abort_remaining = False

        async def _run_with_sem(node: PlanNode, attempt: int) -> SubagentResult:
            async with semaphore:
                ref_ids = list(dict.fromkeys([*node.depends_on, *node.input_refs]))
                upstream_payload = {
                    uid: record.blackboard[uid] for uid in ref_ids if uid in record.blackboard
                }
                effective_memory = recalled_memory
                if steer_notes:
                    steer_block = "\n".join(f"- {note}" for note in steer_notes if note.strip())
                    if steer_block:
                        effective_memory = (
                            f"{effective_memory}\n\n【用户在任务运行中途追加的补充/纠偏指令（务必优先遵守）】\n{steer_block}"
                        ).strip()
                task = SubagentTask(
                    dag_run_id=dag_run_id,
                    parent_run_id=run_id,
                    session_id=session_id,
                    node=node,
                    overall_goal=goal,
                    upstream_outputs=upstream_payload,
                    recalled_memory=effective_memory,
                    memory_scope=memory_scope,
                    workspace_path=workspace_path,
                )
                return await self._subagent.run(task, attempt=attempt)

        async def _mark_skipped(nid: str, reason: str) -> None:
            now = datetime.now(timezone.utc)
            rec = record.nodes[nid]
            rec.status = NodeStatus.SKIPPED
            rec.summary = reason
            rec.completed_at = now
            res = SubagentResult(node_id=nid, status=NodeStatus.SKIPPED, summary=reason, duration_ms=0, attempts=0)
            completed_results[nid] = res
            record.blackboard[nid] = {
                "status": NodeStatus.SKIPPED.value,
                "summary": reason,
                "output": "",
                "artifact_id": None,
                "flags": {},
            }
            await self._store.save(record)
            if recorder is not None:
                await recorder.emit(
                    event_type=EventType.DAG_NODE_COMPLETED,
                    node_id=nid,
                    summary=f"节点 `{nid}` 已动态跳过：{reason}",
                    duration_ms=0,
                    payload={"dag_run_id": dag_run_id, "node_id": nid, "status": "skipped", "reason": reason},
                )

        try:
            while True:
                progressed = True
                while progressed:
                    progressed = False
                    for nid, node in list(node_map.items()):
                        nrec = record.nodes[nid]
                        if nrec.status not in (NodeStatus.PENDING, NodeStatus.READY):
                            continue

                        if abort_remaining:
                            await _mark_skipped(nid, "因前序关键节点 fail_fast 中止而跳过")
                            progressed = True
                            continue

                        dep_statuses = [record.nodes[d].status for d in node.depends_on if d in record.nodes]
                        if any(
                            st in (NodeStatus.PENDING, NodeStatus.READY, NodeStatus.RUNNING, NodeStatus.WAITING_APPROVAL)
                            for st in dep_statuses
                        ):
                            continue

                        hard_failed_deps = [
                            d
                            for d in node.depends_on
                            if d in record.nodes
                            and record.nodes[d].status == NodeStatus.FAILED
                            and node_map[d].on_failure != FailurePolicy.SKIP_DEGRADE
                        ]
                        if hard_failed_deps:
                            await _mark_skipped(nid, f"上游关键依赖失败：{', '.join(hard_failed_deps)}")
                            progressed = True
                            continue

                        if node.skip_if_upstream_flag and evaluate_skip_condition(
                            node.skip_if_upstream_flag, record.blackboard
                        ):
                            await _mark_skipped(nid, f"命中条件跳过表达式 `{node.skip_if_upstream_flag}`")
                            progressed = True
                            continue

                        attempts_by_node[nid] = attempts_by_node.get(nid, 0) + 1
                        attempt = attempts_by_node[nid]
                        nrec.status = NodeStatus.RUNNING
                        nrec.attempts = attempt
                        nrec.started_at = datetime.now(timezone.utc)
                        await self._store.save(record)

                        if recorder is not None:
                            await recorder.emit(
                                event_type=EventType.DAG_NODE_STARTED,
                                node_id=nid,
                                summary=f"启动子节点 `{nid}`（{node.title}，第 {attempt} 次尝试）",
                                payload={
                                    "dag_run_id": dag_run_id,
                                    "node_id": nid,
                                    "title": node.title,
                                    "skills": node.skills,
                                    "tool_scopes": node.tool_scopes,
                                    "attempt": attempt,
                                },
                            )

                        t = asyncio.create_task(_run_with_sem(node, attempt))
                        running_tasks[t] = nid
                        progressed = True

                if not running_tasks:
                    break

                done, _ = await asyncio.wait(set(running_tasks.keys()), return_when=asyncio.FIRST_COMPLETED)
                for finished_task in done:
                    nid = running_tasks.pop(finished_task)
                    node = node_map[nid]
                    try:
                        res = finished_task.result()
                    except Exception as exc:
                        res = SubagentResult(
                            node_id=nid,
                            status=NodeStatus.FAILED,
                            error=f"{type(exc).__name__}: {exc}",
                            attempts=attempts_by_node.get(nid, 1),
                        )

                    if (
                        res.status == NodeStatus.FAILED
                        and node.on_failure in (FailurePolicy.RETRY, FailurePolicy.REPLAN)
                        and attempts_by_node.get(nid, 1) <= node.max_retries
                    ):
                        record.nodes[nid].status = NodeStatus.READY
                        record.nodes[nid].error = res.error
                        await self._store.save(record)
                        continue

                    now = datetime.now(timezone.utc)
                    nrec = record.nodes[nid]
                    nrec.status = res.status
                    nrec.summary = res.summary
                    nrec.artifact_id = res.artifact_id
                    nrec.flags = dict(res.flags)
                    nrec.error = res.error
                    nrec.pending_approval_id = res.pending_approval_id
                    nrec.allowed_tools = list(res.allowed_tools)
                    nrec.tools_used = list(res.tools_used)
                    nrec.duration_ms = res.duration_ms
                    if res.status != NodeStatus.WAITING_APPROVAL:
                        nrec.completed_at = now

                    completed_results[nid] = res
                    record.blackboard[nid] = {
                        "status": res.status.value,
                        "summary": res.summary or (res.error or ""),
                        "output": res.output,
                        "artifact_id": res.artifact_id,
                        "flags": dict(res.flags),
                        "pending_approval_id": res.pending_approval_id,
                        "error": res.error,
                    }
                    await self._store.save(record)

                    if recorder is not None:
                        status_label = {
                            NodeStatus.SUCCEEDED: "执行成功",
                            NodeStatus.WAITING_APPROVAL: "暂停等待人工审批",
                            NodeStatus.SKIPPED: "已跳过",
                        }.get(res.status, "执行失败")
                        await recorder.emit(
                            event_type=EventType.DAG_NODE_COMPLETED,
                            node_id=nid,
                            summary=f"子节点 `{nid}` {status_label}（{res.duration_ms}ms）",
                            duration_ms=res.duration_ms,
                            payload={
                                "dag_run_id": dag_run_id,
                                "node_id": nid,
                                "status": res.status.value,
                                "summary": res.summary,
                                "artifact_id": res.artifact_id,
                                "pending_approval_id": res.pending_approval_id,
                                "flags": res.flags,
                                "skills_loaded": res.skills_loaded,
                                "allowed_tools": res.allowed_tools,
                                "tools_used": res.tools_used,
                                "error": res.error,
                            },
                        )

                    if res.status == NodeStatus.FAILED:
                        if node.on_failure == FailurePolicy.FAIL_FAST:
                            abort_remaining = True
                        elif node.on_failure == FailurePolicy.REPLAN and record.replan_count < self._max_replans:
                            remaining = [
                                node_map[rid]
                                for rid, rrec in record.nodes.items()
                                if rrec.status in (NodeStatus.PENDING, NodeStatus.READY)
                            ]
                            patch_plan = await self._planner.replan(
                                original_plan=record.plan,
                                completed_results={
                                    k: v for k, v in completed_results.items() if v.status == NodeStatus.SUCCEEDED
                                },
                                failed_node=node,
                                failure_error=res.error or "节点执行失败",
                                remaining_nodes=remaining,
                                descriptors=list(self._tools_provider()),
                                skill_registry=self._skill_registry,
                            )
                            if patch_plan is not None and patch_plan.nodes:
                                for old_rem in remaining:
                                    await _mark_skipped(old_rem.node_id, "已由局部 Replan 替换为新分支")
                                for new_node in patch_plan.nodes:
                                    if new_node.node_id in record.nodes:
                                        continue
                                    node_map[new_node.node_id] = new_node
                                    attempts_by_node[new_node.node_id] = 0
                                    record.plan.nodes.append(new_node)
                                    record.nodes[new_node.node_id] = DAGNodeRecord(
                                        node_id=new_node.node_id,
                                        title=new_node.title,
                                        goal=new_node.goal,
                                        depends_on=list(new_node.depends_on),
                                        skills=list(new_node.skills),
                                        tool_scopes=list(new_node.tool_scopes),
                                        status=NodeStatus.PENDING,
                                    )
                                record.replan_count += 1
                                record.plan.replan_count = record.replan_count
                                await self._store.save(record)
                                if recorder is not None:
                                    await recorder.emit(
                                        event_type=EventType.DAG_REPLANNED,
                                        node_id=nid,
                                        summary=(
                                            f"触发第 {record.replan_count} 次局部 Replan："
                                            f"新增 {len(patch_plan.nodes)} 个替代节点"
                                        ),
                                        payload={
                                            "dag_run_id": dag_run_id,
                                            "failed_node_id": nid,
                                            "replan_count": record.replan_count,
                                            "rationale": patch_plan.rationale,
                                            "new_nodes": [n.node_id for n in patch_plan.nodes],
                                        },
                                    )
        except asyncio.CancelledError:
            # B2: 外层长任务被取消/超时/停机时，立即终止全部并行中的子 Agent，防止孤儿任务泄漏与继续烧 Token
            pending_tasks = list(running_tasks.keys())
            for task in pending_tasks:
                if not task.done():
                    task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            running_tasks.clear()
            record.duration_ms = base_duration_ms + int((time.perf_counter() - t_start) * 1000)
            with suppress(Exception):
                await self._store.save(record)
            raise

        waiting_cnt = sum(1 for r in record.nodes.values() if r.status == NodeStatus.WAITING_APPROVAL)
        succeeded_cnt = sum(1 for r in record.nodes.values() if r.status == NodeStatus.SUCCEEDED)
        failed_cnt = sum(1 for r in record.nodes.values() if r.status == NodeStatus.FAILED)
        if waiting_cnt > 0:
            record.status = DAGRunStatus.WAITING_APPROVAL
        elif failed_cnt == 0 and succeeded_cnt > 0:
            record.status = DAGRunStatus.SUCCEEDED
        elif succeeded_cnt > 0:
            record.status = DAGRunStatus.PARTIAL_SUCCEEDED
        else:
            record.status = DAGRunStatus.FAILED

        record.duration_ms = base_duration_ms + int((time.perf_counter() - t_start) * 1000)
        record.final_summary = self.format_blackboard_report(record)
        await self._store.save(record)

    @staticmethod
    def format_blackboard_report(record: DAGRunRecord) -> str:
        """将 DAG 黑板执行结论规整为高信息密度汇报文本（供主管家 Aggregator 统一作答）。"""
        lines = [
            f"===== 动态 DAG 执行报告（dag_run_id={record.dag_run_id} | 状态={record.status.value} | 耗时={record.duration_ms or 0}ms）=====",
            f"总体目标：{record.goal}",
        ]
        if record.plan.rationale:
            lines.append(f"规划思路：{record.plan.rationale}")
        lines.append("\n【各节点执行结论】")
        for node in record.plan.nodes:
            nrec = record.nodes.get(node.node_id)
            if nrec is None:
                continue
            art_hint = f" | artifact_id={nrec.artifact_id}" if nrec.artifact_id else ""
            err_hint = f" | 错误={nrec.error}" if nrec.error else ""
            lines.append(
                f"- [{nrec.status.value}] {nrec.node_id}（{nrec.title}，{nrec.duration_ms or 0}ms{art_hint}）："
                f"{nrec.summary or '无输出'}{err_hint}"
            )
            bb = record.blackboard.get(node.node_id) or {}
            full_out = str(bb.get("output") or "").strip()
            if full_out and full_out != nrec.summary:
                lines.append(f"  详细输出：{full_out[:800]}")
        return "\n".join(lines)


class _DelegateDAGArgs(BaseModel):
    goal: str = Field(..., min_length=2, description="需要拆解并行执行的复杂任务完整目标")
    context_summary: str = Field(
        default="",
        description="补充给规划器的对话背景、已知路径/实体等关键上下文",
    )


def create_delegate_dag_tool(orchestrator: DAGOrchestrator) -> BaseTool:
    """生成供主管家在 auto 模式下按需自升维触发动态 DAG 编排的元工具。"""

    async def _delegate_dag_plan(
        goal: str,
        context_summary: str = "",
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        configurable = (config or {}).get("configurable", {})
        session_id = str(configurable.get("thread_id") or "global")
        run_id = str(configurable.get("run_id") or f"run_{uuid4().hex[:10]}")
        recorder: Optional[RunEventRecorder] = configurable.get("recorder")
        turn_context: Optional[dict[str, Any]] = configurable.get("turn_context")
        recalled_memory = str(
            (turn_context or {}).get("memory_block") or configurable.get("_turn_memory_block") or ""
        )
        memory_scope = configurable.get("memory_scope")
        steer_notes = (turn_context or {}).get("steer_notes")
        workspace_path = configurable.get("workspace_path")

        record = await orchestrator.plan_and_execute(
            goal=goal.strip(),
            session_id=session_id,
            run_id=run_id,
            recorder=recorder,
            context_summary=context_summary.strip(),
            recalled_memory=recalled_memory,
            memory_scope=memory_scope,
            steer_notes=steer_notes if isinstance(steer_notes, list) else None,
            workspace_path=workspace_path if isinstance(workspace_path, str) else None,
        )
        if isinstance(turn_context, dict):
            turn_context["dag_run_id"] = record.dag_run_id
            waiting_aprs = [
                n.pending_approval_id
                for n in record.nodes.values()
                if n.pending_approval_id
            ]
            if waiting_aprs:
                pending_list = turn_context.setdefault("pending_approvals", [])
                if isinstance(pending_list, list):
                    pending_list.extend(waiting_aprs)
        dag_run_ids = configurable.get("dag_run_ids")
        if isinstance(dag_run_ids, list):
            dag_run_ids.append(record.dag_run_id)
        return record.final_summary

    return StructuredTool.from_function(
        coroutine=_delegate_dag_plan,
        name="delegate_dag_plan",
        description=(
            "【多步骤/并行复杂任务首选入口】当用户任务包含 2 个以上可并行拆解的子目标、"
            "明确要求“并行拆解/分步执行/多路核查再汇总报告”、或存在多阶段前后依赖时，"
            "优先直接调用此工具交由动态 DAG 多 Agent 编排引擎规划可视化协作图并并发执行，"
            "不要在主对话里手动堆砌多个零散工具。仅日常简单问答或单步查询跳过此工具。"
        ),
        args_schema=_DelegateDAGArgs,
    )
