"""动态 DAG 规划器（Planner）：规划期能力目录聚合、Kahn 无环与深度静态校验、规划自修复与局部 Replan。"""

from collections import defaultdict, deque
import json
import logging
import re
from typing import Any, Callable, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from lucid.mcp import ToolDescriptor
from lucid.schemas import FailurePolicy, PlanNode, RiskLevel, SubagentResult, TaskPlan
from lucid.skills import SkillRegistry

logger = logging.getLogger("lucid.core.planner")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

# 禁止暴露给子 Agent 的写记忆/递归编排工具
_SUBAGENT_FORBIDDEN_TOOLS = frozenset({"upsert_fact", "delete_fact", "delegate_dag_plan"})

_PLANNER_SYSTEM_PROMPT = """你是 Lucid 的动态任务规划器（Planner）。你的职责是将用户的复杂任务拆解为一个清晰、可执行、无环的有向无环图（DAG）。

【严格输出格式】
仅输出一个合法 JSON 对象，字段如下：
{
  "rationale": "一句话说明拆解思路与并行策略",
  "nodes": [
    {
      "node_id": "n1_short_english_id",
      "title": "简短中文标题",
      "goal": "明确该子 Agent 的职责、输入要求与期望产出（如需要下游条件判断，要求其输出结构化 flags）",
      "depends_on": [],
      "skills": ["可选：仅填写可用 Skill 目录中的名称，最多 2 个"],
      "tool_scopes": ["可选：最小权限白名单，仅填写该节点必需的 MCP 服务名或工具名"],
      "input_refs": ["可选：仅填写需要读取其黑板产出的上游 node_id，严禁填写文件路径或文件名；无上游引用时留空 []"],
      "skip_if_upstream_flag": null,
      "on_failure": "retry | skip_degrade | fail_fast | replan",
      "max_retries": 1
    }
  ]
}

【核心编排原则】
1. 无依赖的子任务必须设置 `depends_on: []` 以便并发执行；有数据依赖的汇总/汇报任务放到下游。
2. **最小权限原则**：每个节点的 `tool_scopes` 只给它完成本职必需的服务！例如只读代码审查节点只给 `["codex"]`，绝不给 `["email"]`；邮件起草/汇报放在独立下游节点。
3. **多 Skill 精准挂载**：仅在节点任务匹配目录中的 Skill 时填入 `skills`（最多 2 个），系统会自动预装完整 SOP。
4. 节点总数必须精简（不超过上限），避免过度拆分造成无谓开销。
5. 若某下游通知/修复节点仅在上游发现问题时才执行，可设置 `skip_if_upstream_flag`（如 `"n1_review.high_risk_count==0"`）。
"""

_REPLAN_SYSTEM_PROMPT = """你是 Lucid 的动态局部重规划器（Local Replanner）。
某个 DAG 节点在执行时失败或触发了重规划。请仅针对**尚未成功完成的后续分支**给出修正方案。

【绝对铁律】
1. 以下已成功节点的 `node_id` 及其结果已固化在黑板中，**严禁修改或重复放入新计划**；新节点可通过 `depends_on` 引用这些已成功节点 ID。
2. 仅输出合法 JSON：{"rationale": "局部重规划原因与替代方案", "nodes": [仅包含替代/新增的待执行节点]}。
3. 严禁形成循环依赖，严禁引用不存在的 Skill 或 MCP 服务。
"""


class PlanValidationError(ValueError):
    """DAG 计划静态校验失败异常（环、超预算、非法依赖或越界）。"""


def _extract_json_dict(raw_text: str) -> Optional[dict[str, Any]]:
    text = raw_text.strip()
    if not text:
        return None
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def build_capability_catalog(
    descriptors: Sequence[ToolDescriptor],
    *,
    skill_registry: Optional[SkillRegistry] = None,
) -> tuple[str, set[str], set[str]]:
    """构造规划期极简能力目录（仅列在线 MCP Server 摘要 + Skill 目录，避免塞入全量 Tool Schema）。

    返回 (catalog_text, available_skills, available_scopes)。
    """
    mcp_by_server: dict[str, list[ToolDescriptor]] = defaultdict(list)
    builtin_readonly: list[ToolDescriptor] = []
    available_scopes: set[str] = set()

    for desc in descriptors:
        if desc.name in _SUBAGENT_FORBIDDEN_TOOLS or desc.raw_name in _SUBAGENT_FORBIDDEN_TOOLS:
            continue
        if desc.source == "mcp":
            server = desc.server_name or "unknown"
            mcp_by_server[server].append(desc)
            available_scopes.add(server.lower())
            available_scopes.add(desc.raw_name.lower())
            available_scopes.add(desc.name.lower())
        elif desc.source == "builtin":
            builtin_readonly.append(desc)
            available_scopes.add(desc.name.lower())

    lines: list[str] = ["【当前可用外部 MCP 服务摘要（仅列健康在线服务）】"]
    if mcp_by_server:
        for server, items in sorted(mcp_by_server.items()):
            tool_tags = [
                f"{d.raw_name}({'CONFIRM副作用' if d.risk_level == RiskLevel.EXTERNAL_SIDE_EFFECT else 'AUTO只读'})"
                for d in items
            ]
            lines.append(f"- `{server}`: {', '.join(tool_tags)}")
    else:
        lines.append("- （当前无已连接的外部 MCP 服务）")

    if builtin_readonly:
        names = ", ".join(d.name for d in builtin_readonly)
        lines.append(f"\n【子 Agent 默认可用的只读内置工具】\n- {names}")

    available_skills: set[str] = set()
    lines.append("\n【可用技能手册目录（Skill）】")
    if skill_registry is not None:
        enabled = [m for m in skill_registry.list_skills() if m.enabled]
        if enabled:
            for meta in enabled:
                available_skills.add(meta.name)
                rec = f" | 推荐服务：{', '.join(meta.recommended_tools)}" if meta.recommended_tools else ""
                lines.append(f"- `{meta.name}`: {meta.description}{rec}")
        else:
            lines.append("- （暂无已启用的 Skill）")
    else:
        lines.append("- （未启用 Skill 注册中心）")

    return "\n".join(lines), available_skills, available_scopes


def validate_task_plan(
    plan: TaskPlan,
    *,
    available_skills: Optional[set[str]] = None,
    available_scopes: Optional[set[str]] = None,
    existing_completed_ids: Optional[set[str]] = None,
    max_nodes: int = 8,
    max_depth: int = 4,
    max_skills_per_node: int = 2,
    strict_capabilities: bool = False,
) -> tuple[list[str], int]:
    """对 TaskPlan 执行严格静态校验：唯一性、Kahn 无环拓扑、最大深度、预算护栏与能力白名单。

    返回 (topo_order, computed_max_depth)。校验不通过抛出 PlanValidationError。
    """
    if not plan.nodes:
        raise PlanValidationError("DAG 计划不能为空，至少需要包含 1 个节点。")
    if len(plan.nodes) > max_nodes:
        raise PlanValidationError(f"DAG 节点数 {len(plan.nodes)} 超过上限 {max_nodes}。")

    completed_ext = set(existing_completed_ids or set())
    node_map: dict[str, PlanNode] = {}
    for node in plan.nodes:
        nid = node.node_id.strip()
        if not nid:
            raise PlanValidationError("存在空 node_id。")
        if nid in node_map:
            raise PlanValidationError(f"存在重复节点 ID：`{nid}`。")
        node_map[nid] = node

    # 校验依赖存在性、自环与能力合法性
    in_degree: dict[str, int] = {nid: 0 for nid in node_map}
    dependents: dict[str, list[str]] = defaultdict(list)

    for nid, node in node_map.items():
        seen_dep: set[str] = set()
        clean_deps: list[str] = []
        for dep in node.depends_on:
            dep_id = dep.strip()
            if not dep_id or dep_id in seen_dep:
                continue
            if dep_id == nid:
                raise PlanValidationError(f"节点 `{nid}` 不能依赖自身。")
            if dep_id not in node_map and dep_id not in completed_ext:
                raise PlanValidationError(f"节点 `{nid}` 引用了不存在的前置依赖 `{dep_id}`。")
            seen_dep.add(dep_id)
            clean_deps.append(dep_id)
            if dep_id in node_map:
                in_degree[nid] += 1
                dependents[dep_id].append(nid)
        node.depends_on = clean_deps

        # 校验 input_refs 存在性，防止引用不存在的幻觉节点黑板
        clean_refs: list[str] = []
        for ref in node.input_refs:
            ref_id = ref.strip()
            if not ref_id or ref_id in clean_refs:
                continue
            if ref_id == nid:
                raise PlanValidationError(f"节点 `{nid}` 的 input_refs 不能引用自身。")
            if ref_id not in node_map and ref_id not in completed_ext:
                raise PlanValidationError(f"节点 `{nid}` 的 input_refs 引用了不存在的节点 `{ref_id}`。")
            clean_refs.append(ref_id)
        node.input_refs = clean_refs

        # 校验 Skill 列表与每节点上限
        dedup_skills = list(dict.fromkeys(s.strip() for s in node.skills if s and s.strip()))
        if available_skills is not None:
            unknown_skills = [s for s in dedup_skills if s not in available_skills]
            if unknown_skills and strict_capabilities:
                raise PlanValidationError(f"节点 `{nid}` 引用了不存在或已禁用的 Skill：{unknown_skills}")
            dedup_skills = [s for s in dedup_skills if s in available_skills]
        if len(dedup_skills) > max_skills_per_node:
            if strict_capabilities:
                raise PlanValidationError(
                    f"节点 `{nid}` 声明的 Skill 数量（{len(dedup_skills)}）超过单节点上限 {max_skills_per_node}。"
                )
            dedup_skills = dedup_skills[:max_skills_per_node]
        node.skills = dedup_skills

        # 校验 tool_scopes 白名单（永远剔除写记忆与递归编排工具）
        clean_scopes = [
            sc.strip()
            for sc in node.tool_scopes
            if sc and sc.strip() and sc.strip().lower() not in _SUBAGENT_FORBIDDEN_TOOLS
        ]
        if available_scopes is not None:
            unknown_scopes = [sc for sc in clean_scopes if sc.lower() not in available_scopes]
            if unknown_scopes and strict_capabilities:
                raise PlanValidationError(f"节点 `{nid}` 引用了不可用的工具范围：{unknown_scopes}")
            clean_scopes = [sc for sc in clean_scopes if sc.lower() in available_scopes]
        node.tool_scopes = list(dict.fromkeys(clean_scopes))

    # Kahn 算法拓扑排序 + 无环检测 + 最长关键路径深度计算
    queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
    topo_order: list[str] = []
    depth: dict[str, int] = {nid: 1 for nid in queue}

    while queue:
        cur = queue.popleft()
        topo_order.append(cur)
        for nxt in dependents.get(cur, []):
            depth[nxt] = max(depth.get(nxt, 1), depth[cur] + 1)
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(node_map):
        cyclic = sorted(nid for nid, deg in in_degree.items() if deg > 0)
        raise PlanValidationError(f"DAG 存在循环依赖，涉及节点：{', '.join(cyclic)}")

    computed_max_depth = max(depth.values(), default=1)
    if computed_max_depth > max_depth:
        raise PlanValidationError(f"DAG 关键路径深度 {computed_max_depth} 超过上限 {max_depth}。")

    return topo_order, computed_max_depth


def _parse_plan_from_dict(data: dict[str, Any], *, goal: str, replan_count: int = 0) -> TaskPlan:
    raw_nodes = data.get("nodes") or []
    if not isinstance(raw_nodes, list):
        raise PlanValidationError("Planner 返回的 nodes 不是列表。")

    nodes: list[PlanNode] = []
    for idx, item in enumerate(raw_nodes, start=1):
        if not isinstance(item, dict):
            continue
        node_id = str(item.get("node_id") or f"n{idx}").strip()
        title = str(item.get("title") or f"子任务 {idx}").strip()[:120]
        node_goal = str(item.get("goal") or goal).strip()[:2000]
        deps = [str(d).strip() for d in (item.get("depends_on") or []) if str(d).strip()]
        skills = [str(s).strip() for s in (item.get("skills") or []) if str(s).strip()]
        scopes = [str(t).strip() for t in (item.get("tool_scopes") or []) if str(t).strip()]
        refs = [str(r).strip() for r in (item.get("input_refs") or []) if str(r).strip()]
        skip_expr = item.get("skip_if_upstream_flag")
        skip_str = str(skip_expr).strip() if skip_expr else None
        raw_fail = str(item.get("on_failure") or "retry").strip().lower()
        try:
            on_failure = FailurePolicy(raw_fail)
        except ValueError:
            on_failure = FailurePolicy.RETRY
        try:
            max_retries = max(0, min(3, int(item.get("max_retries", 1))))
        except (TypeError, ValueError):
            max_retries = 1
        nodes.append(
            PlanNode(
                node_id=node_id,
                title=title,
                goal=node_goal,
                depends_on=deps,
                skills=skills,
                tool_scopes=scopes,
                input_refs=refs,
                skip_if_upstream_flag=skip_str,
                on_failure=on_failure,
                max_retries=max_retries,
            )
        )

    return TaskPlan(
        goal=goal,
        rationale=str(data.get("rationale") or "").strip()[:1000],
        nodes=nodes,
        replan_count=replan_count,
    )


def _build_deterministic_fallback_plan(
    goal: str,
    *,
    available_skills: set[str],
    available_scopes: set[str],
    skill_registry: Optional[SkillRegistry],
) -> TaskPlan:
    """当 LLM 无法输出 JSON（如离线/替身测试）时，基于触发词生成清晰可控的最小权限安全回退 DAG。"""
    low = goal.lower()
    parallel_nodes: list[PlanNode] = []

    if any(k in low for k in ("审查", "code review", "codex", "diff")):
        skills = ["daily-code-review"] if "daily-code-review" in available_skills else []
        scopes = [s for s in ("codex", "antigravity") if s in available_scopes]
        parallel_nodes.append(
            PlanNode(
                node_id="n1_code_review",
                title="只读代码审查",
                goal=f"针对目标执行只读代码审查并按高危/建议/结论输出：{goal}",
                skills=skills,
                tool_scopes=scopes,
                on_failure=FailurePolicy.RETRY,
            )
        )

    if any(k in low for k in ("搜索", "搜一下", "调研", "查资料", "cve", "最新版本", "网页")):
        skills = ["web-research"] if "web-research" in available_skills else []
        scopes = [s for s in ("web_search",) if s in available_scopes]
        parallel_nodes.append(
            PlanNode(
                node_id="n2_web_research",
                title="联网深度调研",
                goal=f"针对目标执行多步联网检索与核验：{goal}",
                skills=skills,
                tool_scopes=scopes,
                on_failure=FailurePolicy.RETRY,
            )
        )

    need_email = any(k in low for k in ("邮件", "草稿", "发给", "汇报")) and "email" in available_scopes

    if not parallel_nodes:
        # 兜底单节点：匹配任意命中的 Skill 触发词
        matched_skills: list[str] = []
        matched_scopes: list[str] = []
        if skill_registry is not None:
            for meta in skill_registry.list_skills():
                if meta.enabled and any(tr.lower() in low for tr in meta.triggers):
                    matched_skills.append(meta.name)
                    for rt in meta.recommended_tools:
                        if rt.lower() in available_scopes:
                            matched_scopes.append(rt)
                    break
        parallel_nodes.append(
            PlanNode(
                node_id="n1_execute",
                title="专项任务执行",
                goal=goal,
                skills=matched_skills[:1],
                tool_scopes=matched_scopes,
                on_failure=FailurePolicy.RETRY,
            )
        )

    nodes = list(parallel_nodes)
    upstream_ids = [n.node_id for n in parallel_nodes]

    if need_email:
        nodes.append(
            PlanNode(
                node_id="n_email_draft",
                title="汇总并起草汇报邮件",
                goal="汇总上游执行结论并起草清晰邮件草稿（未授权前严禁直接发送）。",
                depends_on=upstream_ids,
                tool_scopes=["email"],
                on_failure=FailurePolicy.SKIP_DEGRADE,
            )
        )
    elif len(parallel_nodes) > 1:
        nodes.append(
            PlanNode(
                node_id="n_synthesize",
                title="综合对比与最终结论",
                goal="整合全部上游并行分支的结论与关键依据，输出结构化最终报告。",
                depends_on=upstream_ids,
                tool_scopes=[],
                on_failure=FailurePolicy.RETRY,
            )
        )

    return TaskPlan(
        goal=goal,
        rationale="基于任务意图与最小权限原则生成并行拆解与汇总计划",
        nodes=nodes,
    )


class DAGPlanner:
    """负责调用 LLM 规划动态 DAG、执行静态校验自修复以及故障后的有界局部 Replan。"""

    def __init__(
        self,
        *,
        llm_resolver: Callable[[], BaseChatModel],
        max_nodes: int = 8,
        max_depth: int = 4,
        max_skills_per_node: int = 2,
    ) -> None:
        self._llm_resolver = llm_resolver
        self._max_nodes = max_nodes
        self._max_depth = max_depth
        self._max_skills_per_node = max_skills_per_node

    async def create_plan(
        self,
        *,
        goal: str,
        descriptors: Sequence[ToolDescriptor],
        skill_registry: Optional[SkillRegistry] = None,
        context_summary: str = "",
        recalled_memory: str = "",
    ) -> tuple[TaskPlan, list[str], int, str]:
        """生成并静态校验合法 TaskPlan，返回 (plan, topo_order, max_depth, capability_catalog)。"""
        catalog, available_skills, available_scopes = build_capability_catalog(
            descriptors, skill_registry=skill_registry
        )
        user_prompt_parts = [
            f"【总体目标】\n{goal.strip()}",
            f"【预算限制】最多 {self._max_nodes} 个节点，最大拓扑深度 {self._max_depth}，单节点最多 {self._max_skills_per_node} 个 Skill。",
            catalog,
        ]
        if recalled_memory.strip():
            user_prompt_parts.append(f"【相关长期记忆（只读背景）】\n{recalled_memory.strip()}")
        if context_summary.strip():
            user_prompt_parts.append(f"【近期上下文摘要】\n{context_summary.strip()}")
        user_prompt = "\n\n".join(user_prompt_parts)

        last_error = ""
        for attempt in range(2):
            prompt_text = user_prompt
            if last_error:
                prompt_text += f"\n\n【上一次规划校验失败，请修正】\n{last_error}\n请重新输出严格合法 JSON："
            try:
                llm = self._llm_resolver()
                resp = await llm.ainvoke(
                    [SystemMessage(content=_PLANNER_SYSTEM_PROMPT), HumanMessage(content=prompt_text)]
                )
                raw = resp.content if isinstance(resp.content, str) else str(resp.content)
                parsed = _extract_json_dict(raw)
                if parsed is None:
                    break  # 非 JSON 响应（常见于离线/替身模型），直接走确定性回退
                plan = _parse_plan_from_dict(parsed, goal=goal)
                topo, depth = validate_task_plan(
                    plan,
                    available_skills=available_skills,
                    available_scopes=available_scopes,
                    max_nodes=self._max_nodes,
                    max_depth=self._max_depth,
                    max_skills_per_node=self._max_skills_per_node,
                    strict_capabilities=False,
                )
                return plan, topo, depth, catalog
            except PlanValidationError as exc:
                last_error = str(exc)
                logger.warning("Planner 第 %d 次规划未通过静态校验：%s", attempt + 1, last_error)
            except Exception as exc:
                logger.warning("Planner LLM 调用异常，切换确定性回退计划：%s", exc)
                break

        fallback = _build_deterministic_fallback_plan(
            goal,
            available_skills=available_skills,
            available_scopes=available_scopes,
            skill_registry=skill_registry,
        )
        topo, depth = validate_task_plan(
            fallback,
            available_skills=available_skills,
            available_scopes=available_scopes,
            max_nodes=self._max_nodes,
            max_depth=self._max_depth,
            max_skills_per_node=self._max_skills_per_node,
            strict_capabilities=False,
        )
        return fallback, topo, depth, catalog

    async def replan(
        self,
        *,
        original_plan: TaskPlan,
        completed_results: dict[str, SubagentResult],
        failed_node: PlanNode,
        failure_error: str,
        remaining_nodes: Sequence[PlanNode],
        descriptors: Sequence[ToolDescriptor],
        skill_registry: Optional[SkillRegistry] = None,
    ) -> Optional[TaskPlan]:
        """故障后执行局部 Replan：锁定已成功节点，仅生成替代/修正后的剩余待执行节点并重新校验。"""
        catalog, available_skills, available_scopes = build_capability_catalog(
            descriptors, skill_registry=skill_registry
        )
        completed_ids = set(completed_results.keys())
        completed_summary = "\n".join(
            f"- {nid}: status={res.status.value}, summary={res.summary[:200]}"
            for nid, res in completed_results.items()
        ) or "（无）"
        remaining_json = json.dumps([n.model_dump(mode="json") for n in remaining_nodes], ensure_ascii=False)

        prompt = (
            f"【总体目标】{original_plan.goal}\n\n"
            f"【已固化完成节点（禁止重复生成或修改）】\n{completed_summary}\n\n"
            f"【触发重规划的失败节点】\nnode_id={failed_node.node_id}, title={failed_node.title}, error={failure_error}\n\n"
            f"【原剩余待执行节点】\n{remaining_json}\n\n"
            f"{catalog}\n\n"
            "请输出修正后的剩余待执行节点 JSON："
        )
        try:
            llm = self._llm_resolver()
            resp = await llm.ainvoke(
                [SystemMessage(content=_REPLAN_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            parsed = _extract_json_dict(raw)
            if parsed is None:
                return None

            patch_plan = _parse_plan_from_dict(
                parsed,
                goal=original_plan.goal,
                replan_count=original_plan.replan_count + 1,
            )
            # 剔除误放回的已完成节点，防止重跑
            patch_plan.nodes = [n for n in patch_plan.nodes if n.node_id not in completed_ids]
            if not patch_plan.nodes:
                return None

            validate_task_plan(
                patch_plan,
                available_skills=available_skills,
                available_scopes=available_scopes,
                existing_completed_ids=completed_ids,
                max_nodes=max(1, self._max_nodes - len(completed_ids)),
                max_depth=self._max_depth,
                max_skills_per_node=self._max_skills_per_node,
                strict_capabilities=False,
            )
            return patch_plan
        except Exception as exc:
            logger.warning("局部 Replan 失败或未通过静态校验，将维持降级收敛：%s", exc)
            return None
