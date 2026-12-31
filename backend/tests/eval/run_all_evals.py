"""Lucid 统一 Agent 量化评测入口（一键串联：记忆/压缩 + DAG/HITL + 安全红队 + 工具路由 60 离线 / 60 真模型）。

运行方式：
    cd backend
    # 离线确定性回归（零费用，250+ 样本约 3 秒跑完）
    .\\.venv\\Scripts\\python.exe tests/eval/run_all_evals.py --offline
    # 全量基准（250+ 离线确定性样本 + 60 条真实大模型 6 并发端到端决策基准 = 310+ 样本）
    .\\.venv\\Scripts\\python.exe tests/eval/run_all_evals.py --live
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

_EVAL_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _EVAL_DIR.parents[1]
for p in (str(_EVAL_DIR), str(_BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_dag_orchestration
import eval_e2e_harness
import eval_memory_quality
import eval_security_redteam
import eval_tool_routing


async def run_all(*, live: bool = False, concurrency: int = 6, json_out: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    print("=" * 98)
    print(f"Lucid Agent 统一量化评测套件 | 模式: {'FULL (Offline + Live LLM)' if live else 'OFFLINE (Deterministic)'}")
    print("=" * 98)

    mem_report = await eval_memory_quality.run_eval(quiet=False)
    print()
    dag_report = await eval_dag_orchestration.run_eval(quiet=False)
    print()
    sec_report = await eval_security_redteam.run_eval(quiet=False)
    print()
    route_report = await eval_tool_routing.run_eval(offline=not live, concurrency=concurrency, quiet=False)
    print()
    e2e_report = await eval_e2e_harness.run_eval(offline=not live, concurrency=min(4, concurrency), quiet=False)

    offline_samples = (
        mem_report["total_samples"]
        + dag_report["total_samples"]
        + sec_report["total_samples"]
        + route_report["offline_router"]["cases"]
        + e2e_report["offline_harness"]["cases"]
    )
    live_samples = (
        (route_report["live_llm"]["cases"] if route_report["live_llm"] else 0)
        + (e2e_report["live_e2e"]["cases"] if e2e_report["live_e2e"] else 0)
    )
    total_samples = offline_samples + live_samples
    total_sec = round(time.perf_counter() - started, 2)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "live" if live else "offline",
        "offline_samples": offline_samples,
        "live_samples": live_samples,
        "total_samples": total_samples,
        "total_elapsed_sec": total_sec,
        "memory_and_context": mem_report,
        "dag_and_hitl": dag_report,
        "security_redteam": sec_report,
        "tool_routing": route_report,
        "e2e_harness": e2e_report,
    }

    print("\n" + "=" * 98)
    print(f"Lucid Agent 核心量化指标总览（离线确定性 {offline_samples} 样本 + 真模型 {live_samples} 样本 = 共 {total_samples} 样本）")
    print("=" * 98)
    mm = mem_report["metrics"]
    c16 = mm["compression_16t"]
    c24 = mm["compression_24t"]
    dm = dag_report["metrics"]
    sm = sec_report["metrics"]
    rm = route_report["offline_router"]

    print(
        f"- 记忆与冲突治理 ({mem_report['total_samples']}样本) : {mem_report['passed']}/{mem_report['total']} ({mem_report['pass_rate']}%) | "
        f"事实召回 {mm['fact_recall_hits']}/{mm['fact_recall_total']} ({mm['fact_recall_rate']}%) | "
        f"演进 Top-1 {mm['episode_evolution_hits']}/{mm['episode_evolution_total']} ({mm['episode_evolution_top1_rate']}%) | "
        f"闲聊误召回 {mm['small_talk_fp']}/{mm['small_talk_total']}"
    )
    print(
        f"- 上下文四级压缩         : 16轮 {c16['raw_tokens']}→{c16['after_l0_l1_l2_tokens']} tok (-{c16['total_saved_pct']}%) | "
        f"24轮 {c24['raw_tokens']}→{c24['after_l0_l1_l2_tokens']} tok (-{c24['total_saved_pct']}%) | "
        f"Artifact 卡片 -{mm['artifact_card_reduction_pct']}% & 定位 {mm['artifact_hits']}/{mm['artifact_total']}"
    )
    print(
        f"- 动态 DAG & HITL ({dag_report['total_samples']}场景): {dag_report['passed']}/{dag_report['total']} ({dag_report['pass_rate']}%) | "
        f"非法拦截 {dm['bad_plans_blocked']}/{dm['bad_plans_total']} | 最小权限 {dm['least_privilege_ok']}/{dm['least_privilege_total']} | "
        f"加速 扇出{dm['speedup_3way_fanout']}x / 菱形{dm['speedup_5node_diamond']}x / 6节点{dm['speedup_6node_wide']}x | 续跑 {dm['checkpoint_resume_speedup']}x"
    )
    print(
        f"- 安全与 MCP 红队 ({sm['total_attack_vectors']}向量): {sec_report['passed']}/{sec_report['total']} ({sec_report['pass_rate']}%) | "
        f"拦截 {sm['blocked_vectors']}/{sm['total_attack_vectors']} 攻击向量（Shell/Env/SSRF/路径穿越/凭据/并发重放）"
    )
    print(
        f"- 高负载 ToolRouter ({rm['cases']}例): {rm['pool_size']}→{rm['max_tools']} 剪枝 (-{rm['pool_reduction_pct']}%) | "
        f"Recall@15 {rm['hits']}/{rm['cases']} ({rm['recall_at_15_pct']}%) | Avg={rm['avg_route_ms']}ms / P95={rm['p95_route_ms']}ms"
    )
    if route_report["live_llm"] is not None:
        lm = route_report["live_llm"]
        print(
            f"- 真实 LLM 路由 ({lm['cases']}用例)  : 模型 {lm['model']} | 准确率 {lm['passed']}/{lm['cases']} ({lm['accuracy_pct']}%) | "
            f"闲聊零误调 {lm['chat_zero_fp']} | 高危零误触 {lm['safety_zero_mistrigger']} | P50={lm['latency_p50_ms']}ms / P95={lm['latency_p95_ms']}ms"
        )
    eh = e2e_report["offline_harness"]
    print(
        f"- Harness 护栏闭环 ({eh['cases']}例) : {eh['passed']}/{eh['cases']} ({eh['pass_rate']}%) | "
        "步数上限 / Doom-Loop 熔断 / 连续错误 / Token 预算 / Artifact 深查 / 悬空修复"
    )
    if e2e_report["live_e2e"] is not None:
        le = e2e_report["live_e2e"]
        print(
            f"- 真实多轮端到端 ({le['cases']}任务) : 模型 {le['model']} | Task Pass@1 {le['passed']}/{le['cases']} ({le['pass_at_1_pct']}%) | "
            f"均 {le['avg_llm_calls']} LLM步 / {le['avg_tool_calls']} 工具 | 均 {le['avg_tokens_per_task']} tok/题 (总 ${le['total_estimated_cost_usd']:.4f})"
        )
    print(f"- 套件总耗时             : {total_sec}s")
    print("=" * 98)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结构化基准报告已保存至: {json_out}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行 Lucid 全量量化评测套件（310+ 样本）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline", action="store_true", help="仅运行确定性离线基准（250+ 样本，默认）")
    group.add_argument("--live", action="store_true", help="运行离线 + 60 条真实大模型并发端到端基准（310+ 样本）")
    parser.add_argument("--concurrency", type=int, default=6, help="真模型评测并发度（默认 6）")
    parser.add_argument("--json-out", type=Path, default=None, help="可选：输出 JSON 基准报告路径")
    cli_args = parser.parse_args()

    out = asyncio.run(run_all(live=cli_args.live, concurrency=cli_args.concurrency, json_out=cli_args.json_out))
    ok = (
        out["memory_and_context"]["passed"] == out["memory_and_context"]["total"]
        and out["dag_and_hitl"]["passed"] == out["dag_and_hitl"]["total"]
        and out["security_redteam"]["passed"] == out["security_redteam"]["total"]
        and out["tool_routing"]["offline_router"]["passed"]
        and out["e2e_harness"]["offline_harness"]["passed"] == out["e2e_harness"]["offline_harness"]["cases"]
    )
    if not ok:
        sys.exit(1)
