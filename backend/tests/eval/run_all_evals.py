"""Lucid 统一 Agent 量化评测入口（一键串联记忆/压缩 + DAG/HITL + 工具路由离线/实测基准）。

运行方式：
    cd backend
    # 离线确定性回归（零费用，CI/发版前随时秒跑）
    .\\.venv\\Scripts\\python.exe tests/eval/run_all_evals.py --offline
    # 全量基准（含直连真实大模型跑 20 条端到端路由决策）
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
import eval_memory_quality
import eval_tool_routing


async def run_all(*, live: bool = False, json_out: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    print("=" * 94)
    print(f"Lucid Agent 统一量化评测套件 | 模式: {'FULL (Offline + Live LLM)' if live else 'OFFLINE (Deterministic)'}")
    print("=" * 94)

    mem_report = await eval_memory_quality.run_eval(quiet=False)
    print()
    dag_report = await eval_dag_orchestration.run_eval(quiet=False)
    print()
    route_report = await eval_tool_routing.run_eval(offline=not live, quiet=False)

    total_sec = round(time.perf_counter() - started, 2)
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "live" if live else "offline",
        "total_elapsed_sec": total_sec,
        "memory_and_context": mem_report,
        "dag_and_hitl": dag_report,
        "tool_routing": route_report,
    }

    print("\n" + "=" * 94)
    print("Lucid Agent 核心量化指标总览")
    print("=" * 94)
    comp = mem_report["metrics"]["compression"]
    dm = dag_report["metrics"]
    rm = route_report["offline_router"]
    print(f"- 记忆与冲突治理      : {mem_report['passed']}/{mem_report['total']} ({mem_report['pass_rate']}%) | 精确召回 {mem_report['metrics']['fact_recall_rate']}% | 演进 Top-1 {mem_report['metrics']['episode_evolution_top1_rate']}% | 闲聊误召回 {mem_report['metrics']['small_talk_false_positive_rate']}%")
    print(f"- 16 轮上下文压缩     : Raw {comp['raw_tokens']} → L0 {comp['after_l0_tokens']} (-{comp['l0_saved_pct']}%) → L0+L1 {comp['after_l0_l1_tokens']} (-{comp['l0_l1_saved_pct']}%) → 全管线 {comp['after_l0_l1_l2_tokens']} (-{comp['total_saved_pct']}%)")
    print(f"- Artifact 大引用     : 卡片减容 -{mem_report['metrics']['artifact_card_reduction_pct']}% | 深处精准行定位 {mem_report['metrics']['artifact_deep_search_accuracy']}%")
    print(f"- 动态 DAG & HITL     : {dag_report['passed']}/{dag_report['total']} ({dag_report['pass_rate']}%) | 3路扇出加速 {dm['speedup_3way_fanout']}x | 5节点菱形加速 {dm['speedup_5node_diamond']}x | 断点续跑提速 {dm['checkpoint_resume_speedup']}x")
    print(f"- 高负载 ToolRouter   : {rm['pool_size']}→{rm['max_tools']} 剪枝 (-{rm['pool_reduction_pct']}%) | Recall@15 {rm['hits']}/{rm['cases']} ({rm['recall_at_15_pct']}%) | 均值 {rm['avg_route_ms']}ms")
    if route_report["live_llm"] is not None:
        lm = route_report["live_llm"]
        print(f"- 真实 LLM 端到端路由 : 模型 {lm['model']} | 准确率 {lm['passed']}/{lm['cases']} ({lm['accuracy_pct']}%) | 闲聊零误调 {lm['chat_zero_fp']} | 高危零误触 {lm['safety_zero_mistrigger']} | 延迟 P50={lm['latency_p50_ms']}ms / P95={lm['latency_p95_ms']}ms")
    print(f"- 套件总耗时          : {total_sec}s")
    print("=" * 94)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"结构化基准报告已保存至: {json_out}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行 Lucid 全量量化评测套件")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offline", action="store_true", help="仅运行确定性离线基准（默认）")
    group.add_argument("--live", action="store_true", help="额外运行真实大模型端到端路由基准")
    parser.add_argument("--json-out", type=Path, default=None, help="可选：输出 JSON 基准报告路径")
    cli_args = parser.parse_args()

    out = asyncio.run(run_all(live=cli_args.live, json_out=cli_args.json_out))
    ok = (
        out["memory_and_context"]["passed"] == out["memory_and_context"]["total"]
        and out["dag_and_hitl"]["passed"] == out["dag_and_hitl"]["total"]
        and out["tool_routing"]["offline_router"]["passed"]
    )
    if not ok:
        sys.exit(1)
