"""Agent Harness 运行期有界控制护栏（步数上限 / 死循环检测 / Token 预算熔断）与真实 LLM 用量观测。

核心职责：
1. `extract_llm_usage` / `RunUsageTracker`：兼容 LangChain `usage_metadata` 与 OpenAI/DeepSeek 原生
   `response_metadata.token_usage`，精确采集每步与整轮累计的 input / output / cached tokens 及估算成本；
2. `AgentLoopGuard`：在主 Agent 与 DAG 子 Agent 循环中提供三道确定性工程熔断：
   - 步数上限（`max_steps`）：达到上限时不直接崩溃，而是剥离工具进入优雅总结收敛；
   - 死循环检测（Doom-Loop Detector）：拦截相同 `(tool, args)` 重复空转与连续工具报错风暴；
   - Token 预算守卫（`max_run_tokens`）：超预算时优雅收尾，杜绝单次异常运行无限消耗费用。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from typing import Any, Optional

from langchain_core.messages import AIMessage

# 公开参考单价（USD / 1M tokens）：(input_miss, input_cache_hit, output)
# 仅作本地观测参考估算，未知模型返回 None（绝不编造）
_MODEL_PRICE_PER_M_USD: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("deepseek-reasoner", (0.55, 0.14, 2.19)),
    ("deepseek", (0.27, 0.07, 1.10)),
    ("gpt-4o-mini", (0.15, 0.075, 0.60)),
    ("gpt-4o", (2.50, 1.25, 10.00)),
    ("gpt-4.1-mini", (0.40, 0.10, 1.60)),
    ("gpt-4.1", (2.00, 0.50, 8.00)),
    ("o3-mini", (1.10, 0.55, 4.40)),
    ("claude-3-7-sonnet", (3.00, 0.30, 15.00)),
    ("claude-sonnet-4", (3.00, 0.30, 15.00)),
    ("qwen-plus", (0.11, 0.055, 0.28)),
    ("qwen-max", (0.33, 0.165, 1.33)),
    ("qwen-turbo", (0.04, 0.02, 0.08)),
)


def _safe_int(val: Any) -> int:
    try:
        num = int(val)
        return max(0, num)
    except (TypeError, ValueError):
        return 0


def estimate_cost_usd(
    model_name: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> Optional[float]:
    """按模型公开单价估算本次调用成本（USD）；未知模型返回 None。"""
    low = (model_name or "").strip().lower()
    if not low or (input_tokens <= 0 and output_tokens <= 0):
        return None
    for prefix, (in_price, hit_price, out_price) in _MODEL_PRICE_PER_M_USD:
        if prefix in low:
            effective_cached = min(max(0, cached_tokens), max(0, input_tokens))
            uncached_in = max(0, input_tokens - effective_cached)
            usd = (
                uncached_in * in_price
                + effective_cached * hit_price
                + max(0, output_tokens) * out_price
            ) / 1_000_000.0
            return round(usd, 6)
    return None


@dataclass(frozen=True)
class LLMCallUsage:
    """单次模型调用的真实 Token 统计快照。"""

    model: str = "unknown"
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    duration_ms: int = 0
    estimated_cost_usd: Optional[float] = None
    is_estimated: bool = False

    def to_payload(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "duration_ms": self.duration_ms,
            "is_estimated": self.is_estimated,
        }
        if self.estimated_cost_usd is not None:
            data["estimated_cost_usd"] = self.estimated_cost_usd
        return data


def extract_llm_usage(
    response: Any,
    *,
    model_name: str = "unknown",
    duration_ms: int = 0,
    fallback_input_tokens: int = 0,
    fallback_output_tokens: int = 0,
) -> LLMCallUsage:
    """从 AIMessage 提取上游真实 Token 用量（兼容 LangChain usage_metadata 与 OpenAI/DeepSeek 原生字段）。"""
    in_tok = 0
    out_tok = 0
    tot_tok = 0
    cached_tok = 0

    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict) and usage_meta:
        in_tok = _safe_int(usage_meta.get("input_tokens"))
        out_tok = _safe_int(usage_meta.get("output_tokens"))
        tot_tok = _safe_int(usage_meta.get("total_tokens"))
        in_details = usage_meta.get("input_token_details")
        if isinstance(in_details, dict):
            cached_tok = max(
                cached_tok,
                _safe_int(in_details.get("cache_read")),
                _safe_int(in_details.get("cached_tokens")),
            )

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict) and resp_meta:
        raw_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(raw_usage, dict):
            if in_tok == 0:
                in_tok = _safe_int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens"))
            if out_tok == 0:
                out_tok = _safe_int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens"))
            if tot_tok == 0:
                tot_tok = _safe_int(raw_usage.get("total_tokens"))
            # DeepSeek 原生字段 prompt_cache_hit_tokens & OpenAI prompt_tokens_details.cached_tokens
            cached_tok = max(
                cached_tok,
                _safe_int(raw_usage.get("prompt_cache_hit_tokens")),
            )
            prompt_details = raw_usage.get("prompt_tokens_details")
            if isinstance(prompt_details, dict):
                cached_tok = max(cached_tok, _safe_int(prompt_details.get("cached_tokens")))

    is_estimated = False
    if in_tok == 0 and out_tok == 0 and tot_tok == 0:
        in_tok = max(0, fallback_input_tokens)
        out_tok = max(0, fallback_output_tokens)
        tot_tok = in_tok + out_tok
        is_estimated = True
    elif tot_tok == 0:
        tot_tok = in_tok + out_tok

    cost = estimate_cost_usd(
        model_name,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_tokens=cached_tok,
    )
    return LLMCallUsage(
        model=model_name,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        cached_tokens=cached_tok,
        duration_ms=max(0, duration_ms),
        estimated_cost_usd=cost,
        is_estimated=is_estimated,
    )


@dataclass
class RunUsageTracker:
    """单次 Run 维度累计全部 LLM 调用的真实 Token、缓存命中与估算成本。"""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    total_llm_duration_ms: int = 0
    estimated_cost_usd: float = 0.0
    has_cost_estimate: bool = False
    has_real_usage: bool = False
    steps: list[LLMCallUsage] = field(default_factory=list)

    def record(self, usage: LLMCallUsage) -> None:
        self.llm_calls += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.total_tokens += usage.total_tokens
        self.cached_tokens += usage.cached_tokens
        self.total_llm_duration_ms += usage.duration_ms
        if not usage.is_estimated:
            self.has_real_usage = True
        if usage.estimated_cost_usd is not None:
            self.estimated_cost_usd = round(self.estimated_cost_usd + usage.estimated_cost_usd, 6)
            self.has_cost_estimate = True
        self.steps.append(usage)

    def merge_from(self, other: "RunUsageTracker") -> None:
        for step in other.steps:
            self.record(step)

    def to_payload(self) -> dict[str, Any]:
        cache_hit_ratio = (
            round(self.cached_tokens / self.input_tokens, 4) if self.input_tokens > 0 else 0.0
        )
        data: dict[str, Any] = {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_hit_ratio": cache_hit_ratio,
            "total_llm_duration_ms": self.total_llm_duration_ms,
            "has_real_usage": self.has_real_usage,
        }
        if self.has_cost_estimate:
            data["estimated_cost_usd"] = round(self.estimated_cost_usd, 6)
        return data


def canonical_tool_signature(tool_name: str, args: Any) -> str:
    """将工具名与入参归一化为稳定指纹，用于精准识别同参死循环空转。"""
    try:
        serialized = json.dumps(args or {}, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        serialized = str(args)
    return f"{tool_name.strip()}::{serialized}"


@dataclass
class GuardTrigger:
    """单次护栏熔断触发记录。"""

    guard_type: str  # max_steps | doom_loop | consecutive_errors | token_budget
    reason: str
    force_finalize: bool = True
    details: dict[str, Any] = field(default_factory=dict)


class AgentLoopGuard:
    """单轮 ReAct / 子 Agent 循环确定性有界护栏。"""

    def __init__(
        self,
        *,
        max_steps: int = 16,
        max_repeat_tool_calls: int = 3,
        max_consecutive_tool_errors: int = 4,
        max_run_tokens: int = 120_000,
    ) -> None:
        self.max_steps = max(1, max_steps)
        self.max_repeat_tool_calls = max(2, max_repeat_tool_calls)
        self.max_consecutive_tool_errors = max(2, max_consecutive_tool_errors)
        self.max_run_tokens = max(0, max_run_tokens)

        self.step_count: int = 0
        self.tool_call_counts: Counter[str] = Counter()
        self.consecutive_errors: int = 0
        self.doom_loop_blocks: int = 0
        self.force_finalize_reason: Optional[str] = None
        self.force_finalize_guard: Optional[str] = None
        self.triggers: list[GuardTrigger] = []

    def next_agent_step(self, usage_tracker: Optional[RunUsageTracker] = None) -> Optional[GuardTrigger]:
        """每次进入 agent_node 时推进步数并判定是否必须强制进入无工具收敛收尾。"""
        self.step_count += 1

        if self.force_finalize_reason is not None:
            return GuardTrigger(
                guard_type=self.force_finalize_guard or "doom_loop",
                reason=self.force_finalize_reason,
                force_finalize=True,
                details={"step": self.step_count},
            )

        if self.step_count > self.max_steps:
            trig = GuardTrigger(
                guard_type="max_steps",
                reason=(
                    f"已达到单轮最大推理步数上限（{self.max_steps} 步），"
                    "为防止无限循环已停止继续调用工具，请基于现有证据直接总结答复。"
                ),
                force_finalize=True,
                details={"step": self.step_count, "max_steps": self.max_steps},
            )
            self._record_trigger(trig)
            return trig

        if (
            self.max_run_tokens > 0
            and usage_tracker is not None
            and usage_tracker.total_tokens >= self.max_run_tokens
        ):
            trig = GuardTrigger(
                guard_type="token_budget",
                reason=(
                    f"本轮累计 Token 消耗（{usage_tracker.total_tokens}）已达到单轮预算上限"
                    f"（{self.max_run_tokens}），已熔断后续工具调用并进入收敛总结。"
                ),
                force_finalize=True,
                details={
                    "step": self.step_count,
                    "total_tokens": usage_tracker.total_tokens,
                    "max_run_tokens": self.max_run_tokens,
                },
            )
            self._record_trigger(trig)
            return trig

        return None

    def check_tool_call(self, tool_name: str, args: Any) -> Optional[GuardTrigger]:
        """在执行单个工具前检测是否陷入同参重复空转（Doom-Loop）。"""
        sig = canonical_tool_signature(tool_name, args)
        self.tool_call_counts[sig] += 1
        seen = self.tool_call_counts[sig]
        if seen < self.max_repeat_tool_calls:
            return None

        self.doom_loop_blocks += 1
        escalate = self.doom_loop_blocks >= 2
        reason = (
            f"检测到工具 `{tool_name}` 使用完全相同的参数连续/重复调用第 {seen} 次（上限 {self.max_repeat_tool_calls - 1} 次），"
            "已触发死循环熔断保护。"
        )
        trig = GuardTrigger(
            guard_type="doom_loop",
            reason=reason,
            force_finalize=escalate,
            details={
                "tool": tool_name,
                "repeat_count": seen,
                "doom_loop_blocks": self.doom_loop_blocks,
                "escalated_to_finalize": escalate,
            },
        )
        self._record_trigger(trig)
        if escalate:
            self.force_finalize_guard = "doom_loop"
            self.force_finalize_reason = (
                f"模型在收到死循环警告后仍反复调用 `{tool_name}`，已强制终止工具循环并进入最终总结。"
            )
        return trig

    def observe_tool_outcome(self, tool_name: str, *, status: str) -> Optional[GuardTrigger]:
        """跟踪连续工具失败次数，防止面对不可用服务或持续报错时无限重试。"""
        if status == "ok":
            self.consecutive_errors = 0
            return None
        self.consecutive_errors += 1
        if self.consecutive_errors < self.max_consecutive_tool_errors:
            return None

        reason = (
            f"连续 {self.consecutive_errors} 次工具调用均失败（最近工具：`{tool_name}`），"
            "已触发连续错误熔断保护，请停止盲目重试并向用户说明根因与建议。"
        )
        trig = GuardTrigger(
            guard_type="consecutive_errors",
            reason=reason,
            force_finalize=True,
            details={
                "tool": tool_name,
                "consecutive_errors": self.consecutive_errors,
                "threshold": self.max_consecutive_tool_errors,
            },
        )
        self._record_trigger(trig)
        self.force_finalize_guard = "consecutive_errors"
        self.force_finalize_reason = reason
        return trig

    @staticmethod
    def build_doom_loop_tool_message(trigger: GuardTrigger) -> str:
        return (
            f"[Harness 死循环熔断 | guard={trigger.guard_type}]\n"
            f"- 原因：{trigger.reason}\n"
            "- 行动指引：严禁再次以相同参数调用该工具。请立刻更换工具、修正参数，"
            "或直接基于目前已获得的事实向用户如实说明情况并结束本轮回答。"
        )

    @staticmethod
    def build_finalize_instruction(trigger: GuardTrigger) -> str:
        return (
            f"\n\n【Harness 安全收敛指令（{trigger.guard_type}）】\n"
            f"{trigger.reason}\n"
            "本步已禁用全部工具调用。请直接基于当前对话中已经获取的有效证据，为用户输出清晰、诚实的阶段性总结；"
            "若有未完成项或报错缺口，请如实列出原因与建议下一步操作，严禁编造未经核实的结果。"
        )

    def _record_trigger(self, trig: GuardTrigger) -> None:
        self.triggers.append(trig)
