/** 通用格式化、透明审计语义映射与思考阶段推断工具 */

import type { EventType, LucidEvent, MemoryRecallItem, NodeStatus } from "../types/lucid";

export function formatTimeShort(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

export function formatDateTime(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const month = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  const time = d.toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
  return `${month}-${day} ${time}`;
}

export function formatRelativeTime(iso?: string | null): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const diffSec = Math.floor((Date.now() - d.getTime()) / 1000);
  if (diffSec < 45) return "刚刚";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)} 分钟前`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)} 小时前`;
  return formatDateTime(iso);
}

export function formatDuration(ms?: number | null): string {
  if (ms == null || Number.isNaN(ms)) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)}s`;
}

export interface EventStyleMeta {
  label: string;
  tone: "ink" | "subtle" | "success" | "warning" | "danger";
}

export const EVENT_STYLE_MAP: Record<EventType, EventStyleMeta> = {
  llm_input: { label: "上下文装配", tone: "subtle" },
  memory_recall: { label: "记忆召回", tone: "ink" },
  skill_loaded: { label: "加载技能", tone: "ink" },
  tool_routed: { label: "工具路由", tone: "subtle" },
  tool_call: { label: "工具调用", tone: "ink" },
  approval_required: { label: "敏感拦截", tone: "warning" },
  approval_resolved: { label: "人工裁决", tone: "success" },
  tool_result: { label: "工具返回", tone: "subtle" },
  ai_message: { label: "模型生成", tone: "subtle" },
  system_action: { label: "系统治理", tone: "subtle" },
  dag_plan_created: { label: "协作规划", tone: "ink" },
  dag_node_started: { label: "节点启动", tone: "subtle" },
  dag_node_completed: { label: "节点完成", tone: "success" },
  dag_replanned: { label: "动态重规划", tone: "warning" },
};

export function getToneClasses(tone: EventStyleMeta["tone"]): string {
  switch (tone) {
    case "ink":
      return "bg-[var(--accent)] text-[var(--accent-fg)] border-transparent";
    case "success":
      return "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300 border-emerald-500/25";
    case "warning":
      return "bg-amber-500/14 text-amber-700 dark:text-amber-300 border-amber-500/30";
    case "danger":
      return "bg-rose-500/14 text-rose-600 dark:text-rose-300 border-rose-500/30";
    default:
      return "bg-[var(--accent-soft)] text-[var(--text-secondary)] border-[var(--divider)]";
  }
}

export function getNodeStatusMeta(status: NodeStatus): {
  label: string;
  badgeClass: string;
  dotClass: string;
} {
  switch (status) {
    case "running":
      return {
        label: "执行中",
        badgeClass: "bg-[var(--accent)] text-[var(--accent-fg)] border-transparent",
        dotClass: "bg-[var(--text-primary)] animate-pulse",
      };
    case "succeeded":
      return {
        label: "已完成",
        badgeClass: "bg-[var(--accent-soft)] text-[var(--text-primary)] border-[var(--divider)]",
        dotClass: "bg-emerald-500",
      };
    case "waiting_approval":
      return {
        label: "待确认",
        badgeClass: "bg-amber-500/14 text-amber-700 dark:text-amber-300 border-amber-500/30",
        dotClass: "bg-amber-500 animate-pulse",
      };
    case "failed":
      return {
        label: "失败",
        badgeClass: "bg-rose-500/14 text-rose-600 dark:text-rose-300 border-rose-500/30",
        dotClass: "bg-rose-500",
      };
    case "skipped":
      return {
        label: "已跳过",
        badgeClass: "bg-black/5 dark:bg-white/10 text-[var(--text-tertiary)] border-transparent",
        dotClass: "bg-zinc-400",
      };
    case "ready":
      return {
        label: "就绪",
        badgeClass: "bg-[var(--accent-soft)] text-[var(--text-secondary)] border-[var(--divider)]",
        dotClass: "bg-zinc-500",
      };
    default:
      return {
        label: "等待依赖",
        badgeClass: "bg-black/5 dark:bg-white/8 text-[var(--text-tertiary)] border-transparent",
        dotClass: "bg-zinc-300 dark:bg-zinc-600",
      };
  }
}

export function formatTokensCompact(tokens?: number | null): string {
  if (!tokens || tokens <= 0) return "";
  if (tokens < 1000) return `${tokens} tok`;
  return `${(tokens / 1000).toFixed(tokens >= 10000 ? 1 : 2)}k tok`;
}

/** 汇总单轮透明审计结构化指标 */
export interface RunAuditMetrics {
  totalSteps: number;
  memoryCount: number;
  toolCount: number;
  dagNodes: number;
  approvalCount: number;
  artifactCount: number;
  durationMs: number;
  totalTokens: number;
  cachedTokens: number;
  estimatedCostUsd: number;
  guardTriggerCount: number;
}

export function summarizeRunAudit(events: LucidEvent[]): RunAuditMetrics {
  let memoryCount = 0;
  let toolCount = 0;
  let dagNodes = 0;
  let approvalCount = 0;
  let artifactCount = 0;
  let sumMs = 0;
  let totalTokens = 0;
  let cachedTokens = 0;
  let estimatedCostUsd = 0;
  let guardTriggerCount = 0;

  for (const ev of events) {
    if (ev.duration_ms != null && ev.duration_ms > 0) sumMs += ev.duration_ms;
    if (ev.event_type === "memory_recall") {
      const items = ev.payload?.items;
      memoryCount += Array.isArray(items) ? items.length : 1;
    } else if (ev.event_type === "tool_call") {
      toolCount += 1;
    } else if (ev.event_type === "dag_node_completed") {
      dagNodes += 1;
    } else if (ev.event_type === "approval_required") {
      approvalCount += 1;
    } else if (ev.event_type === "ai_message") {
      const ru = ev.payload?.run_usage as Record<string, unknown> | undefined;
      if (ru && typeof ru === "object" && ru.has_real_usage) {
        totalTokens += Number(ru.total_tokens ?? 0) || 0;
        cachedTokens += Number(ru.cached_tokens ?? 0) || 0;
        estimatedCostUsd += Number(ru.estimated_cost_usd ?? 0) || 0;
      }
    } else if (
      ev.event_type === "system_action" &&
      ev.payload?.action === "harness_guard_triggered"
    ) {
      guardTriggerCount += 1;
    }
    if (typeof ev.payload?.artifact_id === "string" && ev.payload.artifact_id) {
      artifactCount += 1;
    }
  }

  // 优先取真实墙钟耗时（首尾事件时间差），避免并发工具/DAG 子节点耗时被重复叠加
  let durationMs = 0;
  if (events.length >= 2) {
    const timestamps = events
      .map((e) => new Date(e.timestamp).getTime())
      .filter((t) => !Number.isNaN(t));
    if (timestamps.length >= 2) {
      const span = Math.max(...timestamps) - Math.min(...timestamps);
      if (span > 0) durationMs = span;
    }
  }
  if (durationMs === 0) {
    durationMs = sumMs;
  }

  return {
    totalSteps: events.length,
    memoryCount,
    toolCount,
    dagNodes,
    approvalCount,
    artifactCount,
    durationMs,
    totalTokens,
    cachedTokens,
    estimatedCostUsd,
    guardTriggerCount,
  };
}

/** 根据最新实时事件推断面向用户的思考与透明审计阶段文案 */
export function getLiveThinkingStage(events: LucidEvent[], hasStreamingText: boolean): string {
  if (hasStreamingText) {
    return "正在整理并输出回复…";
  }
  if (events.length === 0) {
    return "正在理解意图并启动透明审计…";
  }
  const latest = events[events.length - 1];
  switch (latest.event_type) {
    case "memory_recall":
      return "正在检索长期记忆与关联事实…";
    case "dag_plan_created":
      return "已拆解多步协作计划，正在并发调度…";
    case "dag_node_started":
      return `正在执行协作节点 ${latest.node_id ?? ""}…`;
    case "dag_node_completed":
      return `节点 ${latest.node_id ?? ""} 已完成并写入审计轨迹…`;
    case "dag_replanned":
      return "触发动态重规划，调整执行路径…";
    case "skill_loaded":
      return "正在载入专长技能规范…";
    case "tool_routed":
      return "正在匹配最合适的可用工具…";
    case "tool_call": {
      const toolName = String(latest.payload?.tool_name ?? "");
      return toolName ? `正在调用 ${toolName}（已记录审计）…` : "正在调用外部工具…";
    }
    case "approval_required":
      return "检测到高风险操作，已拦截等待你的确认…";
    case "tool_result":
      return "已收回工具结果，正在推理…";
    case "llm_input":
      return "正在深度思考中…";
    default:
      return latest.summary || "正在思考中…";
  }
}

/** 从事件流中提取召回的长期记忆条目 */
export function extractRecalledMemories(events: LucidEvent[]): MemoryRecallItem[] {
  const result: MemoryRecallItem[] = [];
  const seen = new Set<string>();
  for (const ev of events) {
    if (ev.event_type !== "memory_recall") continue;
    const items = ev.payload?.items;
    if (Array.isArray(items)) {
      for (const raw of items) {
        if (!raw || typeof raw !== "object") continue;
        const item = raw as MemoryRecallItem;
        const key = `${item.source}:${item.memory_id}:${item.snippet}`;
        if (seen.has(key)) continue;
        seen.add(key);
        result.push(item);
      }
    }
  }
  return result;
}
