/** 对话内联「透明审计轨迹」卡片：实时液态水银思考动效 + 完成后单行可核验审计摘要 */

import React, { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FileCode2,
  GitBranch,
  ScanEye,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import type { LucidEvent } from "../types/lucid";
import {
  EVENT_STYLE_MAP,
  formatDuration,
  formatTokensCompact,
  getLiveThinkingStage,
  getToneClasses,
  summarizeRunAudit,
} from "../utils/format";
import { NomiAvatar } from "./NomiAvatar";

interface ThinkingCapsuleProps {
  events: LucidEvent[];
  isLive: boolean;
  hasStreamingText?: boolean;
  startedAt?: number | null;
  runId?: string | null;
  hasDag?: boolean;
  onInspectDetails?: (
    runId: string,
    preferredTab?: "timeline" | "dag" | "memory" | "artifact"
  ) => void;
}

export const ThinkingCapsule: React.FC<ThinkingCapsuleProps> = ({
  events,
  isLive,
  hasStreamingText = false,
  startedAt = null,
  runId = null,
  hasDag = false,
  onInspectDetails,
}) => {
  const [expanded, setExpanded] = useState(false);
  const [elapsedMs, setElapsedMs] = useState(0);

  useEffect(() => {
    if (!isLive || !startedAt) return;
    setElapsedMs(Date.now() - startedAt);
    const id = window.setInterval(() => setElapsedMs(Date.now() - startedAt), 120);
    return () => window.clearInterval(id);
  }, [isLive, startedAt]);

  const metrics = useMemo(() => summarizeRunAudit(events), [events]);

  const auditEntries = useMemo(() => events, [events]);

  const liveStageText = useMemo(
    () => getLiveThinkingStage(events, hasStreamingText),
    [events, hasStreamingText]
  );

  if (!isLive && events.length === 0) return null;

  return (
    <motion.div
      layout
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22 }}
      className={`mb-2 rounded-2xl overflow-hidden transition-colors ${
        isLive ? "liquid-glass-strong" : "liquid-pill"
      }`}
    >
      {/* 顶行：透明审计摘要条 */}
      <div className="flex items-center justify-between gap-2 px-3 py-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex items-center gap-2 min-w-0 flex-1 text-left cursor-pointer group"
        >
          {isLive ? (
            <NomiAvatar size={20} mood="thinking" interactive={false} />
          ) : metrics.approvalCount > 0 ? (
            <ShieldAlert className="w-3.5 h-3.5 text-amber-600 dark:text-amber-400 shrink-0" />
          ) : (
            <ScanEye className="w-3.5 h-3.5 text-[var(--text-primary)] opacity-80 shrink-0" />
          )}

          {isLive ? (
            <span className="text-[12.5px] font-medium truncate ai-shimmer-text">
              {liveStageText}
            </span>
          ) : (
            <div className="flex items-center gap-1.5 flex-wrap min-w-0">
              <span className="text-[12px] font-semibold text-[var(--text-primary)] tracking-tight">
                透明审计
              </span>
              <span className="text-[11px] text-[var(--text-tertiary)]">·</span>
              <span className="text-[11.5px] font-mono text-[var(--text-secondary)]">
                {metrics.totalSteps} 步
                {metrics.durationMs > 0 ? ` · ${formatDuration(metrics.durationMs)}` : ""}
                {metrics.totalTokens > 0 ? ` · ${formatTokensCompact(metrics.totalTokens)}` : ""}
              </span>

              {metrics.memoryCount > 0 && (
                <span
                  role="button"
                  tabIndex={0}
                  onClick={(e) => {
                    if (!runId || !onInspectDetails) return;
                    e.stopPropagation();
                    onInspectDetails(runId, "memory");
                  }}
                  onKeyDown={(e) => {
                    if ((e.key === "Enter" || e.key === " ") && runId && onInspectDetails) {
                      e.preventDefault();
                      e.stopPropagation();
                      onInspectDetails(runId, "memory");
                    }
                  }}
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10.5px] bg-[var(--accent-soft)] text-[var(--text-primary)] hover:bg-[var(--accent)] hover:text-[var(--accent-fg)] transition-colors font-medium cursor-pointer"
                  title="点击在右侧透明审计台查看本轮召回的长期记忆"
                >
                  <Brain className="w-2.5 h-2.5" />
                  记忆 {metrics.memoryCount}
                </span>
              )}
              {metrics.toolCount > 0 && (
                <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10.5px] bg-[var(--accent-soft)] text-[var(--text-primary)] font-medium">
                  <Wrench className="w-2.5 h-2.5" />
                  工具 {metrics.toolCount}
                </span>
              )}
              {metrics.dagNodes > 0 && (
                <span
                  role="button"
                  tabIndex={0}
                  onClick={(e) => {
                    if (!runId || !onInspectDetails) return;
                    e.stopPropagation();
                    onInspectDetails(runId, "dag");
                  }}
                  onKeyDown={(e) => {
                    if ((e.key === "Enter" || e.key === " ") && runId && onInspectDetails) {
                      e.preventDefault();
                      e.stopPropagation();
                      onInspectDetails(runId, "dag");
                    }
                  }}
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10.5px] bg-[var(--accent-soft)] text-[var(--text-primary)] hover:bg-[var(--accent)] hover:text-[var(--accent-fg)] transition-colors font-medium cursor-pointer"
                  title="点击查看多节点协作 DAG 拓扑图"
                >
                  <GitBranch className="w-2.5 h-2.5" />
                  协作 {metrics.dagNodes} 节点
                </span>
              )}
              {metrics.artifactCount > 0 && (
                <span
                  role="button"
                  tabIndex={0}
                  onClick={(e) => {
                    if (!runId || !onInspectDetails) return;
                    e.stopPropagation();
                    onInspectDetails(runId, "artifact");
                  }}
                  onKeyDown={(e) => {
                    if ((e.key === "Enter" || e.key === " ") && runId && onInspectDetails) {
                      e.preventDefault();
                      e.stopPropagation();
                      onInspectDetails(runId, "artifact");
                    }
                  }}
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10.5px] bg-[var(--accent-soft)] text-[var(--text-primary)] hover:bg-[var(--accent)] hover:text-[var(--accent-fg)] transition-colors font-medium cursor-pointer"
                  title="点击直接查阅本轮生成的全部证据文档"
                >
                  <FileCode2 className="w-2.5 h-2.5" />
                  证据 {metrics.artifactCount}
                </span>
              )}
              {metrics.approvalCount > 0 && (
                <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10.5px] bg-amber-500/14 text-amber-700 dark:text-amber-300 font-medium">
                  <ShieldAlert className="w-2.5 h-2.5" />
                  拦截确认 {metrics.approvalCount}
                </span>
              )}
              {metrics.guardTriggerCount > 0 && (
                <span
                  className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[10.5px] bg-rose-500/14 text-rose-600 dark:text-rose-300 font-medium"
                  title="触发了 Harness 步数/死循环/预算安全护栏"
                >
                  <ShieldAlert className="w-2.5 h-2.5" />
                  护栏熔断 {metrics.guardTriggerCount}
                </span>
              )}
            </div>
          )}

          {isLive && elapsedMs > 250 && (
            <span className="text-[11px] font-mono text-[var(--text-tertiary)] shrink-0 ml-auto">
              {formatDuration(elapsedMs)}
            </span>
          )}

          {!isLive && (
            <span className="text-[var(--text-tertiary)] shrink-0">
              {expanded ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
            </span>
          )}
        </button>

        {/* 右侧直达「透明审计台」按钮 */}
        {runId && onInspectDetails && (
          <button
            type="button"
            onClick={() => onInspectDetails(runId, hasDag ? "dag" : "timeline")}
            className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-[var(--accent-soft)] text-[var(--text-primary)] hover:bg-[var(--accent)] hover:text-[var(--accent-fg)] transition-colors duration-150 cursor-pointer"
          >
            <span>{hasDag ? "协作图" : "完整审计"}</span>
            <ChevronRight className="w-3 h-3" />
          </button>
        )}
      </div>

      {/* 展开 / 运行中实时滚动的黑白审计轨迹明细 */}
      <AnimatePresence initial={false}>
        {(isLive || expanded) && auditEntries.length > 0 && (
          <motion.div
            key="audit-entries"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="border-t border-[var(--divider)] overflow-hidden"
          >
            <div className="px-3 py-2 space-y-1.5 max-h-52 overflow-y-auto">
              {(isLive ? auditEntries.slice(-6) : auditEntries).map((ev, idx, arr) => {
                const isLastLive = isLive && idx === arr.length - 1;
                const style = EVENT_STYLE_MAP[ev.event_type] ?? {
                  label: ev.event_type,
                  tone: "subtle" as const,
                };
                return (
                  <motion.div
                    key={ev.event_id}
                    initial={{ opacity: 0, x: -5 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ type: "spring", stiffness: 420, damping: 32 }}
                    className="flex items-center gap-2 text-[11.8px] leading-snug"
                  >
                    <div className="shrink-0">
                      {isLastLive ? (
                        <span className="block w-2 h-2 rounded-full bg-[var(--text-primary)] animate-pulse" />
                      ) : (
                        <CheckCircle2 className="w-3 h-3 text-[var(--text-tertiary)]" />
                      )}
                    </div>

                    <span
                      className={`shrink-0 px-1.5 py-0.5 rounded text-[10px] font-semibold border ${getToneClasses(
                        style.tone
                      )}`}
                    >
                      {style.label}
                    </span>

                    {ev.node_id && (
                      <span className="shrink-0 font-mono text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--text-secondary)]">
                        {ev.node_id}
                      </span>
                    )}

                    <span
                      className="text-[var(--text-secondary)] flex-1 min-w-0 truncate"
                      title={ev.summary}
                    >
                      {ev.summary}
                    </span>

                    {ev.duration_ms != null && ev.duration_ms > 0 && (
                      <span className="shrink-0 font-mono text-[10.5px] text-[var(--text-tertiary)]">
                        {formatDuration(ev.duration_ms)}
                      </span>
                    )}
                  </motion.div>
                );
              })}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
};
