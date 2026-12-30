/** 右侧「透明审计台 · Lucid Trace」抽屉（行为轨迹 + 分类筛选 + 一键复制审计报告 + 协作图 + 记忆溯源 + 文件证据） */

import React, { useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  ExternalLink,
  Eye,
  FileCode2,
  GitBranch,
  Pin,
  PinOff,
  RefreshCw,
  ScanEye,
  ShieldCheck,
  X,
} from "lucide-react";
import { lucidApi } from "../api/client";
import { useLucidStore, type InspectorTab } from "../store/useLucidStore";
import type {
  ArtifactMeta,
  ArtifactReadResult,
  LucidEvent,
  MemoryRecallItem,
} from "../types/lucid";
import {
  EVENT_STYLE_MAP,
  extractRecalledMemories,
  formatDuration,
  formatTimeShort,
  getToneClasses,
  summarizeRunAudit,
} from "../utils/format";
import { DagGraphView } from "./DagGraphView";
import { MarkdownContent } from "./MarkdownContent";

const FACT_CATEGORY_CN: Record<string, string> = {
  rule: "规则约定",
  asset: "路径资产",
  contact: "联系人",
  project: "项目信息",
  preference: "个人偏好",
  other: "事实",
};

/** 剥离后端 read_artifact 返回的 `   1 | ` 行号前缀，还原纯净文本用于 Markdown 排版渲染 */
function stripArtifactLineNumbers(raw: string): string {
  return raw
    .split("\n")
    .map((line) => line.replace(/^\s*\d+\s*\|\s?/, ""))
    .join("\n");
}

/** 判断 Artifact 是否适合默认走 Markdown 排版预览（代码类文件默认源码，文档/简报默认预览） */
function shouldDefaultMarkdownPreview(meta: ArtifactMeta, cleanText: string): boolean {
  const titleLower = (meta.title || "").toLowerCase();
  if (/\.(py|ts|tsx|js|jsx|json|yaml|yml|toml|sql|sh|ps1|css|html|xml|go|rs|java|c|cpp|h)$/.test(titleLower)) {
    return false;
  }
  if (meta.source_tool === "dag_subagent" || titleLower.includes(".md") || titleLower.includes("输出") || titleLower.includes("简报")) {
    return true;
  }
  return /(^#{1,3}\s|\*\*[^*]+\*\*|^\|.+\|$)/m.test(cleanText);
}

/** 解析召回记忆所属层级（L2 画像 / L3 精确事实 / L4 情景记忆）与中文子分类 */
function classifyRecalledMemory(item: MemoryRecallItem): {
  layer: "L2" | "L3" | "L4";
  layerLabel: string;
  subLabel: string;
  cleanBody: string;
} {
  const src = (item.source || "").toLowerCase();
  const raw = (item.snippet || "").trim();

  if (src.includes("profile")) {
    return {
      layer: "L2",
      layerLabel: "L2 核心画像",
      subLabel: "常驻档案",
      cleanBody: raw,
    };
  }

  const factPrefix = raw.match(/^\[(rule|asset|contact|project|preference|other)\]\s*(.*)$/is);
  if (src.includes("fact") || factPrefix) {
    const catKey = factPrefix ? factPrefix[1].toLowerCase() : "other";
    return {
      layer: "L3",
      layerLabel: "L3 精确事实",
      subLabel: FACT_CATEGORY_CN[catKey] ?? "精确事实",
      cleanBody: factPrefix ? factPrefix[2] : raw,
    };
  }

  const epDate = raw.match(/^\[(\d{4}-\d{2}-\d{2})\]\s*(.*)$/s);
  return {
    layer: "L4",
    layerLabel: "L4 情景记忆",
    subLabel: epDate ? `事件 · ${epDate[1]}` : "历史事件",
    cleanBody: epDate ? epDate[2] : raw,
  };
}

type AuditCategory = "all" | "tools" | "memory" | "dag" | "approval";

function matchAuditCategory(ev: LucidEvent, cat: AuditCategory): boolean {
  if (cat === "all") return true;
  if (cat === "tools") {
    return (
      ev.event_type === "tool_call" ||
      ev.event_type === "tool_result" ||
      ev.event_type === "tool_routed" ||
      ev.event_type === "skill_loaded"
    );
  }
  if (cat === "memory") return ev.event_type === "memory_recall";
  if (cat === "dag") {
    return (
      ev.event_type === "dag_plan_created" ||
      ev.event_type === "dag_node_started" ||
      ev.event_type === "dag_node_completed" ||
      ev.event_type === "dag_replanned"
    );
  }
  if (cat === "approval") {
    return ev.event_type === "approval_required" || ev.event_type === "approval_resolved";
  }
  return true;
}

export const XRayPanel: React.FC = () => {
  const {
    currentSessionId,
    events,
    dags,
    inspectorTab,
    setInspectorTab,
    setInspectorOpen,
    selectedRunId,
    selectedDagRunId,
    setSelectedDagRunId,
    selectedNodeFilter,
    setSelectedNodeFilter,
    selectedArtifactId,
    inspectArtifact,
    openSettings,
    pushToast,
  } = useLucidStore();

  const [category, setCategory] = useState<AuditCategory>("all");
  const [copiedAudit, setCopiedAudit] = useState(false);
  const [expandedEventIds, setExpandedEventIds] = useState<Record<string, boolean>>({});
  const [sessionArtifacts, setSessionArtifacts] = useState<ArtifactMeta[]>([]);
  const [loadingArtifactList, setLoadingArtifactList] = useState(false);
  const [artifactData, setArtifactData] = useState<ArtifactReadResult | null>(null);
  const [loadingArtifact, setLoadingArtifact] = useState(false);
  const [artifactViewMode, setArtifactViewMode] = useState<"preview" | "source">("preview");

  // 拉取当前会话的全部大引用证据列表，让「证据」页签随时可直接挑选浏览
  useEffect(() => {
    if (!currentSessionId || inspectorTab !== "artifact") return;
    let active = true;
    setLoadingArtifactList(true);
    lucidApi
      .listArtifacts(currentSessionId)
      .then((list) => {
        if (active) setSessionArtifacts(list);
      })
      .catch(() => {
        if (active) setSessionArtifacts([]);
      })
      .finally(() => {
        if (active) setLoadingArtifactList(false);
      });
    return () => {
      active = false;
    };
  }, [currentSessionId, events.length, inspectorTab]);

  const runScopedEvents = useMemo(
    () => (selectedRunId ? events.filter((e) => e.run_id === selectedRunId) : events),
    [events, selectedRunId]
  );

  // 汇总当前轮次优先 + 当前会话的全部证据条目（自动去重排序）
  const availableArtifacts = useMemo(() => {
    const runArtIds = new Set<string>();
    for (const ev of runScopedEvents) {
      if (typeof ev.payload?.artifact_id === "string" && ev.payload.artifact_id) {
        runArtIds.add(ev.payload.artifact_id);
      }
    }
    const map = new Map<string, { artifact_id: string; title: string; inCurrentRun: boolean; lines?: number }>();
    for (const meta of sessionArtifacts) {
      map.set(meta.artifact_id, {
        artifact_id: meta.artifact_id,
        title: meta.title || meta.artifact_id,
        inCurrentRun: runArtIds.has(meta.artifact_id) || (Boolean(selectedRunId) && meta.run_id === selectedRunId),
        lines: meta.line_count,
      });
    }
    for (const id of runArtIds) {
      if (!map.has(id)) {
        map.set(id, { artifact_id: id, title: id, inCurrentRun: true });
      }
    }
    return Array.from(map.values()).sort((a, b) => Number(b.inCurrentRun) - Number(a.inCurrentRun));
  }, [runScopedEvents, selectedRunId, sessionArtifacts]);

  // 打开「证据」页签时若未手动选中，自动展示第一份证据，避免空状态
  const effectiveArtifactId = useMemo(() => {
    if (selectedArtifactId) return selectedArtifactId;
    return availableArtifacts[0]?.artifact_id ?? null;
  }, [availableArtifacts, selectedArtifactId]);

  useEffect(() => {
    if (inspectorTab !== "artifact" || !effectiveArtifactId) {
      if (!effectiveArtifactId) setArtifactData(null);
      return;
    }
    let active = true;
    setLoadingArtifact(true);
    lucidApi
      .readArtifact(effectiveArtifactId, 1, 300)
      .then((res) => {
        if (!active) return;
        setArtifactData(res);
        const clean = stripArtifactLineNumbers(res.content);
        setArtifactViewMode(shouldDefaultMarkdownPreview(res.meta, clean) ? "preview" : "source");
      })
      .catch((err) => {
        if (active) {
          setArtifactData(null);
          pushToast("error", err instanceof Error ? err.message : "读取文件证据失败");
        }
      })
      .finally(() => {
        if (active) setLoadingArtifact(false);
      });
    return () => {
      active = false;
    };
  }, [effectiveArtifactId, inspectorTab, pushToast]);

  const runMetrics = useMemo(() => summarizeRunAudit(runScopedEvents), [runScopedEvents]);

  const filteredEvents = useMemo(() => {
    let list = runScopedEvents.filter((ev) => matchAuditCategory(ev, category));
    if (selectedNodeFilter) {
      list = list.filter((e) => e.node_id === selectedNodeFilter);
    }
    return list;
  }, [category, runScopedEvents, selectedNodeFilter]);

  const recalledMemories = useMemo(
    () => extractRecalledMemories(runScopedEvents),
    [runScopedEvents]
  );

  const activeDag = useMemo(() => {
    if (selectedDagRunId) {
      const found = dags.find((d) => d.dag_run_id === selectedDagRunId);
      if (found) return found;
    }
    if (selectedRunId) {
      const byRun = dags.find((d) => d.run_id === selectedRunId);
      if (byRun) return byRun;
    }
    return dags[0] ?? null;
  }, [dags, selectedDagRunId, selectedRunId]);

  const tabs: Array<{
    id: InspectorTab;
    label: string;
    icon: React.ComponentType<{ className?: string }>;
  }> = [
    { id: "timeline", label: "轨迹", icon: ScanEye },
    { id: "dag", label: "协作", icon: GitBranch },
    { id: "memory", label: "记忆", icon: Brain },
    { id: "artifact", label: "证据", icon: FileCode2 },
  ];

  const categories: Array<{ id: AuditCategory; label: string }> = [
    { id: "all", label: "全部" },
    { id: "tools", label: "工具" },
    { id: "memory", label: "记忆" },
    { id: "dag", label: "协作" },
    { id: "approval", label: "审批" },
  ];

  const handleCopyAuditJson = () => {
    const payload = JSON.stringify(
      {
        run_id: selectedRunId,
        summary: runMetrics,
        events: runScopedEvents,
      },
      null,
      2
    );
    void navigator.clipboard.writeText(payload).then(() => {
      setCopiedAudit(true);
      pushToast("success", "已复制脱敏审计日志 JSON");
      window.setTimeout(() => setCopiedAudit(false), 1800);
    });
  };

  const handleTogglePin = async () => {
    if (!artifactData) return;
    try {
      const updated = await lucidApi.pinArtifact(
        artifactData.meta.artifact_id,
        !artifactData.meta.pinned
      );
      setArtifactData({ ...artifactData, meta: updated });
      pushToast("success", updated.pinned ? "已永久置顶保护该证据" : "已取消置顶");
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "置顶操作失败");
    }
  };

  return (
    <aside className="w-[384px] shrink-0 h-full flex flex-col liquid-glass rounded-[28px] overflow-hidden">
      {/* 审计台顶栏 */}
      <div className="px-4 pt-3.5 pb-3 border-b border-[var(--divider)] space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <div className="w-6 h-6 rounded-lg bg-[var(--accent)] text-[var(--accent-fg)] flex items-center justify-center shrink-0">
              <ScanEye className="w-3.5 h-3.5" />
            </div>
            <div className="min-w-0">
              <div className="text-[13.5px] font-bold tracking-tight text-[var(--text-primary)] leading-none">
                透明审计台
              </div>
              <div className="text-[10.5px] font-mono text-[var(--text-tertiary)] mt-0.5 truncate">
                {selectedRunId ? `Lucid Trace · ${selectedRunId.slice(0, 12)}` : "Lucid Trace · 全链路脱敏可溯"}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {runScopedEvents.length > 0 && (
              <button
                type="button"
                onClick={handleCopyAuditJson}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-full hover:bg-[var(--accent-soft)] text-[11px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
                title="复制本轮脱敏审计日志 JSON"
              >
                {copiedAudit ? (
                  <>
                    <Check className="w-3 h-3 text-emerald-500" />
                    <span>已复制</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" />
                    <span>导出</span>
                  </>
                )}
              </button>
            )}
            <button
              type="button"
              onClick={() => setInspectorOpen(false)}
              className="w-7 h-7 rounded-full hover:bg-[var(--accent-soft)] flex items-center justify-center text-[var(--text-tertiary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              title="收起透明审计台"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* 4 维度审计分段滑块 */}
        <div className="relative grid grid-cols-4 p-1 rounded-full bg-[var(--accent-soft)] border border-[var(--divider)]">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = inspectorTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setInspectorTab(tab.id)}
                className={`relative z-10 py-1.5 px-1 flex items-center justify-center gap-1 text-[11.5px] font-semibold rounded-full transition-colors cursor-pointer ${
                  active
                    ? "text-[var(--text-primary)]"
                    : "text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="inspector-tab-pill"
                    transition={{ type: "spring", stiffness: 440, damping: 32 }}
                    className="pointer-events-none absolute inset-0 -z-10 rounded-full liquid-glass-strong"
                  />
                )}
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* 主内容区 */}
      <div className="flex-1 overflow-y-auto p-3.5">
        {/* 1. 行为轨迹 */}
        {inspectorTab === "timeline" && (
          <div className="space-y-3">
            {/* 本轮透明审计摘要指标卡 */}
            {runScopedEvents.length > 0 && (
              <div className="rounded-2xl bg-[var(--accent-soft)] border border-[var(--divider)] p-3 space-y-2.5">
                <div className="grid grid-cols-4 gap-1.5 text-center">
                  <div>
                    <div className="font-mono text-[14px] font-bold text-[var(--text-primary)]">
                      {runMetrics.totalSteps}
                    </div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">审计步数</div>
                  </div>
                  <div>
                    <div className="font-mono text-[14px] font-bold text-[var(--text-primary)]">
                      {runMetrics.toolCount}
                    </div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">工具调用</div>
                  </div>
                  <div>
                    <div className="font-mono text-[14px] font-bold text-[var(--text-primary)]">
                      {runMetrics.memoryCount}
                    </div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">记忆召回</div>
                  </div>
                  <div>
                    <div className="font-mono text-[14px] font-bold text-[var(--text-primary)]">
                      {runMetrics.durationMs > 0 ? formatDuration(runMetrics.durationMs) : "—"}
                    </div>
                    <div className="text-[10px] text-[var(--text-tertiary)]">总耗时</div>
                  </div>
                </div>

                {/* 分类快筛胶囊 */}
                <div className="flex items-center gap-1 pt-2 border-t border-[var(--divider)] flex-wrap">
                  {categories.map((c) => {
                    const active = category === c.id;
                    return (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => setCategory(c.id)}
                        className={`px-2 py-0.5 rounded-full text-[10.5px] font-semibold transition-colors cursor-pointer ${
                          active
                            ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                            : "text-[var(--text-secondary)] hover:bg-black/5 dark:hover:bg-white/10"
                        }`}
                      >
                        {c.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {selectedNodeFilter && (
              <div className="flex items-center justify-between px-3 py-1.5 rounded-xl bg-[var(--accent)] text-[var(--accent-fg)] text-[11.5px] font-medium">
                <span>已按协作节点筛选：{selectedNodeFilter}</span>
                <button
                  type="button"
                  onClick={() => setSelectedNodeFilter(null)}
                  className="underline cursor-pointer"
                >
                  清除
                </button>
              </div>
            )}

            {filteredEvents.length === 0 ? (
              <div className="py-16 text-center text-[12.5px] text-[var(--text-tertiary)] space-y-2">
                <ShieldCheck className="w-7 h-7 mx-auto opacity-35" />
                <div>当前筛选下暂无审计记录</div>
                <div className="text-[11.5px] opacity-80">
                  所有工具参数、记忆召回与敏感审批均经脱敏后实时入库留痕。
                </div>
              </div>
            ) : (
              <div className="space-y-2">
                {filteredEvents.map((ev) => {
                  const st = EVENT_STYLE_MAP[ev.event_type] ?? {
                    label: ev.event_type,
                    tone: "subtle" as const,
                  };
                  const expanded = Boolean(expandedEventIds[ev.event_id]);
                  const artifactId =
                    typeof ev.payload?.artifact_id === "string" ? ev.payload.artifact_id : null;

                  return (
                    <div
                      key={ev.event_id}
                      className="rounded-2xl liquid-pill overflow-hidden transition-colors"
                    >
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedEventIds((prev) => ({
                            ...prev,
                            [ev.event_id]: !prev[ev.event_id],
                          }))
                        }
                        className="w-full px-3 py-2.5 text-left flex items-start gap-2 cursor-pointer hover:bg-black/[0.025] dark:hover:bg-white/[0.04]"
                      >
                        <span className="mt-0.5 text-[var(--text-tertiary)] shrink-0">
                          {expanded ? (
                            <ChevronDown className="w-3.5 h-3.5" />
                          ) : (
                            <ChevronRight className="w-3.5 h-3.5" />
                          )}
                        </span>
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex items-center justify-between gap-1.5">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span
                                className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${getToneClasses(
                                  st.tone
                                )}`}
                              >
                                {st.label}
                              </span>
                              {ev.node_id && (
                                <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[var(--accent-soft)] text-[var(--text-secondary)]">
                                  {ev.node_id}
                                </span>
                              )}
                            </div>
                            <div className="flex items-center gap-1.5 text-[10px] font-mono text-[var(--text-tertiary)] shrink-0">
                              {ev.duration_ms != null && <span>{formatDuration(ev.duration_ms)}</span>}
                              <span>{formatTimeShort(ev.timestamp)}</span>
                            </div>
                          </div>
                          <div className="text-[12px] text-[var(--text-primary)] leading-snug break-words">
                            {ev.summary}
                          </div>
                        </div>
                      </button>

                      {expanded && (
                        <div className="px-3 pb-3 pt-1.5 border-t border-[var(--divider)] space-y-2">
                          {artifactId && (
                            <button
                              type="button"
                              onClick={() => inspectArtifact(artifactId)}
                              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold bg-[var(--accent)] text-[var(--accent-fg)] cursor-pointer"
                            >
                              <FileCode2 className="w-3 h-3" />
                              <span>查看关联文件证据</span>
                            </button>
                          )}
                          <pre className="m-0 rounded-xl p-2.5 font-mono text-[11px] leading-relaxed bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-secondary)] overflow-x-auto max-h-56">
                            {JSON.stringify(ev.payload, null, 2)}
                          </pre>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {/* 2. 协作图 */}
        {inspectorTab === "dag" && (
          <div className="space-y-3">
            {dags.length > 1 && (
              <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                {dags.map((d, idx) => {
                  const active = activeDag?.dag_run_id === d.dag_run_id;
                  return (
                    <button
                      key={d.dag_run_id}
                      type="button"
                      onClick={() => setSelectedDagRunId(d.dag_run_id)}
                      className={`shrink-0 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer ${
                        active
                          ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                          : "liquid-pill text-[var(--text-secondary)]"
                      }`}
                    >
                      协作 #{dags.length - idx}
                    </button>
                  );
                })}
              </div>
            )}

            {activeDag ? (
              <DagGraphView
                dag={activeDag}
                selectedNodeId={selectedNodeFilter}
                onSelectNode={(nid) => setSelectedNodeFilter(nid)}
                onInspectArtifact={inspectArtifact}
              />
            ) : (
              <div className="py-16 text-center text-[12.5px] text-[var(--text-tertiary)] space-y-2">
                <GitBranch className="w-7 h-7 mx-auto opacity-35" />
                <div>当前轮次为单链路直连回答</div>
                <div className="text-[11.5px] opacity-80">
                  处理多步骤复杂任务时，系统会自动拆解并发 DAG 并在此实时可视化呈现。
                </div>
              </div>
            )}
          </div>
        )}

        {/* 3. 记忆溯源 */}
        {inspectorTab === "memory" && (
          <div className="space-y-2.5">
            {recalledMemories.length === 0 ? (
              <div className="py-16 text-center text-[12.5px] text-[var(--text-tertiary)] space-y-2.5">
                <Brain className="w-7 h-7 mx-auto opacity-35" />
                <div>本轮未召回额外长期记忆</div>
                <button
                  type="button"
                  onClick={() => openSettings("memory", "facts")}
                  className="inline-flex items-center gap-1 px-3 py-1.5 rounded-full text-[12px] font-semibold bg-[var(--accent)] text-[var(--accent-fg)] cursor-pointer"
                >
                  <span>管理记忆与画像</span>
                  <ExternalLink className="w-3 h-3" />
                </button>
              </div>
            ) : (
              <>
                {/* 记忆溯源说明卡 */}
                {(() => {
                  const classified = recalledMemories.map(classifyRecalledMemory);
                  const l3Count = classified.filter((c) => c.layer === "L3").length;
                  const l4Count = classified.filter((c) => c.layer === "L4").length;
                  return (
                    <div className="rounded-2xl bg-[var(--accent-soft)] border border-[var(--divider)] p-3 space-y-1.5">
                      <div className="text-[11.5px] text-[var(--text-secondary)] leading-relaxed">
                        本轮回复前，系统自动从长期记忆库召回以下{" "}
                        <strong className="text-[var(--text-primary)]">{recalledMemories.length}</strong>{" "}
                        条参考（含历史对话沉淀）：
                      </div>
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {l3Count > 0 && (
                          <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--accent)] text-[var(--accent-fg)]">
                            L3 精确事实 · {l3Count}
                          </span>
                        )}
                        {l4Count > 0 && (
                          <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--glass-surface-strong)] border border-[var(--divider)] text-[var(--text-primary)]">
                            L4 情景记忆 · {l4Count}
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })()}

                {recalledMemories.map((item, idx) => {
                  const info = classifyRecalledMemory(item);
                  const scorePct =
                    item.score != null ? `${Math.min(100, Math.round(item.score * 100))}%` : null;
                  return (
                    <div
                      key={`${item.memory_id}_${idx}`}
                      className={`rounded-2xl liquid-pill p-3 space-y-2 ${
                        item.has_conflict ? "ring-1 ring-amber-500/45" : ""
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5 flex-wrap min-w-0">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-semibold shrink-0 ${
                              info.layer === "L3"
                                ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                                : "bg-[var(--accent-soft)] text-[var(--text-primary)] border border-[var(--divider)]"
                            }`}
                          >
                            {info.layerLabel}
                          </span>
                          <span className="text-[11px] text-[var(--text-tertiary)] shrink-0">
                            {info.subLabel}
                          </span>
                          {item.entity && (
                            <span className="text-[11.5px] font-semibold text-[var(--text-primary)] truncate">
                              · {item.entity}
                            </span>
                          )}
                        </div>
                        {scorePct && (
                          <span
                            className="font-mono text-[10.5px] text-[var(--text-tertiary)] shrink-0"
                            title="本轮提问与该记忆的检索相关度"
                          >
                            匹配 {scorePct}
                          </span>
                        )}
                      </div>

                      <p className="text-[12.2px] text-[var(--text-secondary)] leading-relaxed m-0 break-words">
                        {info.cleanBody}
                      </p>

                      {item.has_conflict && (
                        <div className="flex items-center gap-1.5 text-[11px] text-amber-700 dark:text-amber-300 bg-amber-500/12 px-2.5 py-1 rounded-xl">
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                          <span>{item.conflict_hint || "存在待裁决记忆冲突"}</span>
                        </div>
                      )}

                      <div className="pt-0.5 flex justify-end">
                        <button
                          type="button"
                          onClick={() =>
                            openSettings(
                              "memory",
                              item.has_conflict
                                ? "conflicts"
                                : info.layer === "L4"
                                ? "episodes"
                                : "facts",
                              item.entity || ""
                            )
                          }
                          className="inline-flex items-center gap-1 text-[11px] font-semibold text-[var(--text-primary)] hover:underline cursor-pointer"
                        >
                          <span>{item.has_conflict ? "去裁决冲突" : "前往管理 / 纠错"}</span>
                          <ExternalLink className="w-3 h-3" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </>
            )}
          </div>
        )}

        {/* 4. 文件证据（自动列出全部证据 + Markdown 排版预览 / 源码切换） */}
        {inspectorTab === "artifact" && (
          <div className="space-y-3">
            {/* 自动列出的证据列表选择器 */}
            {availableArtifacts.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)] px-0.5">
                  <span>本会话归档证据（{availableArtifacts.length}）</span>
                  {loadingArtifactList && <RefreshCw className="w-3 h-3 animate-spin" />}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {availableArtifacts.map((item, idx) => {
                    const active = effectiveArtifactId === item.artifact_id;
                    const shortTitle = item.title
                      .replace(/^子节点\s+/, "")
                      .replace(/\s+完整输出$/, "");
                    return (
                      <button
                        key={item.artifact_id}
                        type="button"
                        onClick={() => inspectArtifact(item.artifact_id)}
                        className={`max-w-full inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-[11.5px] font-medium transition-colors cursor-pointer ${
                          active
                            ? "bg-[var(--accent)] text-[var(--accent-fg)] shadow-sm"
                            : "liquid-pill text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                        title={item.title}
                      >
                        <span className="font-mono text-[10px] opacity-70 shrink-0">
                          #{idx + 1}
                        </span>
                        <span className="truncate max-w-[200px]">{shortTitle}</span>
                        {item.lines != null && (
                          <span className="font-mono text-[10px] opacity-70 shrink-0">
                            {item.lines}行
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {!effectiveArtifactId ? (
              <div className="py-16 text-center text-[12.5px] text-[var(--text-tertiary)] space-y-2">
                <FileCode2 className="w-7 h-7 mx-auto opacity-35" />
                <div>当前会话暂无归档证据</div>
                <div className="text-[11.5px] opacity-80">
                  上传文件或运行多步复杂任务后，大段输出会自动沉淀在此供透明查阅。
                </div>
              </div>
            ) : loadingArtifact ? (
              <div className="py-12 flex items-center justify-center gap-2 text-[12.5px] text-[var(--text-tertiary)]">
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>正在加载证据内容…</span>
              </div>
            ) : artifactData ? (
              <div className="space-y-2.5">
                <div className="rounded-2xl liquid-pill p-3 space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-semibold text-[var(--text-primary)] truncate">
                        {artifactData.meta.title || artifactData.meta.artifact_id}
                      </div>
                      <div className="text-[11px] font-mono text-[var(--text-tertiary)]">
                        共 {artifactData.total_lines} 行 · {artifactData.meta.char_count} 字
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => void handleTogglePin()}
                      className={`shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer ${
                        artifactData.meta.pinned
                          ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                          : "bg-[var(--accent-soft)] text-[var(--text-secondary)]"
                      }`}
                    >
                      {artifactData.meta.pinned ? (
                        <>
                          <PinOff className="w-3 h-3" />
                          <span>已置顶</span>
                        </>
                      ) : (
                        <>
                          <Pin className="w-3 h-3" />
                          <span>置顶</span>
                        </>
                      )}
                    </button>
                  </div>

                  {/* 预览 / 源码切换 */}
                  <div className="flex items-center justify-between pt-1 border-t border-[var(--divider)]">
                    <div className="inline-flex p-0.5 rounded-full bg-[var(--accent-soft)] border border-[var(--divider)]">
                      <button
                        type="button"
                        onClick={() => setArtifactViewMode("preview")}
                        className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold cursor-pointer transition-colors ${
                          artifactViewMode === "preview"
                            ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                            : "text-[var(--text-secondary)]"
                        }`}
                      >
                        <Eye className="w-3 h-3" />
                        <span>排版预览</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setArtifactViewMode("source")}
                        className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold cursor-pointer transition-colors ${
                          artifactViewMode === "source"
                            ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                            : "text-[var(--text-secondary)]"
                        }`}
                      >
                        <Code2 className="w-3 h-3" />
                        <span>原文源码</span>
                      </button>
                    </div>
                    <span className="font-mono text-[10px] text-[var(--text-tertiary)]">
                      {artifactData.meta.artifact_id}
                    </span>
                  </div>
                </div>

                {artifactViewMode === "preview" ? (
                  <div className="rounded-2xl liquid-pill p-3.5 max-h-[520px] overflow-y-auto text-[13px]">
                    <MarkdownContent
                      content={stripArtifactLineNumbers(artifactData.content)}
                      onArtifactClick={inspectArtifact}
                    />
                  </div>
                ) : (
                  <div className="rounded-2xl bg-[var(--code-bg)] border border-[var(--code-border)] overflow-x-auto max-h-[520px]">
                    <pre className="m-0 p-3 font-mono text-[11.5px] leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap break-all">
                      {artifactData.content}
                    </pre>
                  </div>
                )}
              </div>
            ) : (
              <div className="py-12 text-center text-[12.5px] text-rose-500">
                未能加载文件证据
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
