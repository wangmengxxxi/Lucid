/** 黑白质感交互式 SVG 流光协作 DAG 图 */

import React, { useMemo } from "react";
import { motion } from "framer-motion";
import { FileCode2, GitBranch, Layers, Sparkles } from "lucide-react";
import type { DAGNodeRecord, DAGRunRecord } from "../types/lucid";
import { formatDuration, getNodeStatusMeta } from "../utils/format";

interface DagGraphViewProps {
  dag: DAGRunRecord;
  selectedNodeId: string | null;
  onSelectNode: (nodeId: string | null) => void;
  onInspectArtifact: (artifactId: string) => void;
}

interface PositionedNode {
  record: DAGNodeRecord;
  level: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export const DagGraphView: React.FC<DagGraphViewProps> = ({
  dag,
  selectedNodeId,
  onSelectNode,
  onInspectArtifact,
}) => {
  const layout = useMemo(() => {
    const planOrder = dag.plan?.nodes?.map((n) => n.node_id) ?? Object.keys(dag.nodes);
    const allNodes: DAGNodeRecord[] = planOrder
      .map((id) => dag.nodes[id])
      .filter((x): x is DAGNodeRecord => Boolean(x));

    for (const key of Object.keys(dag.nodes)) {
      if (!planOrder.includes(key)) allNodes.push(dag.nodes[key]);
    }

    const depthMap = new Map<string, number>();
    const calcDepth = (id: string, stack = new Set<string>()): number => {
      if (depthMap.has(id)) return depthMap.get(id)!;
      if (stack.has(id)) return 0;
      stack.add(id);
      const node = dag.nodes[id];
      if (!node || !node.depends_on || node.depends_on.length === 0) {
        depthMap.set(id, 0);
        return 0;
      }
      const parentMax = Math.max(
        ...node.depends_on.map((dep) => (dag.nodes[dep] ? calcDepth(dep, stack) : -1))
      );
      const d = parentMax + 1;
      depthMap.set(id, d);
      return d;
    };

    allNodes.forEach((n) => calcDepth(n.node_id));

    const layers = new Map<number, DAGNodeRecord[]>();
    for (const n of allNodes) {
      const lvl = depthMap.get(n.node_id) ?? 0;
      const list = layers.get(lvl) ?? [];
      list.push(n);
      layers.set(lvl, list);
    }

    const sortedLevels = Array.from(layers.keys()).sort((a, b) => a - b);
    const baseWidth = 348;
    const padX = 4;
    const padY = 10;
    const gapY = 32;
    const nodeHeight = 96;

    // 根据每层最大并发数自适应画布宽度（1~3 路并发一屏完整呈现，4+ 路优雅横滑）
    let canvasWidth = baseWidth;
    for (const lvl of sortedLevels) {
      const cols = (layers.get(lvl) ?? []).length;
      const gapX = cols >= 3 ? 8 : 12;
      const minW = cols >= 3 ? 108 : 148;
      const needed = padX * 2 + cols * minW + Math.max(0, cols - 1) * gapX;
      if (needed > canvasWidth) canvasWidth = needed;
    }

    const positioned: PositionedNode[] = [];
    const posMap = new Map<string, PositionedNode>();

    sortedLevels.forEach((lvl, rowIdx) => {
      const row = layers.get(lvl) ?? [];
      const cols = row.length;
      const gapX = cols >= 3 ? 8 : 12;
      const minW = cols >= 3 ? 108 : 148;
      const availW = canvasWidth - padX * 2 - gapX * (cols - 1);
      const nodeW = Math.max(minW, Math.floor(availW / cols));
      const totalRowW = nodeW * cols + gapX * (cols - 1);
      const startX = Math.max(padX, Math.floor((canvasWidth - totalRowW) / 2));
      const y = padY + rowIdx * (nodeHeight + gapY);

      row.forEach((rec, colIdx) => {
        const item: PositionedNode = {
          record: rec,
          level: lvl,
          x: startX + colIdx * (nodeW + gapX),
          y,
          width: nodeW,
          height: nodeHeight,
        };
        positioned.push(item);
        posMap.set(rec.node_id, item);
      });
    });

    const totalHeight = Math.max(
      140,
      padY * 2 + sortedLevels.length * nodeHeight + Math.max(0, sortedLevels.length - 1) * gapY
    );

    const edges: Array<{
      id: string;
      from: PositionedNode;
      to: PositionedNode;
      active: boolean;
      done: boolean;
    }> = [];

    for (const item of positioned) {
      for (const dep of item.record.depends_on ?? []) {
        const parent = posMap.get(dep);
        if (!parent) continue;
        const active =
          item.record.status === "running" ||
          item.record.status === "waiting_approval" ||
          parent.record.status === "running";
        const done = parent.record.status === "succeeded" && item.record.status === "succeeded";
        edges.push({
          id: `${parent.record.node_id}->${item.record.node_id}`,
          from: parent,
          to: item,
          active,
          done,
        });
      }
    }

    return { positioned, edges, width: canvasWidth, height: totalHeight };
  }, [dag]);

  const dagStatusBadge = useMemo(() => {
    switch (dag.status) {
      case "running":
        return { label: "并发执行中", cls: "bg-[var(--accent)] text-[var(--accent-fg)]" };
      case "waiting_approval":
        return { label: "待人工确认", cls: "bg-amber-500/15 text-amber-700 dark:text-amber-300" };
      case "succeeded":
        return { label: "全部完成", cls: "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300" };
      case "partial_succeeded":
        return { label: "部分完成", cls: "bg-amber-500/15 text-amber-700 dark:text-amber-300" };
      case "failed":
        return { label: "执行失败", cls: "bg-rose-500/15 text-rose-600 dark:text-rose-300" };
      default:
        return { label: "规划中", cls: "bg-[var(--accent-soft)] text-[var(--text-primary)]" };
    }
  }, [dag.status]);

  return (
    <div className="space-y-3">
      {/* 协作概览卡片 */}
      <div className="rounded-2xl liquid-pill p-3 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)] min-w-0">
            <GitBranch className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate">{dag.goal}</span>
          </div>
          <span className={`shrink-0 px-2 py-0.5 rounded-full text-[10.5px] font-semibold ${dagStatusBadge.cls}`}>
            {dagStatusBadge.label}
          </span>
        </div>
        <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)]">
          <span className="inline-flex items-center gap-1">
            <Layers className="w-3 h-3" />
            {Object.keys(dag.nodes).length} 个节点
            {dag.replan_count > 0 ? ` · 动态调整 ${dag.replan_count} 次` : ""}
          </span>
          {dag.duration_ms != null && (
            <span className="font-mono">{formatDuration(dag.duration_ms)}</span>
          )}
        </div>
      </div>

      {/* 黑白单色流光拓扑画布 */}
      <div className="relative overflow-x-auto pb-1">
        <div
          className="relative mx-auto text-[var(--text-primary)]"
          style={{ width: layout.width, height: layout.height }}
        >
          <svg
            width={layout.width}
            height={layout.height}
            className="absolute inset-0 pointer-events-none"
          >
            {layout.edges.map((edge) => {
              const x1 = edge.from.x + edge.from.width / 2;
              const y1 = edge.from.y + edge.from.height;
              const x2 = edge.to.x + edge.to.width / 2;
              const y2 = edge.to.y;
              const midY = (y1 + y2) / 2;
              const d = `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;
              return (
                <g key={edge.id}>
                  <path
                    d={d}
                    fill="none"
                    stroke="currentColor"
                    strokeOpacity={edge.active ? 0.85 : edge.done ? 0.42 : 0.2}
                    strokeWidth={edge.active ? 2 : 1.4}
                    className={edge.active ? "dag-edge-active" : undefined}
                  />
                  <circle
                    cx={x2}
                    cy={y2 - 2}
                    r={2.5}
                    fill="currentColor"
                    fillOpacity={edge.active ? 0.9 : edge.done ? 0.55 : 0.3}
                  />
                </g>
              );
            })}
          </svg>

          {layout.positioned.map(({ record, x, y, width, height }) => {
            const st = getNodeStatusMeta(record.status);
            const selected = selectedNodeId === record.node_id;
            return (
              <motion.div
                key={record.node_id}
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ type: "spring", stiffness: 360, damping: 28 }}
                onClick={() => onSelectNode(selected ? null : record.node_id)}
                style={{ left: x, top: y, width, height }}
                className={`absolute rounded-2xl p-2.5 flex flex-col justify-between cursor-pointer transition-all ${
                  selected
                    ? "liquid-glass-strong ring-2 ring-[var(--text-primary)]"
                    : "liquid-glass hover:liquid-glass-strong"
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className={`w-2 h-2 rounded-full shrink-0 ${st.dotClass}`} />
                    <span className="font-mono text-[10.5px] font-semibold text-[var(--text-tertiary)] truncate">
                      {record.node_id}
                    </span>
                  </div>
                  <span
                    className={`shrink-0 px-1.5 py-0.5 rounded-full text-[9.5px] font-semibold border ${st.badgeClass}`}
                  >
                    {st.label}
                  </span>
                </div>

                <div
                  className="text-[12px] font-semibold text-[var(--text-primary)] leading-tight line-clamp-2"
                  title={record.title}
                >
                  {record.title}
                </div>

                <div className="flex items-center justify-between gap-1 text-[10px] text-[var(--text-tertiary)]">
                  <div className="flex items-center gap-1 min-w-0 overflow-hidden">
                    {record.skills.slice(0, 1).map((sk) => (
                      <span
                        key={sk}
                        className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-md bg-[var(--accent-soft)] text-[var(--text-secondary)] truncate max-w-[92px]"
                      >
                        <Sparkles className="w-2.5 h-2.5 shrink-0" />
                        <span className="truncate">{sk}</span>
                      </span>
                    ))}
                    {record.artifact_id && (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onInspectArtifact(record.artifact_id!);
                        }}
                        className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-md bg-[var(--accent)] text-[var(--accent-fg)] cursor-pointer"
                        title={`查看证据 ${record.artifact_id}`}
                      >
                        <FileCode2 className="w-2.5 h-2.5" />
                        <span>证据</span>
                      </button>
                    )}
                  </div>
                  {record.duration_ms != null && (
                    <span className="font-mono shrink-0">{formatDuration(record.duration_ms)}</span>
                  )}
                </div>
              </motion.div>
            );
          })}
        </div>
      </div>

      {selectedNodeId && dag.nodes[selectedNodeId] && (
        <div className="rounded-2xl liquid-glass-strong p-3 space-y-2 text-[12px]">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-[var(--text-primary)]">
              节点审计 · {dag.nodes[selectedNodeId].node_id}
            </span>
            <button
              type="button"
              onClick={() => onSelectNode(null)}
              className="text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] underline cursor-pointer"
            >
              取消筛选
            </button>
          </div>
          <p className="text-[var(--text-secondary)] leading-relaxed m-0">
            {dag.nodes[selectedNodeId].summary || dag.nodes[selectedNodeId].goal}
          </p>
          {dag.nodes[selectedNodeId].tools_used.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {dag.nodes[selectedNodeId].tools_used.map((t) => (
                <span
                  key={t}
                  className="font-mono text-[10.5px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--text-secondary)]"
                >
                  {t}
                </span>
              ))}
            </div>
          )}
          {dag.nodes[selectedNodeId].error && (
            <div className="text-rose-600 dark:text-rose-300 font-mono text-[11px]">
              错误：{dag.nodes[selectedNodeId].error}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
