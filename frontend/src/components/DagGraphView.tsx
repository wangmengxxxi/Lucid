/** 黑白质感交互式 SVG 流光协作 DAG 图（支持缩放、拖拽平移、适配视野与小全屏沉浸模式） */

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "framer-motion";
import {
  FileCode2,
  GitBranch,
  Layers,
  Maximize2,
  Minimize2,
  Move,
  RotateCcw,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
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

const MIN_ZOOM = 0.45;
const MAX_ZOOM = 1.85;
const ZOOM_STEP = 0.15;

function clampZoom(z: number): number {
  return Math.round(Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, z)) * 100) / 100;
}

/** 按目标容器宽计算舒展的拓扑布局 */
function computeDagLayout(dag: DAGRunRecord, targetBaseWidth: number, spacious: boolean) {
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
  const padX = spacious ? 28 : 12;
  const padY = spacious ? 24 : 14;
  const gapY = spacious ? 44 : 34;
  const nodeHeight = spacious ? 110 : 98;

  // 保证并发多列节点有足够宽度展示标题与状态，避免被挤窄截断
  let canvasWidth = Math.max(348, targetBaseWidth);
  for (const lvl of sortedLevels) {
    const cols = (layers.get(lvl) ?? []).length;
    const gapX = spacious ? 22 : cols >= 3 ? 12 : 14;
    const minW = spacious ? 216 : cols >= 3 ? 144 : 168;
    const needed = padX * 2 + cols * minW + Math.max(0, cols - 1) * gapX;
    if (needed > canvasWidth) canvasWidth = needed;
  }

  const positioned: PositionedNode[] = [];
  const posMap = new Map<string, PositionedNode>();

  sortedLevels.forEach((lvl, rowIdx) => {
    const row = layers.get(lvl) ?? [];
    const cols = row.length;
    const gapX = spacious ? 22 : cols >= 3 ? 12 : 14;
    const minW = spacious ? 216 : cols >= 3 ? 144 : 168;
    const maxW = spacious ? 300 : 280;
    const availW = canvasWidth - padX * 2 - gapX * (cols - 1);
    const nodeW = Math.min(maxW, Math.max(minW, Math.floor(availW / cols)));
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
    180,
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
}

interface InteractiveCanvasProps {
  dag: DAGRunRecord;
  spacious: boolean;
  selectedNodeId: string | null;
  onSelectNode: (nodeId: string | null) => void;
  onInspectArtifact: (artifactId: string) => void;
  zoom: number;
  setZoom: React.Dispatch<React.SetStateAction<number>>;
  pan: { x: number; y: number };
  setPan: React.Dispatch<React.SetStateAction<{ x: number; y: number }>>;
  onLayoutMeasure?: (size: { width: number; height: number; viewportW: number; viewportH: number }) => void;
  directWheelZoom?: boolean;
  heightClass: string;
}

const InteractiveDagCanvas: React.FC<InteractiveCanvasProps> = ({
  dag,
  spacious,
  selectedNodeId,
  onSelectNode,
  onInspectArtifact,
  zoom,
  setZoom,
  pan,
  setPan,
  onLayoutMeasure,
  directWheelZoom = false,
  heightClass,
}) => {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const [viewportSize, setViewportSize] = useState({ width: spacious ? 820 : 360, height: spacious ? 620 : 420 });
  const [dragging, setDragging] = useState(false);
  const dragOriginRef = useRef({ mouseX: 0, mouseY: 0, panX: 0, panY: 0, moved: false });

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setViewportSize({ width: Math.round(rect.width), height: Math.round(rect.height) });
      }
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const layout = useMemo(
    () => computeDagLayout(dag, Math.max(348, viewportSize.width - 16), spacious),
    [dag, spacious, viewportSize.width]
  );

  useEffect(() => {
    onLayoutMeasure?.({
      width: layout.width,
      height: layout.height,
      viewportW: viewportSize.width,
      viewportH: viewportSize.height,
    });
  }, [layout.height, layout.width, onLayoutMeasure, viewportSize.height, viewportSize.width]);

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const target = e.target as HTMLElement;
    if (target.closest("[data-dag-node='true']") || target.closest("button")) return;
    e.preventDefault();
    dragOriginRef.current = {
      mouseX: e.clientX,
      mouseY: e.clientY,
      panX: pan.x,
      panY: pan.y,
      moved: false,
    };
    setDragging(true);
  };

  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: MouseEvent) => {
      const dx = e.clientX - dragOriginRef.current.mouseX;
      const dy = e.clientY - dragOriginRef.current.mouseY;
      if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
        dragOriginRef.current.moved = true;
      }
      setPan({
        x: Math.round(dragOriginRef.current.panX + dx),
        y: Math.round(dragOriginRef.current.panY + dy),
      });
    };
    const onUp = () => setDragging(false);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [dragging, setPan]);

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!directWheelZoom && !e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.1 : -0.1;
    setZoom((z) => clampZoom(z + delta));
  };

  return (
    <div
      ref={viewportRef}
      onMouseDown={handleMouseDown}
      onWheel={handleWheel}
      className={`relative w-full ${heightClass} rounded-2xl border border-[var(--divider)] bg-black/[0.02] dark:bg-white/[0.025] overflow-hidden select-none ${
        dragging ? "cursor-grabbing" : "cursor-grab"
      }`}
    >
      {/* 极淡点阵背景帮助感知平移缩放比例 */}
      <div
        className="pointer-events-none absolute inset-0 opacity-35"
        style={{
          backgroundImage:
            "radial-gradient(circle, var(--text-tertiary) 0.75px, transparent 0.75px)",
          backgroundSize: `${Math.max(12, Math.round(20 * zoom))}px ${Math.max(
            12,
            Math.round(20 * zoom)
          )}px`,
          backgroundPosition: `${pan.x}px ${pan.y}px`,
        }}
      />

      <div
        className="absolute top-0 left-0 origin-top-left"
        style={{
          transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          width: layout.width,
          height: layout.height,
        }}
      >
        <div
          className="relative text-[var(--text-primary)]"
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
                    strokeOpacity={edge.active ? 0.85 : edge.done ? 0.45 : 0.22}
                    strokeWidth={edge.active ? 2.1 : 1.5}
                    className={edge.active ? "dag-edge-active" : undefined}
                  />
                  <circle
                    cx={x2}
                    cy={y2 - 2}
                    r={2.8}
                    fill="currentColor"
                    fillOpacity={edge.active ? 0.92 : edge.done ? 0.58 : 0.32}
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
                data-dag-node="true"
                initial={{ opacity: 0, scale: 0.96 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ type: "spring", stiffness: 360, damping: 28 }}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectNode(selected ? null : record.node_id);
                }}
                style={{ left: x, top: y, width, height }}
                className={`absolute rounded-2xl p-2.5 flex flex-col justify-between cursor-pointer transition-all ${
                  selected
                    ? "liquid-glass-strong ring-2 ring-[var(--text-primary)] shadow-md"
                    : "liquid-glass hover:liquid-glass-strong"
                }`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1.5 min-w-0">
                    <span className={`w-2 h-2 rounded-full shrink-0 ${st.dotClass}`} />
                    <span
                      className="font-mono text-[10.5px] font-semibold text-[var(--text-tertiary)] truncate"
                      title={record.node_id}
                    >
                      {record.node_id}
                    </span>
                  </div>
                  <span
                    className={`shrink-0 px-1.5 py-0.5 rounded-full text-[9.5px] font-semibold border whitespace-nowrap ${st.badgeClass}`}
                  >
                    {st.label}
                  </span>
                </div>

                <div
                  className={`${
                    spacious ? "text-[13px]" : "text-[12px]"
                  } font-semibold text-[var(--text-primary)] leading-snug line-clamp-2`}
                  title={record.title}
                >
                  {record.title}
                </div>

                <div className="flex items-center justify-between gap-1 text-[10px] text-[var(--text-tertiary)]">
                  <div className="flex items-center gap-1 min-w-0 overflow-hidden">
                    {record.skills.slice(0, 1).map((sk) => (
                      <span
                        key={sk}
                        className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-md bg-[var(--accent-soft)] text-[var(--text-secondary)] truncate max-w-[116px]"
                        title={sk}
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
                        className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-md bg-[var(--accent)] text-[var(--accent-fg)] cursor-pointer shrink-0"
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

      {/* 左下角轻交互提示 */}
      <div className="pointer-events-none absolute bottom-2 left-2.5 px-2 py-0.5 rounded-full bg-[var(--glass-surface-strong)]/80 backdrop-blur text-[10px] text-[var(--text-tertiary)] flex items-center gap-1 border border-[var(--divider)]">
        <Move className="w-2.5 h-2.5" />
        <span>{directWheelZoom ? "拖拽平移 · 滚轮缩放" : "拖拽平移 · Ctrl+滚轮缩放"}</span>
      </div>
    </div>
  );
};

export const DagGraphView: React.FC<DagGraphViewProps> = ({
  dag,
  selectedNodeId,
  onSelectNode,
  onInspectArtifact,
}) => {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [fullscreenOpen, setFullscreenOpen] = useState(false);
  const [fsZoom, setFsZoom] = useState(1);
  const [fsPan, setFsPan] = useState({ x: 0, y: 0 });

  const inlineMetricsRef = useRef({ width: 360, height: 360, viewportW: 360, viewportH: 400 });
  const fsMetricsRef = useRef({ width: 820, height: 560, viewportW: 860, viewportH: 640 });
  const didAutoFitDagRef = useRef<string | null>(null);
  const didAutoFitFsRef = useRef(false);

  const fitViewport = useCallback(
    (
      metrics: { width: number; height: number; viewportW: number; viewportH: number },
      applyZoom: React.Dispatch<React.SetStateAction<number>>,
      applyPan: React.Dispatch<React.SetStateAction<{ x: number; y: number }>>
    ) => {
      const pad = 16;
      const availW = Math.max(120, metrics.viewportW - pad * 2);
      const availH = Math.max(120, metrics.viewportH - pad * 2);
      const scaleW = availW / Math.max(1, metrics.width);
      const scaleH = availH / Math.max(1, metrics.height);
      const nextZoom = clampZoom(Math.min(1, scaleW, scaleH));
      const centeredX = Math.round((metrics.viewportW - metrics.width * nextZoom) / 2);
      const centeredY = Math.max(10, Math.round((metrics.viewportH - metrics.height * nextZoom) / 2));
      applyZoom(nextZoom);
      applyPan({ x: centeredX, y: centeredY });
    },
    []
  );

  const handleInlineMeasure = useCallback(
    (m: { width: number; height: number; viewportW: number; viewportH: number }) => {
      inlineMetricsRef.current = m;
      if (didAutoFitDagRef.current !== dag.dag_run_id && m.viewportW > 0) {
        didAutoFitDagRef.current = dag.dag_run_id;
        // 若图宽超出容器宽，默认先自适应缩小到刚好一屏看全；否则居中 100%
        const fitW = (m.viewportW - 16) / Math.max(1, m.width);
        const initialZoom = fitW < 0.98 ? clampZoom(fitW) : 1;
        setZoom(initialZoom);
        setPan({
          x: Math.round((m.viewportW - m.width * initialZoom) / 2),
          y: 6,
        });
      }
    },
    [dag.dag_run_id]
  );

  const handleFsMeasure = useCallback(
    (m: { width: number; height: number; viewportW: number; viewportH: number }) => {
      fsMetricsRef.current = m;
      if (!didAutoFitFsRef.current && m.viewportW > 0 && m.viewportH > 0) {
        didAutoFitFsRef.current = true;
        fitViewport(m, setFsZoom, setFsPan);
      }
    },
    [fitViewport]
  );

  useEffect(() => {
    if (!fullscreenOpen) {
      didAutoFitFsRef.current = false;
      return;
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFullscreenOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fullscreenOpen]);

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

  const orderedNodes = useMemo(() => {
    const planOrder = dag.plan?.nodes?.map((n) => n.node_id) ?? Object.keys(dag.nodes);
    const list: DAGNodeRecord[] = planOrder
      .map((id) => dag.nodes[id])
      .filter((x): x is DAGNodeRecord => Boolean(x));
    for (const key of Object.keys(dag.nodes)) {
      if (!planOrder.includes(key)) list.push(dag.nodes[key]);
    }
    return list;
  }, [dag]);

  const selectedNode = selectedNodeId ? dag.nodes[selectedNodeId] ?? null : null;

  return (
    <div className="space-y-2.5">
      {/* 协作概览卡片 */}
      <div className="rounded-2xl liquid-pill p-3 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-[12px] font-semibold text-[var(--text-primary)] min-w-0">
            <GitBranch className="w-3.5 h-3.5 shrink-0" />
            <span className="truncate" title={dag.goal}>
              {dag.goal}
            </span>
          </div>
          <span
            className={`shrink-0 px-2 py-0.5 rounded-full text-[10.5px] font-semibold ${dagStatusBadge.cls}`}
          >
            {dagStatusBadge.label}
          </span>
        </div>

        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-2 text-[11px] text-[var(--text-tertiary)]">
            <span className="inline-flex items-center gap-1">
              <Layers className="w-3 h-3" />
              {orderedNodes.length} 个节点
              {dag.replan_count > 0 ? ` · 调整 ${dag.replan_count} 次` : ""}
            </span>
            {dag.duration_ms != null && (
              <span className="font-mono">{formatDuration(dag.duration_ms)}</span>
            )}
          </div>

          {/* 缩放 / 适配 / 小全屏工具条 */}
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setZoom((z) => clampZoom(z - ZOOM_STEP))}
              className="p-1 rounded-lg hover:bg-[var(--accent-soft)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              title="缩小流程图"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setPan({
                  x: Math.round(
                    (inlineMetricsRef.current.viewportW - inlineMetricsRef.current.width) / 2
                  ),
                  y: 6,
                });
              }}
              className="px-1.5 py-0.5 rounded-md hover:bg-[var(--accent-soft)] font-mono text-[10.5px] font-semibold text-[var(--text-secondary)] cursor-pointer min-w-[40px] text-center"
              title="重置为 100%"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => clampZoom(z + ZOOM_STEP))}
              className="p-1 rounded-lg hover:bg-[var(--accent-soft)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              title="放大流程图"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => fitViewport(inlineMetricsRef.current, setZoom, setPan)}
              className="p-1 rounded-lg hover:bg-[var(--accent-soft)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              title="适配全部节点到当前视野"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setFullscreenOpen(true)}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[10.5px] font-semibold hover:opacity-85 cursor-pointer ml-0.5"
              title="小全屏展开查看完整协作流程图"
            >
              <Maximize2 className="w-3 h-3" />
              <span>放大</span>
            </button>
          </div>
        </div>
      </div>

      {/* 侧栏内交互式可缩放平移 DAG 画布 */}
      <InteractiveDagCanvas
        dag={dag}
        spacious={false}
        selectedNodeId={selectedNodeId}
        onSelectNode={onSelectNode}
        onInspectArtifact={onInspectArtifact}
        zoom={zoom}
        setZoom={setZoom}
        pan={pan}
        setPan={setPan}
        onLayoutMeasure={handleInlineMeasure}
        heightClass="h-[430px]"
      />

      {/* 选中节点快速审计卡 */}
      {selectedNode && (
        <div className="rounded-2xl liquid-glass-strong p-3 space-y-2 text-[12px]">
          <div className="flex items-center justify-between gap-2">
            <span className="font-semibold text-[var(--text-primary)] truncate">
              节点审计 · {selectedNode.node_id}
            </span>
            <button
              type="button"
              onClick={() => onSelectNode(null)}
              className="text-[11px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] underline cursor-pointer shrink-0"
            >
              取消筛选
            </button>
          </div>
          <p className="text-[var(--text-secondary)] leading-relaxed m-0">
            {selectedNode.summary || selectedNode.goal}
          </p>
          {selectedNode.tools_used.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {selectedNode.tools_used.map((t) => (
                <span
                  key={t}
                  className="font-mono text-[10.5px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--text-secondary)]"
                >
                  {t}
                </span>
              ))}
            </div>
          )}
          {selectedNode.error && (
            <div className="text-rose-600 dark:text-rose-300 font-mono text-[11px]">
              错误：{selectedNode.error}
            </div>
          )}
        </div>
      )}

      {/* 小全屏沉浸式 DAG 协作图弹窗（Portal 挂载至 body，不受侧栏裁切） */}
      {typeof document !== "undefined" &&
        createPortal(
          <AnimatePresence>
            {fullscreenOpen && (
              <motion.div
                key="dag-fullscreen-overlay"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.18 }}
                onClick={() => setFullscreenOpen(false)}
                className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 bg-slate-950/35 dark:bg-black/60 backdrop-blur-md"
              >
                <motion.div
                  key="dag-fullscreen-modal"
                  initial={{ opacity: 0, scale: 0.96, y: 12 }}
                  animate={{ opacity: 1, scale: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.96, y: 8 }}
                  transition={{ type: "spring", stiffness: 380, damping: 30 }}
                  onClick={(e) => e.stopPropagation()}
                  className="w-[92vw] max-w-[1360px] h-[86vh] max-h-[860px] liquid-glass-strong rounded-[30px] overflow-hidden flex flex-col"
                >
                  {/* 弹窗顶栏 */}
                  <div className="px-5 py-3.5 border-b border-[var(--divider)] flex items-center justify-between gap-3 flex-wrap">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div className="w-7 h-7 rounded-xl bg-[var(--accent)] text-[var(--accent-fg)] flex items-center justify-center shrink-0">
                        <GitBranch className="w-4 h-4" />
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-[14.5px] font-bold text-[var(--text-primary)] truncate max-w-[520px]">
                            {dag.goal}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full text-[10.5px] font-semibold ${dagStatusBadge.cls}`}
                          >
                            {dagStatusBadge.label}
                          </span>
                        </div>
                        <div className="text-[11px] text-[var(--text-tertiary)] font-mono flex items-center gap-2">
                          <span>{orderedNodes.length} 个协作节点</span>
                          {dag.replan_count > 0 && <span>· 动态重规划 {dag.replan_count} 次</span>}
                          {dag.duration_ms != null && (
                            <span>· 总耗时 {formatDuration(dag.duration_ms)}</span>
                          )}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => setFsZoom((z) => clampZoom(z - ZOOM_STEP))}
                        className="p-1.5 rounded-full liquid-pill text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                        title="缩小"
                      >
                        <ZoomOut className="w-4 h-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setFsZoom(1);
                          setFsPan({
                            x: Math.round(
                              (fsMetricsRef.current.viewportW - fsMetricsRef.current.width) / 2
                            ),
                            y: 20,
                          });
                        }}
                        className="px-2.5 py-1 rounded-full liquid-pill font-mono text-[11.5px] font-semibold text-[var(--text-primary)] cursor-pointer min-w-[52px] text-center"
                        title="重置为 100%"
                      >
                        {Math.round(fsZoom * 100)}%
                      </button>
                      <button
                        type="button"
                        onClick={() => setFsZoom((z) => clampZoom(z + ZOOM_STEP))}
                        className="p-1.5 rounded-full liquid-pill text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                        title="放大"
                      >
                        <ZoomIn className="w-4 h-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => fitViewport(fsMetricsRef.current, setFsZoom, setFsPan)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full liquid-pill text-[11.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                        title="一键适配全图"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        <span>适配全图</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setFullscreenOpen(false)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[11.5px] font-semibold hover:opacity-85 cursor-pointer ml-1"
                        title="退出小全屏 (Esc)"
                      >
                        <Minimize2 className="w-3.5 h-3.5" />
                        <span>收起</span>
                      </button>
                    </div>
                  </div>

                  {/* 弹窗内容：左侧沉浸大画布 + 右侧节点详情面板 */}
                  <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-4 p-4 overflow-hidden">
                    <div className="flex-1 min-w-0 min-h-0">
                      <InteractiveDagCanvas
                        dag={dag}
                        spacious={true}
                        selectedNodeId={selectedNodeId}
                        onSelectNode={onSelectNode}
                        onInspectArtifact={(aid) => {
                          setFullscreenOpen(false);
                          onInspectArtifact(aid);
                        }}
                        zoom={fsZoom}
                        setZoom={setFsZoom}
                        pan={fsPan}
                        setPan={setFsPan}
                        onLayoutMeasure={handleFsMeasure}
                        directWheelZoom={true}
                        heightClass="h-full min-h-[360px]"
                      />
                    </div>

                    {/* 右侧节点详情与快速目录 */}
                    <div className="lg:w-[320px] shrink-0 h-full overflow-y-auto rounded-2xl liquid-pill p-4 space-y-3">
                      {selectedNode ? (
                        <>
                          <div className="flex items-start justify-between gap-2">
                            <div className="min-w-0">
                              <div className="font-mono text-[11px] text-[var(--text-tertiary)]">
                                {selectedNode.node_id}
                              </div>
                              <div className="text-[14px] font-bold text-[var(--text-primary)] leading-snug mt-0.5">
                                {selectedNode.title}
                              </div>
                            </div>
                            <button
                              type="button"
                              onClick={() => onSelectNode(null)}
                              className="p-1 rounded-full hover:bg-[var(--accent-soft)] text-[var(--text-tertiary)] cursor-pointer shrink-0"
                              title="返回全部节点列表"
                            >
                              <X className="w-4 h-4" />
                            </button>
                          </div>

                          <div className="flex items-center gap-2 flex-wrap text-[11px]">
                            <span
                              className={`px-2 py-0.5 rounded-full font-semibold border ${
                                getNodeStatusMeta(selectedNode.status).badgeClass
                              }`}
                            >
                              {getNodeStatusMeta(selectedNode.status).label}
                            </span>
                            {selectedNode.duration_ms != null && (
                              <span className="font-mono text-[var(--text-tertiary)]">
                                耗时 {formatDuration(selectedNode.duration_ms)}
                              </span>
                            )}
                          </div>

                          <div className="space-y-1">
                            <div className="text-[11px] font-semibold text-[var(--text-tertiary)]">
                              任务目标
                            </div>
                            <p className="m-0 text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
                              {selectedNode.goal}
                            </p>
                          </div>

                          {selectedNode.summary && (
                            <div className="space-y-1">
                              <div className="text-[11px] font-semibold text-[var(--text-tertiary)]">
                                执行结论摘要
                              </div>
                              <p className="m-0 text-[12.5px] text-[var(--text-primary)] leading-relaxed whitespace-pre-wrap">
                                {selectedNode.summary}
                              </p>
                            </div>
                          )}

                          {selectedNode.skills.length > 0 && (
                            <div className="space-y-1">
                              <div className="text-[11px] font-semibold text-[var(--text-tertiary)]">
                                预装技能
                              </div>
                              <div className="flex flex-wrap gap-1.5">
                                {selectedNode.skills.map((sk) => (
                                  <span
                                    key={sk}
                                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[11px] text-[var(--text-secondary)]"
                                  >
                                    <Sparkles className="w-3 h-3" />
                                    {sk}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          {selectedNode.tools_used.length > 0 && (
                            <div className="space-y-1">
                              <div className="text-[11px] font-semibold text-[var(--text-tertiary)]">
                                已调用工具（{selectedNode.tools_used.length}）
                              </div>
                              <div className="flex flex-wrap gap-1">
                                {selectedNode.tools_used.map((t) => (
                                  <span
                                    key={t}
                                    className="font-mono text-[10.5px] px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--text-secondary)]"
                                  >
                                    {t}
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          {selectedNode.error && (
                            <div className="rounded-xl p-2.5 bg-rose-500/10 text-rose-600 dark:text-rose-300 font-mono text-[11.5px] break-words">
                              错误：{selectedNode.error}
                            </div>
                          )}

                          {selectedNode.artifact_id && (
                            <button
                              type="button"
                              onClick={() => {
                                setFullscreenOpen(false);
                                onInspectArtifact(selectedNode.artifact_id!);
                              }}
                              className="w-full inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 cursor-pointer"
                            >
                              <FileCode2 className="w-3.5 h-3.5" />
                              <span>查看完整节点证据</span>
                            </button>
                          )}
                        </>
                      ) : (
                        <>
                          <div className="text-[12.5px] font-bold text-[var(--text-primary)]">
                            全部协作节点（{orderedNodes.length}）
                          </div>
                          <div className="text-[11.5px] text-[var(--text-tertiary)]">
                            点击左侧画布或下方列表中的节点，即可查看完整执行摘要与调用工具。
                          </div>
                          <div className="space-y-1.5">
                            {orderedNodes.map((n) => {
                              const st = getNodeStatusMeta(n.status);
                              return (
                                <button
                                  key={n.node_id}
                                  type="button"
                                  onClick={() => onSelectNode(n.node_id)}
                                  className="w-full text-left p-2.5 rounded-xl bg-black/[0.025] dark:bg-white/[0.04] hover:bg-[var(--accent-soft)] transition-colors cursor-pointer space-y-1"
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <span className="flex items-center gap-1.5 font-mono text-[11px] text-[var(--text-tertiary)] truncate">
                                      <span className={`w-2 h-2 rounded-full shrink-0 ${st.dotClass}`} />
                                      {n.node_id}
                                    </span>
                                    <span
                                      className={`px-1.5 py-0.5 rounded-full text-[9.5px] font-semibold border shrink-0 ${st.badgeClass}`}
                                    >
                                      {st.label}
                                    </span>
                                  </div>
                                  <div className="text-[12px] font-semibold text-[var(--text-primary)] truncate">
                                    {n.title}
                                  </div>
                                </button>
                              );
                            })}
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                </motion.div>
              </motion.div>
            )}
          </AnimatePresence>,
          document.body
        )}
    </div>
  );
};
