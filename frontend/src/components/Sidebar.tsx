/** Codex 风格极简液态玻璃侧栏：干净对话列表 + 统一「管家设置」入口 */

import React from "react";
import {
  Clock3,
  Loader2,
  MessageSquare,
  Plus,
  Settings2,
  Trash2,
} from "lucide-react";
import { useLucidStore } from "../store/useLucidStore";
import { formatRelativeTime } from "../utils/format";
import { NomiAvatar } from "./NomiAvatar";

export const Sidebar: React.FC = () => {
  const {
    sessions,
    loadingSessions,
    currentSessionId,
    selectSession,
    createSession,
    deleteSession,
    health,
    pendingApprovals,
    pendingConflictsCount,
    activeRunsBySession,
    openSettings,
    isStreaming,
  } = useLucidStore();

  const totalAlerts = pendingApprovals.length + pendingConflictsCount;
  const anyBackgroundRunning =
    isStreaming ||
    Object.values(activeRunsBySession).some(
      (r) => r.status === "running" || r.status === "queued"
    );

  return (
    <aside className="w-[248px] shrink-0 h-full flex flex-col liquid-glass rounded-[28px] overflow-hidden select-none">
      {/* 极简品牌顶栏 + 新建对话 */}
      <div className="px-4 pt-4 pb-3 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <NomiAvatar size={34} mood={anyBackgroundRunning ? "thinking" : "idle"} interactive />
          <div className="leading-none">
            <div className="text-[15px] font-bold tracking-tight text-[var(--text-primary)]">
              Lucid
            </div>
            <div className="text-[9.5px] font-mono tracking-wider text-[var(--text-tertiary)] mt-0.5">
              TRANSPARENT AI
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => void createSession("新对话")}
          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 active:scale-95 transition-all cursor-pointer shadow-sm"
          title="新建对话"
        >
          <Plus className="w-3.5 h-3.5" />
          <span>新对话</span>
        </button>
      </div>

      {/* 统一干净的对话列表（自动融合定时任务的主动汇报，无需切页） */}
      <div className="flex-1 overflow-y-auto px-2.5 py-1 space-y-0.5">
        {loadingSessions && sessions.length === 0 ? (
          <div className="px-3 py-8 text-center text-[12px] text-[var(--text-tertiary)]">
            加载中…
          </div>
        ) : sessions.length === 0 ? (
          <div className="px-3 py-10 text-center text-[12px] text-[var(--text-tertiary)]">
            点击右上角开启新对话
          </div>
        ) : (
          sessions.map((s) => {
            const isSelected = currentSessionId === s.session_id;
            const isTaskSession = s.session_type === "task";
            const bgRun = activeRunsBySession[s.session_id];
            const isBgRunning = bgRun && (bgRun.status === "running" || bgRun.status === "queued");
            const isBgInterrupted = bgRun && bgRun.status === "paused_interrupted";
            return (
              <div
                key={s.session_id}
                onClick={() => void selectSession(s.session_id)}
                className={`group relative flex items-center gap-2.5 px-3 py-2.5 rounded-2xl transition-colors duration-150 cursor-pointer ${
                  isSelected
                    ? "liquid-glass-strong text-[var(--text-primary)]"
                    : "hover:bg-white/45 dark:hover:bg-white/[0.06] text-[var(--text-secondary)]"
                }`}
              >
                {isBgRunning ? (
                  <Loader2 className="w-3.5 h-3.5 shrink-0 text-[var(--text-primary)] animate-spin" />
                ) : isTaskSession ? (
                  <Clock3
                    className={`w-3.5 h-3.5 shrink-0 ${
                      isSelected ? "text-[var(--accent)]" : "text-amber-500/80"
                    }`}
                  />
                ) : (
                  <MessageSquare
                    className={`w-3.5 h-3.5 shrink-0 ${
                      isSelected ? "text-[var(--accent)]" : "text-[var(--text-tertiary)] opacity-70"
                    }`}
                  />
                )}

                <div className="min-w-0 flex-1">
                  <div className="text-[13px] font-medium truncate leading-snug">
                    {s.title || "新对话"}
                  </div>
                  <div className="text-[10.5px] text-[var(--text-tertiary)] truncate flex items-center gap-1">
                    {isBgRunning ? (
                      <span className="text-[var(--text-primary)] font-medium">后台执行中…</span>
                    ) : isBgInterrupted ? (
                      <span className="text-amber-600 dark:text-amber-400 font-medium">
                        已挂起 · 可续跑
                      </span>
                    ) : (
                      <>
                        {isTaskSession ? "自动提醒 · " : ""}
                        {formatRelativeTime(s.updated_at)}
                      </>
                    )}
                  </div>
                </div>

                {!isTaskSession && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void deleteSession(s.session_id);
                    }}
                    className="opacity-0 group-hover:opacity-100 p-1 rounded-lg hover:bg-rose-500/15 hover:text-rose-500 transition-opacity duration-150 cursor-pointer"
                    title="删除对话"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* 底部极简「管家设置」入口 + 轻状态灯 */}
      <div className="p-2.5 border-t border-[var(--divider)] space-y-2">
        <button
          type="button"
          onClick={() =>
            openSettings(
              pendingApprovals.length > 0
                ? "approvals"
                : pendingConflictsCount > 0
                ? "memory"
                : "memory",
              pendingConflictsCount > 0 ? "conflicts" : undefined
            )
          }
          className="w-full flex items-center justify-between px-3 py-2.5 rounded-2xl hover:bg-white/50 dark:hover:bg-white/[0.07] text-[13px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors duration-150 cursor-pointer"
        >
          <span className="flex items-center gap-2.5">
            <Settings2 className="w-4 h-4 text-[var(--text-tertiary)]" />
            <span>管家设置</span>
          </span>
          {totalAlerts > 0 && (
            <span className="min-w-[20px] h-5 px-1.5 rounded-full text-[11px] font-bold flex items-center justify-center bg-[var(--accent)] text-[var(--accent-fg)]">
              {totalAlerts}
            </span>
          )}
        </button>

        <div className="px-3 pb-0.5 flex items-center justify-between text-[11px] text-[var(--text-tertiary)]">
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                health?.database_connected
                  ? "bg-emerald-500 shadow-[0_0_6px_rgba(16,185,129,0.7)]"
                  : "bg-rose-500"
              }`}
            />
            <span className="truncate">
              {health?.database_connected ? "本地管家在线" : "服务未连接"}
            </span>
          </div>
          {health?.version && <span className="font-mono opacity-75">v{health.version}</span>}
        </div>
      </div>
    </aside>
  );
};
