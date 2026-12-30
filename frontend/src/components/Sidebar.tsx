/** Codex 风格极简液态玻璃侧栏：以本地项目文件夹分组管理多会话 + 项目记忆入口 + 统一「管家设置」 */

import React, { useEffect, useMemo, useState } from "react";
import {
  Brain,
  ChevronDown,
  ChevronRight,
  Clock3,
  Folder,
  FolderOpen,
  FolderPlus,
  Loader2,
  MessageSquare,
  Plus,
  RotateCw,
  Settings2,
  Trash2,
} from "lucide-react";
import {
  extractFolderBasename,
  normalizeWorkspaceKey,
  useLucidStore,
} from "../store/useLucidStore";
import type { SessionInfo } from "../types/lucid";
import { desktopBridge, type DesktopInfo } from "../utils/desktop";
import { formatRelativeTime } from "../utils/format";
import { NomiAvatar } from "./NomiAvatar";

interface ProjectGroup {
  key: string;
  workspacePath: string;
  folderName: string;
  memoryScope: string;
  latestUpdatedAt: string;
  sessions: SessionInfo[];
}

export const Sidebar: React.FC = () => {
  const {
    sessions,
    loadingSessions,
    currentSessionId,
    selectSession,
    createSession,
    pickAndCreateWorkspaceSession,
    deleteSession,
    health,
    pendingApprovals,
    pendingConflictsCount,
    activeRunsBySession,
    openSettings,
    isStreaming,
    initApp,
    pushToast,
  } = useLucidStore();

  const [desktopInfo, setDesktopInfo] = useState<DesktopInfo | null>(null);
  const [restartingBackend, setRestartingBackend] = useState(false);
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (!desktopBridge.isDesktop()) return;
    void desktopBridge.getInfo().then((info) => {
      if (info) setDesktopInfo(info);
    });
  }, [health?.database_connected]);

  const { projectGroups, standaloneSessions } = useMemo(() => {
    const groupMap = new Map<string, ProjectGroup>();
    const standalone: SessionInfo[] = [];

    for (const s of sessions) {
      const wsKey = normalizeWorkspaceKey(s.workspace_path);
      if (wsKey && s.workspace_path) {
        const existing = groupMap.get(wsKey);
        if (existing) {
          existing.sessions.push(s);
          if (s.updated_at > existing.latestUpdatedAt) {
            existing.latestUpdatedAt = s.updated_at;
          }
          if (!existing.memoryScope && s.memory_scope) {
            existing.memoryScope = s.memory_scope;
          }
        } else {
          groupMap.set(wsKey, {
            key: wsKey,
            workspacePath: s.workspace_path,
            folderName: extractFolderBasename(s.workspace_path) || s.workspace_path,
            memoryScope: s.memory_scope || "global",
            latestUpdatedAt: s.updated_at,
            sessions: [s],
          });
        }
      } else {
        standalone.push(s);
      }
    }

    const groups = Array.from(groupMap.values()).sort((a, b) =>
      b.latestUpdatedAt.localeCompare(a.latestUpdatedAt)
    );
    return { projectGroups: groups, standaloneSessions: standalone };
  }, [sessions]);

  // 当选中某个项目内的会话时，自动展开该项目组
  useEffect(() => {
    if (!currentSessionId) return;
    const cur = sessions.find((s) => s.session_id === currentSessionId);
    const key = normalizeWorkspaceKey(cur?.workspace_path);
    if (key && collapsedGroups[key]) {
      setCollapsedGroups((prev) => ({ ...prev, [key]: false }));
    }
  }, [collapsedGroups, currentSessionId, sessions]);

  const handleRestartBackend = async () => {
    setRestartingBackend(true);
    try {
      const msg = await desktopBridge.restartBackend();
      pushToast("info", msg || "正在重启本地 Lucid 后端…");
      window.setTimeout(() => void initApp(), 1800);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "重启本地后端失败");
    } finally {
      setRestartingBackend(false);
    }
  };

  const totalAlerts = pendingApprovals.length + pendingConflictsCount;
  const anyBackgroundRunning =
    isStreaming ||
    Object.values(activeRunsBySession).some(
      (r) => r.status === "running" || r.status === "queued"
    );

  const renderSessionRow = (s: SessionInfo, inProjectGroup: boolean) => {
    const isSelected = currentSessionId === s.session_id;
    const isTaskSession = s.session_type === "task";
    const bgRun = activeRunsBySession[s.session_id];
    const isBgRunning = bgRun && (bgRun.status === "running" || bgRun.status === "queued");
    const isBgInterrupted = bgRun && bgRun.status === "paused_interrupted";

    return (
      <div
        key={s.session_id}
        onClick={() => void selectSession(s.session_id)}
        className={`group relative flex items-center gap-2 rounded-xl transition-colors duration-150 cursor-pointer ${
          inProjectGroup ? "px-2.5 py-2" : "px-3 py-2.5 rounded-2xl"
        } ${
          isSelected
            ? "liquid-glass-strong text-[var(--text-primary)]"
            : "hover:bg-white/45 dark:hover:bg-white/[0.06] text-[var(--text-secondary)]"
        }`}
        title={s.title || "新对话"}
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
          <div className="text-[12.5px] font-medium truncate leading-snug">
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
            className="opacity-0 group-hover:opacity-100 p-1 rounded-lg hover:bg-rose-500/15 hover:text-rose-500 transition-opacity duration-150 cursor-pointer shrink-0"
            title="删除对话"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        )}
      </div>
    );
  };

  return (
    <aside className="w-[260px] shrink-0 h-full flex flex-col liquid-glass rounded-[28px] overflow-hidden select-none">
      {/* 极简品牌顶栏 */}
      <div className="px-4 pt-4 pb-2.5 flex items-center justify-between">
        <div className="flex items-center gap-2.5 min-w-0">
          <NomiAvatar size={34} mood={anyBackgroundRunning ? "thinking" : "idle"} interactive />
          <div className="leading-none min-w-0">
            <div className="text-[15px] font-bold tracking-tight text-[var(--text-primary)]">
              Lucid
            </div>
            <div className="text-[9.5px] font-mono tracking-wider text-[var(--text-tertiary)] mt-0.5">
              TRANSPARENT AI
            </div>
          </div>
        </div>
      </div>

      {/* 独立舒展的双操作胶囊栏：绝不挤窄折行 */}
      <div className="px-3 pb-2.5 grid grid-cols-2 gap-1.5">
        <button
          type="button"
          onClick={() => void createSession("新对话")}
          className="inline-flex items-center justify-center gap-1.5 px-2.5 py-2 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold whitespace-nowrap hover:opacity-85 active:scale-[0.98] transition-all cursor-pointer shadow-sm"
          title="新建普通对话"
        >
          <Plus className="w-3.5 h-3.5 shrink-0" />
          <span>新对话</span>
        </button>

        <button
          type="button"
          onClick={() => void pickAndCreateWorkspaceSession()}
          className="inline-flex items-center justify-center gap-1.5 px-2.5 py-2 rounded-full liquid-pill text-[12px] font-medium whitespace-nowrap text-[var(--text-primary)] hover:bg-[var(--accent-soft)] active:scale-[0.98] transition-all cursor-pointer"
          title="选择本地项目文件夹（按项目组织多会话并启用项目记忆）"
        >
          <FolderPlus className="w-3.5 h-3.5 shrink-0" />
          <span>打开项目</span>
        </button>
      </div>

      {/* 项目文件夹分组树 + 普通对话列表 */}
      <div className="flex-1 overflow-y-auto px-2.5 py-1 space-y-3">
        {loadingSessions && sessions.length === 0 ? (
          <div className="px-3 py-8 text-center text-[12px] text-[var(--text-tertiary)]">
            加载中…
          </div>
        ) : sessions.length === 0 ? (
          <div className="px-3 py-10 text-center text-[12px] text-[var(--text-tertiary)]">
            点击上方开启新对话或打开本地项目
          </div>
        ) : (
          <>
            {/* 1. 项目文件夹分区（类 Codex） */}
            {projectGroups.length > 0 && (
              <div className="space-y-1.5">
                <div className="px-2 flex items-center justify-between text-[10.5px] font-semibold tracking-wide text-[var(--text-tertiary)]">
                  <span>项目工作区</span>
                  <span className="font-mono opacity-80">{projectGroups.length}</span>
                </div>

                <div className="space-y-1">
                  {projectGroups.map((group) => {
                    const isCollapsed = Boolean(collapsedGroups[group.key]);
                    const hasActiveSession = group.sessions.some(
                      (s) => s.session_id === currentSessionId
                    );
                    const hasBgRunning = group.sessions.some((s) => {
                      const r = activeRunsBySession[s.session_id];
                      return r && (r.status === "running" || r.status === "queued");
                    });

                    return (
                      <div key={group.key} className="space-y-0.5">
                        {/* 项目目录头 */}
                        <div
                          onClick={() =>
                            setCollapsedGroups((prev) => ({
                              ...prev,
                              [group.key]: !prev[group.key],
                            }))
                          }
                          className={`group/proj flex items-center justify-between gap-1 px-2 py-1.5 rounded-xl cursor-pointer transition-colors ${
                            hasActiveSession
                              ? "bg-[var(--accent-soft)] text-[var(--text-primary)]"
                              : "hover:bg-white/40 dark:hover:bg-white/[0.05] text-[var(--text-secondary)]"
                          }`}
                          title={`${group.workspacePath}（${group.sessions.length} 个对话 · 拥有独立项目记忆）`}
                        >
                          <div className="flex items-center gap-1.5 min-w-0 flex-1">
                            {isCollapsed ? (
                              <ChevronRight className="w-3.5 h-3.5 shrink-0 text-[var(--text-tertiary)]" />
                            ) : (
                              <ChevronDown className="w-3.5 h-3.5 shrink-0 text-[var(--text-tertiary)]" />
                            )}
                            {isCollapsed ? (
                              <Folder className="w-3.5 h-3.5 shrink-0 text-[var(--text-primary)]" />
                            ) : (
                              <FolderOpen className="w-3.5 h-3.5 shrink-0 text-[var(--text-primary)]" />
                            )}
                            <span className="text-[12.5px] font-semibold truncate text-[var(--text-primary)]">
                              {group.folderName}
                            </span>
                            {hasBgRunning && isCollapsed && (
                              <Loader2 className="w-3 h-3 shrink-0 animate-spin text-[var(--text-primary)]" />
                            )}
                          </div>

                          <div className="flex items-center gap-0.5 shrink-0">
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                openSettings("memory", "facts", "", group.memoryScope);
                              }}
                              className="p-1 rounded-lg text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-black/8 dark:hover:bg-white/12 transition-colors cursor-pointer"
                              title={`查看「${group.folderName}」的项目记忆`}
                            >
                              <Brain className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setCollapsedGroups((prev) => ({
                                  ...prev,
                                  [group.key]: false,
                                }));
                                void createSession("新对话", group.workspacePath);
                              }}
                              className="p-1 rounded-lg text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-black/8 dark:hover:bg-white/12 transition-colors cursor-pointer"
                              title={`在「${group.folderName}」下新建对话`}
                            >
                              <Plus className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>

                        {/* 该项目文件夹下的多个对话 */}
                        {!isCollapsed && (
                          <div className="ml-3.5 pl-2 border-l border-[var(--divider)] space-y-0.5">
                            {group.sessions.map((s) => renderSessionRow(s, true))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* 2. 普通对话与定时提醒分区 */}
            {standaloneSessions.length > 0 && (
              <div className="space-y-1">
                {projectGroups.length > 0 && (
                  <div className="px-2 flex items-center justify-between text-[10.5px] font-semibold tracking-wide text-[var(--text-tertiary)]">
                    <span>普通对话</span>
                    <span className="font-mono opacity-80">{standaloneSessions.length}</span>
                  </div>
                )}
                <div className="space-y-0.5">
                  {standaloneSessions.map((s) => renderSessionRow(s, false))}
                </div>
              </div>
            )}
          </>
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
              pendingConflictsCount > 0 ? "conflicts" : undefined,
              undefined,
              "all"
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

        {desktopInfo?.is_desktop && (
          <div className="px-2 flex items-center justify-between gap-1.5">
            <button
              type="button"
              onClick={() => void desktopBridge.openWorkspaceDir()}
              className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-[var(--accent-soft)] hover:bg-black/10 dark:hover:bg-white/12 text-[11px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
              title={`打开 Lucid 数据目录：${desktopInfo.workspace_dir}`}
            >
              <FolderOpen className="w-3.5 h-3.5 shrink-0" />
              <span>数据目录</span>
            </button>
            <button
              type="button"
              disabled={restartingBackend}
              onClick={() => void handleRestartBackend()}
              className="inline-flex items-center justify-center gap-1 px-2.5 py-1.5 rounded-xl bg-[var(--accent-soft)] hover:bg-black/10 dark:hover:bg-white/12 text-[11px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer disabled:opacity-50"
              title="重启托管的本地 Python 后端服务"
            >
              <RotateCw className={`w-3 h-3 shrink-0 ${restartingBackend ? "animate-spin" : ""}`} />
              <span>重启</span>
            </button>
            {desktopInfo.shortcut && (
              <span
                className="px-2 py-1 rounded-xl bg-[var(--accent-soft)] font-mono text-[10px] text-[var(--text-tertiary)] shrink-0"
                title="全局唤出快捷键"
              >
                {desktopInfo.shortcut}
              </span>
            )}
          </div>
        )}

        <div className="px-3 pb-0.5 flex items-center justify-between text-[11px] text-[var(--text-tertiary)]">
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                health?.database_connected
                  ? "bg-emerald-500 shadow-[0_0_6px_rgba(16,185,129,0.7)]"
                  : desktopInfo?.is_desktop
                  ? "bg-amber-500 animate-pulse"
                  : "bg-rose-500"
              }`}
            />
            <span className="truncate">
              {health?.database_connected
                ? "本地管家在线"
                : desktopInfo?.is_desktop
                ? "正在连接本地后端…"
                : "服务未连接"}
            </span>
          </div>
          {health?.version && <span className="font-mono opacity-75">v{health.version}</span>}
        </div>
      </div>
    </aside>
  );
};
