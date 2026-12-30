/** iOS System Settings 风格悬浮液态玻璃设置弹窗（统一收纳记忆、定时提醒、扩展工具与待确认记录） */

import React, { useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Brain, Clock3, Cpu, ShieldCheck, SlidersHorizontal, X } from "lucide-react";
import { useLucidStore, type SettingsTab } from "../store/useLucidStore";
import { ApprovalsView } from "./ApprovalsView";
import { LlmSettingsView } from "./LlmSettingsView";
import { McpSkillsView } from "./McpSkillsView";
import { MemoryView } from "./MemoryView";
import { TasksView } from "./TasksView";

export const SettingsModal: React.FC = () => {
  const {
    settingsOpen,
    settingsTab,
    setSettingsTab,
    closeSettings,
    pendingApprovals,
    pendingConflictsCount,
  } = useLucidStore();

  useEffect(() => {
    if (!settingsOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeSettings();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [closeSettings, settingsOpen]);

  const navItems: Array<{
    id: SettingsTab;
    label: string;
    icon: React.ComponentType<{ className?: string }>;
    badge?: number;
  }> = [
    { id: "models", label: "模型与端点", icon: SlidersHorizontal },
    { id: "memory", label: "记忆与画像", icon: Brain, badge: pendingConflictsCount },
    { id: "tasks", label: "定时提醒", icon: Clock3 },
    { id: "tools", label: "工具与技能", icon: Cpu },
    { id: "approvals", label: "待确认记录", icon: ShieldCheck, badge: pendingApprovals.length },
  ];

  return (
    <AnimatePresence>
      {settingsOpen && (
        <motion.div
          key="settings-overlay"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          onClick={closeSettings}
          className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6 bg-slate-900/20 dark:bg-black/50 backdrop-blur-md"
        >
          <motion.div
            key="settings-sheet"
            initial={{ opacity: 0, scale: 0.96, y: 12 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 10 }}
            transition={{ type: "spring", stiffness: 380, damping: 30 }}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[1040px] h-[84vh] max-h-[760px] liquid-glass-strong rounded-[32px] overflow-hidden flex flex-col sm:flex-row"
          >
            {/* 左侧 iOS 设置分类栏 */}
            <div className="sm:w-[216px] shrink-0 border-b sm:border-b-0 sm:border-r border-[var(--divider)] p-4 flex flex-col gap-1.5">
              <div className="flex items-center justify-between px-2 pb-2">
                <span className="text-[15px] font-bold tracking-tight text-[var(--text-primary)]">
                  管家设置
                </span>
                <button
                  type="button"
                  onClick={closeSettings}
                  className="sm:hidden w-7 h-7 rounded-full hover:bg-black/5 flex items-center justify-center text-[var(--text-tertiary)] cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="flex sm:flex-col gap-1 overflow-x-auto sm:overflow-visible">
                {navItems.map((item) => {
                  const Icon = item.icon;
                  const active = settingsTab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setSettingsTab(item.id)}
                      className={`shrink-0 flex items-center justify-between gap-2 px-3 py-2.5 rounded-2xl text-[13px] font-medium transition-colors duration-150 cursor-pointer ${
                        active
                          ? "bg-[var(--accent)] text-[var(--accent-fg)] shadow-sm"
                          : "text-[var(--text-secondary)] hover:bg-black/[0.04] dark:hover:bg-white/[0.06] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon className="w-4 h-4 shrink-0" />
                        <span>{item.label}</span>
                      </span>
                      {item.badge != null && item.badge > 0 && (
                        <span
                          className={`min-w-[18px] h-[18px] px-1.5 rounded-full text-[10.5px] font-bold flex items-center justify-center ${
                            active
                              ? "bg-white/20 dark:bg-black/20"
                              : "bg-[var(--accent)] text-[var(--accent-fg)]"
                          }`}
                        >
                          {item.badge}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 右侧设置详情内容区 */}
            <div className="flex-1 min-w-0 h-full flex flex-col overflow-hidden relative">
              <button
                type="button"
                onClick={closeSettings}
                className="hidden sm:flex absolute top-4 right-4 z-20 w-8 h-8 rounded-full liquid-pill items-center justify-center text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
                title="关闭设置 (Esc)"
              >
                <X className="w-4 h-4" />
              </button>

              <div className="flex-1 overflow-y-auto p-5 sm:p-6">
                {settingsTab === "models" && <LlmSettingsView />}
                {settingsTab === "memory" && <MemoryView />}
                {settingsTab === "tasks" && <TasksView />}
                {settingsTab === "tools" && <McpSkillsView />}
                {settingsTab === "approvals" && <ApprovalsView />}
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
