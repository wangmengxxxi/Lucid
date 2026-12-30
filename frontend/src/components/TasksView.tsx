/** 管家设置内嵌面板：定时提醒总览（日常只需在对话里一句话安排，此处仅做总览与开关管理） */

import React, { useCallback, useEffect, useState } from "react";
import {
  Clock3,
  ExternalLink,
  MessageSquareText,
  Play,
  Power,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { lucidApi } from "../api/client";
import { useLucidStore } from "../store/useLucidStore";
import type { ScheduledTaskItem } from "../types/lucid";
import { formatDateTime } from "../utils/format";

export const TasksView: React.FC = () => {
  const { selectSession, closeSettings, sendMessage, pushToast } = useLucidStore();

  const [tasks, setTasks] = useState<ScheduledTaskItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [triggeringId, setTriggeringId] = useState<string | null>(null);

  const loadTasks = useCallback(async () => {
    setLoading(true);
    try {
      const list = await lucidApi.listTasks();
      setTasks(list);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "加载定时提醒失败");
    } finally {
      setLoading(false);
    }
  }, [pushToast]);

  useEffect(() => {
    void loadTasks();
  }, [loadTasks]);

  return (
    <div className="space-y-4 pr-8">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="m-0 text-[17px] font-bold tracking-tight">自动定时提醒总览</h2>
          <p className="m-0 text-[12px] text-[var(--text-tertiary)] mt-0.5">
            后台心跳自动准点唤醒执行并发送桌面通知，无需手动触发。
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadTasks()}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-secondary)] cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          <span>刷新</span>
        </button>
      </div>

      {/* 对话驱动引导条 */}
      <div className="rounded-2xl bg-[var(--accent-soft)] border border-[var(--accent)]/20 px-4 py-3 flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2.5 text-[12.5px] text-[var(--text-primary)]">
          <MessageSquareText className="w-4 h-4 text-[var(--accent)] shrink-0" />
          <span>
            直接回到主对话说一声（如“每天早上 9 点帮我巡检代码”），Lucid 就会自动为你建好并准时汇报。
          </span>
        </div>
        <button
          type="button"
          onClick={() => {
            closeSettings();
            void sendMessage("帮我查看我当前所有的定时提醒和自动任务。");
          }}
          className="shrink-0 px-3 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 cursor-pointer"
        >
          去对话里安排
        </button>
      </div>

      {loading ? (
        <div className="py-14 text-center text-[13px] text-[var(--text-tertiary)]">加载中…</div>
      ) : tasks.length === 0 ? (
        <div className="rounded-[24px] bg-[var(--glass-surface-subtle)] border border-[var(--divider)] py-14 px-6 text-center space-y-2">
          <Clock3 className="w-8 h-8 mx-auto text-[var(--accent)]/60" />
          <div className="text-[14px] font-semibold">暂无进行中的定时提醒</div>
          <p className="m-0 text-[12px] text-[var(--text-tertiary)]">
            你可以直接在对话框告诉 Lucid 需要按时做什么。
          </p>
        </div>
      ) : (
        <div className="space-y-2.5">
          {tasks.map((t) => (
            <div
              key={t.task_id}
              className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-4 space-y-2.5"
            >
              <div className="flex items-start justify-between gap-3 flex-wrap">
                <div className="space-y-1 min-w-0 flex-1">
                  <div className="flex items-center gap-2 flex-wrap">
                    <span className="text-[14px] font-semibold text-[var(--text-primary)]">
                      {t.name}
                    </span>
                    <span className="px-2 py-0.5 rounded-full text-[10.5px] font-mono bg-[var(--accent-soft)] text-[var(--accent)]">
                      {t.trigger_type === "cron"
                        ? t.cron_expr
                        : t.trigger_type === "interval"
                        ? `每 ${t.interval_seconds}s`
                        : formatDateTime(t.run_at)}
                    </span>
                  </div>
                  <p className="m-0 text-[12.5px] text-[var(--text-secondary)]">{t.prompt}</p>
                </div>

                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={async () => {
                      await lucidApi.updateTask(t.task_id, { enabled: !t.enabled });
                      pushToast("success", `已${t.enabled ? "暂停" : "恢复"}「${t.name}」`);
                      void loadTasks();
                    }}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11.5px] font-semibold cursor-pointer ${
                      t.enabled
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-black/5 dark:bg-white/10 text-[var(--text-tertiary)]"
                    }`}
                  >
                    <Power className="w-3 h-3" />
                    <span>{t.enabled ? "运行中" : "已暂停"}</span>
                  </button>
                  <button
                    type="button"
                    disabled={triggeringId === t.task_id}
                    onClick={async () => {
                      setTriggeringId(t.task_id);
                      try {
                        await lucidApi.triggerTaskNow(t.task_id);
                        pushToast("success", `已运行一次「${t.name}」`);
                        void loadTasks();
                      } finally {
                        setTriggeringId(null);
                      }
                    }}
                    className="p-1.5 rounded-full liquid-pill text-[var(--accent)] cursor-pointer disabled:opacity-50"
                    title="立即试跑一次"
                  >
                    <Play className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      await lucidApi.deleteTask(t.task_id);
                      pushToast("success", "已删除定时提醒");
                      void loadTasks();
                    }}
                    className="p-1.5 rounded-full text-[var(--text-tertiary)] hover:text-rose-500 cursor-pointer"
                    title="删除"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              <div className="flex items-center justify-between text-[11px] text-[var(--text-tertiary)] pt-1.5 border-t border-[var(--divider)]">
                <span>
                  下次自动运行：{formatDateTime(t.next_run_at)} · 已执行 {t.run_count} 次
                </span>
                <button
                  type="button"
                  onClick={() => void selectSession(t.session_id)}
                  className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline cursor-pointer"
                >
                  <span>查看汇报记录</span>
                  <ExternalLink className="w-3 h-3" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
