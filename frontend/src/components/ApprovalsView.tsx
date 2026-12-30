/** 管家设置内嵌面板：待确认记录与历史审计 */

import React, { useCallback, useEffect, useState } from "react";
import { motion } from "framer-motion";
import { RefreshCw, ShieldCheck } from "lucide-react";
import { lucidApi } from "../api/client";
import { useLucidStore } from "../store/useLucidStore";
import type { ApprovalItem, ApprovalStatus } from "../types/lucid";
import { InlineApprovalCard } from "./InlineApprovalCard";

type FilterKey = "pending" | "all" | "approved" | "rejected";

export const ApprovalsView: React.FC = () => {
  const { selectSession, refreshGlobalBadges, pushToast } = useLucidStore();

  const [filter, setFilter] = useState<FilterKey>("pending");
  const [items, setItems] = useState<ApprovalItem[]>([]);
  const [loading, setLoading] = useState(true);

  const loadApprovals = useCallback(async () => {
    setLoading(true);
    try {
      const statusParam: ApprovalStatus | undefined =
        filter === "all" ? undefined : filter;
      const list = await lucidApi.listApprovals(
        statusParam ? { status: statusParam } : undefined
      );
      setItems(list);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "加载审批记录失败");
    } finally {
      setLoading(false);
    }
  }, [filter, pushToast]);

  useEffect(() => {
    void loadApprovals();
  }, [loadApprovals]);

  const filters: Array<{ id: FilterKey; label: string }> = [
    { id: "pending", label: "待我确认" },
    { id: "all", label: "全部" },
    { id: "approved", label: "已同意" },
    { id: "rejected", label: "已取消" },
  ];

  return (
    <div className="space-y-4 pr-8">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="m-0 text-[17px] font-bold tracking-tight">待确认与敏感操作记录</h2>
          <p className="m-0 text-[12px] text-[var(--text-tertiary)] mt-0.5">
            外发邮件、写入文件等敏感操作都会先在对话里征求你的同意，此处可回溯全部记录。
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadApprovals()}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--accent)] cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          <span>刷新</span>
        </button>
      </div>

      <div className="relative inline-flex p-1 rounded-full bg-black/[0.045] dark:bg-white/[0.06] border border-[var(--divider)]">
        {filters.map((f) => {
          const active = filter === f.id;
          return (
            <button
              key={f.id}
              type="button"
              onClick={() => setFilter(f.id)}
              className={`relative z-10 px-3.5 py-1.5 text-[12px] font-semibold rounded-full transition-colors cursor-pointer ${
                active
                  ? "text-[var(--text-primary)]"
                  : "text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"
              }`}
            >
              {active && (
                <motion.span
                  layoutId="approvals-filter-pill"
                  transition={{ type: "spring", stiffness: 440, damping: 32 }}
                  className="pointer-events-none absolute inset-0 -z-10 rounded-full liquid-glass-strong"
                />
              )}
              {f.label}
            </button>
          );
        })}
      </div>

      <div className="space-y-3">
        {loading ? (
          <div className="py-16 text-center text-[13px] text-[var(--text-tertiary)]">
            加载中…
          </div>
        ) : items.length === 0 ? (
          <div className="rounded-[24px] bg-[var(--glass-surface-subtle)] border border-[var(--divider)] py-14 px-6 text-center space-y-2">
            <ShieldCheck className="w-8 h-8 mx-auto text-emerald-500/75" />
            <div className="text-[14px] font-semibold text-[var(--text-primary)]">
              {filter === "pending" ? "当前没有等待确认的操作" : "暂无记录"}
            </div>
          </div>
        ) : (
          items.map((ap) => (
            <div key={ap.approval_id} className="space-y-1.5">
              <div className="flex items-center justify-between px-1 text-[11px] text-[var(--text-tertiary)]">
                <span>会话：{ap.session_id}</span>
                <button
                  type="button"
                  onClick={() => void selectSession(ap.session_id)}
                  className="text-[var(--accent)] hover:underline cursor-pointer"
                >
                  回到该对话 ›
                </button>
              </div>
              <InlineApprovalCard
                approval={ap}
                onResolved={() => {
                  pushToast("success", "操作确认已更新");
                  void loadApprovals();
                  void refreshGlobalBadges();
                }}
              />
            </div>
          ))
        )}
      </div>
    </div>
  );
};
