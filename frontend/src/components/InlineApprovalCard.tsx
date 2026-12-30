/** 去工程化的 iOS 风格确认卡片：自然人话呈现 + 表单式原地改参（可选切 JSON 源码） */

import React, { useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Clock,
  Code2,
  Pencil,
  ShieldAlert,
  X,
  XCircle,
} from "lucide-react";
import { lucidApi } from "../api/client";
import type { ApprovalDecision, ApprovalItem, ApprovalResolveResult } from "../types/lucid";
import { formatDateTime } from "../utils/format";

interface InlineApprovalCardProps {
  approval: ApprovalItem;
  onResolved?: (result: ApprovalResolveResult) => void;
}

function getFriendlyActionTitle(toolName: string): string {
  const lower = toolName.toLowerCase();
  if (lower.includes("send_email") || lower.includes("mail")) return "确认发送邮件";
  if (lower.includes("write_file")) return "确认写入本地文件";
  if (lower.includes("delete_scheduled_task")) return "确认取消定时提醒";
  if (lower.includes("delete")) return "确认执行删除操作";
  if (lower.includes("codex") || lower.includes("claude")) return "确认执行代码修改操作";
  return `确认执行操作 · ${toolName}`;
}

export const InlineApprovalCard: React.FC<InlineApprovalCardProps> = ({
  approval,
  onResolved,
}) => {
  const baseArgs = useMemo(
    () => approval.edited_args ?? approval.original_args ?? {},
    [approval.edited_args, approval.original_args]
  );

  const [editing, setEditing] = useState(false);
  const [rawJsonMode, setRawJsonMode] = useState(false);
  const [fieldDraft, setFieldDraft] = useState<Record<string, string>>(() => {
    const map: Record<string, string> = {};
    for (const [k, v] of Object.entries(baseArgs)) {
      map[k] = typeof v === "string" ? v : JSON.stringify(v);
    }
    return map;
  });
  const [argsJson, setArgsJson] = useState(() => JSON.stringify(baseArgs, null, 2));
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [localResult, setLocalResult] = useState<ApprovalResolveResult | null>(null);

  const effectiveApproval = localResult?.approval ?? approval;
  const isPending = effectiveApproval.status === "pending";
  const displayArgs = effectiveApproval.edited_args ?? effectiveApproval.original_args ?? {};

  const statusMeta = useMemo(() => {
    switch (effectiveApproval.status) {
      case "approved":
        return { label: "已同意并执行", color: "text-emerald-600 dark:text-emerald-400", icon: CheckCircle2 };
      case "edited_and_approved":
        return { label: "已修改并执行", color: "text-sky-600 dark:text-sky-400", icon: CheckCircle2 };
      case "rejected":
        return { label: "已取消", color: "text-[var(--text-tertiary)]", icon: XCircle };
      case "expired":
        return { label: "已过期", color: "text-[var(--text-tertiary)]", icon: Clock };
      default:
        return { label: "等待你的确认", color: "text-amber-600 dark:text-amber-400", icon: ShieldAlert };
    }
  }, [effectiveApproval.status]);

  const buildEditedPayload = (): Record<string, unknown> => {
    if (rawJsonMode) {
      const parsed = JSON.parse(argsJson);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("参数必须为合法的 JSON 对象");
      }
      return parsed as Record<string, unknown>;
    }
    const result: Record<string, unknown> = {};
    for (const [k, rawVal] of Object.entries(fieldDraft)) {
      const orig = baseArgs[k];
      if (typeof orig === "number") {
        const n = Number(rawVal);
        if (Number.isNaN(n)) throw new Error(`字段 ${k} 必须是数字`);
        result[k] = n;
      } else if (typeof orig === "boolean") {
        result[k] = rawVal.trim().toLowerCase() === "true";
      } else if (orig !== null && typeof orig === "object") {
        result[k] = JSON.parse(rawVal);
      } else {
        result[k] = rawVal;
      }
    }
    return result;
  };

  const handleDecision = async (decision: ApprovalDecision) => {
    setErrorMsg(null);
    let parsedArgs: Record<string, unknown> | undefined;
    if (decision === "edit_and_approve") {
      try {
        parsedArgs = buildEditedPayload();
      } catch (e) {
        setErrorMsg(e instanceof Error ? e.message : "参数格式不正确");
        return;
      }
    }

    setSubmitting(true);
    try {
      const result = await lucidApi.resolveApproval(effectiveApproval.approval_id, {
        decision,
        edited_args: parsedArgs,
      });
      setLocalResult(result);
      setEditing(false);
      onResolved?.(result);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "提交确认失败");
    } finally {
      setSubmitting(false);
    }
  };

  const StatusIcon = statusMeta.icon;

  return (
    <motion.div
      layout
      initial={{ opacity: 0, y: 8, scale: 0.99 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ type: "spring", stiffness: 360, damping: 28 }}
      className={`rounded-[24px] liquid-glass-strong p-4 space-y-3 ${
        isPending ? "ring-1 ring-amber-500/35" : ""
      }`}
    >
      {/* 标题行 */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className={`w-8 h-8 rounded-2xl flex items-center justify-center shrink-0 ${
              isPending ? "bg-amber-500/15" : "bg-black/5 dark:bg-white/10"
            }`}
          >
            <StatusIcon className={`w-4 h-4 ${statusMeta.color}`} />
          </div>
          <div className="min-w-0">
            <div className="text-[14px] font-semibold text-[var(--text-primary)] truncate">
              {getFriendlyActionTitle(effectiveApproval.tool_name)}
            </div>
            <div className="text-[11.5px] text-[var(--text-tertiary)] truncate">
              {effectiveApproval.risk_reason || effectiveApproval.tool_name}
            </div>
          </div>
        </div>
        <span className={`text-[11.5px] font-semibold shrink-0 ${statusMeta.color}`}>
          {statusMeta.label}
        </span>
      </div>

      {/* 长期记忆冲突提醒 */}
      {effectiveApproval.conflict_warnings && effectiveApproval.conflict_warnings.length > 0 && (
        <div className="rounded-2xl bg-amber-500/12 border border-amber-500/30 px-3.5 py-2.5 text-[12px] text-amber-800 dark:text-amber-200 space-y-1">
          <div className="flex items-center gap-1.5 font-semibold">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>请留意：发现与长期记忆存在冲突的字段</span>
          </div>
          {effectiveApproval.conflict_warnings.map((w, i) => (
            <div key={i} className="pl-5 opacity-90">
              {w}
            </div>
          ))}
        </div>
      )}

      {/* 人性化参数展示 / 表单式原地编辑 */}
      {editing ? (
        <div className="space-y-2.5">
          <div className="flex items-center justify-between text-[11.5px] text-[var(--text-tertiary)]">
            <span>直接修改下方内容后再执行</span>
            <button
              type="button"
              onClick={() => {
                if (!rawJsonMode) {
                  try {
                    setArgsJson(JSON.stringify(buildEditedPayload(), null, 2));
                  } catch {
                    // keep current json
                  }
                }
                setRawJsonMode((v) => !v);
              }}
              className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline cursor-pointer"
            >
              <Code2 className="w-3 h-3" />
              <span>{rawJsonMode ? "切回表单编辑" : "JSON 模式"}</span>
            </button>
          </div>

          {rawJsonMode ? (
            <textarea
              value={argsJson}
              onChange={(e) => setArgsJson(e.target.value)}
              rows={6}
              spellCheck={false}
              className="w-full rounded-2xl p-3 font-mono text-[12px] bg-[var(--code-bg)] border border-[var(--accent)]/40 text-[var(--text-primary)] focus:outline-none resize-y"
            />
          ) : (
            <div className="space-y-2">
              {Object.entries(fieldDraft).map(([k, val]) => {
                const multiline = val.length > 60 || val.includes("\n");
                return (
                  <div key={k} className="space-y-1">
                    <label className="block text-[11.5px] font-medium text-[var(--text-secondary)]">
                      {k}
                    </label>
                    {multiline ? (
                      <textarea
                        rows={3}
                        value={val}
                        onChange={(e) =>
                          setFieldDraft((prev) => ({ ...prev, [k]: e.target.value }))
                        }
                        className="w-full rounded-xl px-3 py-2 text-[13px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]/50 resize-y"
                      />
                    ) : (
                      <input
                        type="text"
                        value={val}
                        onChange={(e) =>
                          setFieldDraft((prev) => ({ ...prev, [k]: e.target.value }))
                        }
                        className="w-full rounded-xl px-3 py-1.5 text-[13px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent)]/50"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      ) : (
        Object.keys(displayArgs).length > 0 && (
          <div className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3 space-y-1.5 text-[12.5px]">
            {Object.entries(displayArgs).map(([k, v]) => (
              <div key={k} className="flex items-start gap-2.5">
                <span className="text-[var(--text-tertiary)] shrink-0 min-w-[76px] font-medium">
                  {k}
                </span>
                <span className="text-[var(--text-primary)] break-all whitespace-pre-wrap">
                  {typeof v === "string" ? v : JSON.stringify(v)}
                </span>
              </div>
            ))}
          </div>
        )
      )}

      {errorMsg && (
        <div className="rounded-xl bg-rose-500/12 border border-rose-500/25 px-3 py-2 text-[12px] text-rose-600 dark:text-rose-300">
          {errorMsg}
        </div>
      )}

      {/* 操作区 */}
      {isPending ? (
        <div className="flex items-center flex-wrap gap-2 pt-0.5">
          {!editing ? (
            <>
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleDecision("approve")}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full text-[12.5px] font-semibold bg-[var(--accent)] text-[var(--accent-fg)] hover:opacity-85 active:scale-[0.98] transition-all disabled:opacity-50 cursor-pointer shadow-sm"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{submitting ? "执行中…" : "确认执行"}</span>
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => {
                  setErrorMsg(null);
                  setEditing(true);
                }}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full text-[12.5px] font-medium liquid-pill text-[var(--text-primary)] hover:bg-[var(--accent-soft)] transition-colors cursor-pointer"
              >
                <Pencil className="w-3.5 h-3.5" />
                <span>修改后再执行</span>
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleDecision("reject")}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-full text-[12.5px] font-medium text-[var(--text-secondary)] hover:bg-rose-500/12 hover:text-rose-500 transition-colors cursor-pointer ml-auto"
              >
                <X className="w-3.5 h-3.5" />
                <span>取消</span>
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleDecision("edit_and_approve")}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full text-[12.5px] font-semibold bg-[var(--accent)] text-[var(--accent-fg)] hover:opacity-85 active:scale-[0.98] transition-all disabled:opacity-50 cursor-pointer shadow-sm"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{submitting ? "校验并执行…" : "确认修改并执行"}</span>
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => {
                  setEditing(false);
                  setErrorMsg(null);
                }}
                className="px-3.5 py-2 rounded-full text-[12.5px] font-medium liquid-pill text-[var(--text-secondary)] cursor-pointer"
              >
                返回
              </button>
            </>
          )}
        </div>
      ) : (
        <div className="pt-2 border-t border-[var(--divider)] flex items-center justify-between text-[11.5px] text-[var(--text-tertiary)]">
          <span className="truncate max-w-[70%]">
            {effectiveApproval.execution_result
              ? `结果：${effectiveApproval.execution_result.slice(0, 140)}`
              : "已处理"}
          </span>
          <span className="shrink-0">
            {formatDateTime(effectiveApproval.resolved_at || effectiveApproval.created_at)}
          </span>
        </div>
      )}
    </motion.div>
  );
};
