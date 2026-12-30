/** 管家设置内嵌面板：四层记忆与核心画像管理 */

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Check,
  FileCode2,
  Folder,
  Globe,
  Info,
  Lock,
  Pin,
  Plus,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Unlock,
  X,
} from "lucide-react";
import { lucidApi } from "../api/client";
import {
  extractFolderBasename,
  formatMemoryScopeLabel,
  useLucidStore,
  type MemorySubTab,
} from "../store/useLucidStore";
import type {
  ArtifactMeta,
  ArtifactReadResult,
  ConflictItem,
  EpisodeItem,
  FactCategory,
  FactItem,
  FactSource,
  MemoryAuditReport,
  ProfileDTO,
} from "../types/lucid";
import { formatDateTime } from "../utils/format";
import { ArtifactViewer } from "./ArtifactViewer";

const FACT_SOURCE_LABEL: Record<FactSource, string> = {
  user_manual: "手动录入",
  user_explicit: "对话明确交代",
  tool_verified: "工具核实",
  auto_extracted: "后台自动提炼",
};

const FACT_CATEGORIES: Array<{ value: FactCategory; label: string }> = [
  { value: "preference", label: "个人偏好" },
  { value: "contact", label: "联系人" },
  { value: "project", label: "项目信息" },
  { value: "rule", label: "规则约定" },
  { value: "asset", label: "路径 / 资产" },
  { value: "other", label: "其他" },
];

export const MemoryView: React.FC = () => {
  const {
    sessions,
    memorySubTab,
    setMemorySubTab,
    memorySearchHint,
    setMemorySearchHint,
    memoryScopeFilter,
    setMemoryScopeFilter,
    refreshGlobalBadges,
    pushToast,
  } = useLucidStore();

  const [profile, setProfile] = useState<ProfileDTO | null>(null);
  const [profileDraft, setProfileDraft] = useState("");
  const [savingProfile, setSavingProfile] = useState(false);

  const [facts, setFacts] = useState<FactItem[]>([]);
  const [factSearch, setFactSearch] = useState(memorySearchHint);
  const [showAddFact, setShowAddFact] = useState(false);
  const [newFact, setNewFact] = useState({
    category: "preference" as FactCategory,
    scope: "global",
    entity: "",
    key: "",
    value: "",
    note: "",
  });
  const [editingFactId, setEditingFactId] = useState<string | null>(null);
  const [editingFactValue, setEditingFactValue] = useState("");

  const [conflicts, setConflicts] = useState<ConflictItem[]>([]);
  const [episodes, setEpisodes] = useState<EpisodeItem[]>([]);
  const [artifacts, setArtifacts] = useState<ArtifactMeta[]>([]);
  const [activeArtifact, setActiveArtifact] = useState<ArtifactReadResult | null>(null);
  const [loadingArtifact, setLoadingArtifact] = useState(false);
  const [auditReport, setAuditReport] = useState<MemoryAuditReport | null>(null);
  const [auditing, setAuditing] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (memorySearchHint) {
      setFactSearch(memorySearchHint);
      setMemorySearchHint("");
    }
  }, [memorySearchHint, setMemorySearchHint]);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [p, f, c, e, a] = await Promise.all([
        lucidApi.getProfile(),
        lucidApi.listFacts(),
        lucidApi.listConflicts(),
        lucidApi.listEpisodes(),
        lucidApi.listArtifacts(),
      ]);
      setProfile(p);
      setProfileDraft(p.content);
      setFacts(f);
      setConflicts(c);
      setEpisodes(e);
      setArtifacts(a);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "加载记忆失败");
    } finally {
      setLoading(false);
    }
  }, [pushToast]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  // 聚合所有可见作用域（全局 + 全部已打开或已沉淀记忆的项目文件夹）
  const projectScopeOptions = useMemo(() => {
    const map = new Map<string, { scope: string; label: string; workspacePath?: string }>();
    for (const s of sessions) {
      if (s.memory_scope && s.memory_scope !== "global") {
        if (!map.has(s.memory_scope)) {
          map.set(s.memory_scope, {
            scope: s.memory_scope,
            label: s.workspace_path
              ? extractFolderBasename(s.workspace_path)
              : formatMemoryScopeLabel(s.memory_scope),
            workspacePath: s.workspace_path || undefined,
          });
        }
      }
    }
    for (const f of facts) {
      if (f.scope && f.scope !== "global" && !map.has(f.scope)) {
        map.set(f.scope, { scope: f.scope, label: formatMemoryScopeLabel(f.scope) });
      }
    }
    for (const ep of episodes) {
      if (ep.scope && ep.scope !== "global" && !map.has(ep.scope)) {
        map.set(ep.scope, { scope: ep.scope, label: formatMemoryScopeLabel(ep.scope) });
      }
    }
    for (const c of conflicts) {
      if (c.proposal.scope && c.proposal.scope !== "global" && !map.has(c.proposal.scope)) {
        map.set(c.proposal.scope, {
          scope: c.proposal.scope,
          label: formatMemoryScopeLabel(c.proposal.scope),
        });
      }
    }
    return Array.from(map.values());
  }, [conflicts, episodes, facts, sessions]);

  // 切换作用域筛选时，同步新事实表单默认归属
  useEffect(() => {
    setNewFact((prev) => ({
      ...prev,
      scope: memoryScopeFilter === "all" ? "global" : memoryScopeFilter,
    }));
  }, [memoryScopeFilter]);

  const scopedFacts = useMemo(() => {
    if (memoryScopeFilter === "all") return facts;
    return facts.filter((f) => (f.scope || "global") === memoryScopeFilter);
  }, [facts, memoryScopeFilter]);

  const scopedConflicts = useMemo(() => {
    if (memoryScopeFilter === "all") return conflicts;
    return conflicts.filter((c) => (c.proposal.scope || "global") === memoryScopeFilter);
  }, [conflicts, memoryScopeFilter]);

  const scopedEpisodes = useMemo(() => {
    if (memoryScopeFilter === "all") return episodes;
    return episodes.filter((ep) => (ep.scope || "global") === memoryScopeFilter);
  }, [episodes, memoryScopeFilter]);

  const sessionScopeMap = useMemo(() => {
    const map = new Map<string, string>();
    for (const s of sessions) {
      map.set(s.session_id, s.memory_scope || "global");
    }
    return map;
  }, [sessions]);

  const scopedArtifacts = useMemo(() => {
    if (memoryScopeFilter === "all") return artifacts;
    return artifacts.filter(
      (art) => (sessionScopeMap.get(art.session_id) || "global") === memoryScopeFilter
    );
  }, [artifacts, memoryScopeFilter, sessionScopeMap]);

  const filteredFacts = useMemo(() => {
    const q = factSearch.trim().toLowerCase();
    if (!q) return scopedFacts;
    return scopedFacts.filter(
      (f) =>
        f.entity.toLowerCase().includes(q) ||
        f.key.toLowerCase().includes(q) ||
        f.value.toLowerCase().includes(q)
    );
  }, [factSearch, scopedFacts]);

  const handleSaveProfile = async () => {
    setSavingProfile(true);
    try {
      const updated = await lucidApi.updateProfile(profileDraft);
      setProfile(updated);
      pushToast("success", "个人画像已保存");
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "保存失败");
    } finally {
      setSavingProfile(false);
    }
  };

  const handleCreateFact = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newFact.entity.trim() || !newFact.key.trim() || !newFact.value.trim()) {
      pushToast("warning", "请填写完整信息");
      return;
    }
    try {
      const res = await lucidApi.createFact(newFact);
      pushToast("success", res.message || "已记录到长期记忆");
      setNewFact({
        category: "preference",
        scope: memoryScopeFilter === "all" ? "global" : memoryScopeFilter,
        entity: "",
        key: "",
        value: "",
        note: "",
      });
      setShowAddFact(false);
      await loadAll();
      void refreshGlobalBadges();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "写入失败");
    }
  };

  const handleUpdateFact = async (
    factId: string,
    payload: { value?: string; locked?: boolean; pinned?: boolean }
  ) => {
    try {
      await lucidApi.updateFact(factId, payload);
      setEditingFactId(null);
      pushToast("success", "记忆已更新");
      await loadAll();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "更新失败");
    }
  };

  const handleOpenArtifact = useCallback(
    async (art: Pick<ArtifactMeta, "artifact_id"> & { line_count?: number }) => {
      setLoadingArtifact(true);
      try {
        const endLine = Math.min(Math.max(art.line_count || 400, 400), 1200);
        const data = await lucidApi.readArtifact(art.artifact_id, 1, endLine, 50000);
        setActiveArtifact(data);
      } catch (err) {
        pushToast("error", err instanceof Error ? err.message : "读取文件引用失败");
      } finally {
        setLoadingArtifact(false);
      }
    },
    [pushToast]
  );

  // 切换到「文件引用」子标签或切换作用域时，自动加载当前范围下的首份文档，避免右侧空白或串显其他项目引用
  useEffect(() => {
    if (memorySubTab !== "artifacts") return;
    if (scopedArtifacts.length === 0) {
      if (activeArtifact !== null) {
        setActiveArtifact(null);
      }
      return;
    }
    const stillVisible =
      activeArtifact !== null &&
      scopedArtifacts.some((a) => a.artifact_id === activeArtifact.meta.artifact_id);
    if (!stillVisible && !loadingArtifact) {
      void handleOpenArtifact(scopedArtifacts[0]);
    }
  }, [activeArtifact, handleOpenArtifact, loadingArtifact, memorySubTab, scopedArtifacts]);

  const handleToggleArtifactPin = async () => {
    if (!activeArtifact) return;
    try {
      const updated = await lucidApi.pinArtifact(
        activeArtifact.meta.artifact_id,
        !activeArtifact.meta.pinned
      );
      setActiveArtifact({ ...activeArtifact, meta: updated });
      setArtifacts((prev) =>
        prev.map((a) => (a.artifact_id === updated.artifact_id ? updated : a))
      );
      pushToast("success", updated.pinned ? "已永久置顶保护该文件引用" : "已取消置顶");
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "置顶操作失败");
    }
  };

  const handleRunAudit = async () => {
    setAuditing(true);
    try {
      const targetScope = memoryScopeFilter === "all" ? undefined : memoryScopeFilter;
      const report = await lucidApi.auditMemories(targetScope);
      setAuditReport(report);
      if (report.findings.length === 0) {
        pushToast("success", "记忆体检完成，未发现异常");
      } else {
        pushToast("warning", `检出 ${report.findings.length} 项待优化记忆`);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "记忆体检失败");
    } finally {
      setAuditing(false);
    }
  };

  const handleDeleteAuditFact = async (factId: string) => {
    try {
      await lucidApi.deleteFact(factId);
      pushToast("success", "已清理问题记忆");
      await loadAll();
      void refreshGlobalBadges();
      const targetScope = memoryScopeFilter === "all" ? undefined : memoryScopeFilter;
      const refreshed = await lucidApi.auditMemories(targetScope);
      setAuditReport(refreshed);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "清理失败");
    }
  };

  const handleResolveConflict = async (
    proposalId: string,
    action: "keep_old" | "accept_new" | "keep_both"
  ) => {
    try {
      await lucidApi.resolveConflict(proposalId, action);
      pushToast("success", "冲突已处理");
      await loadAll();
      void refreshGlobalBadges();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "处理失败");
    }
  };

  const subTabs: Array<{ id: MemorySubTab; label: string; count?: number }> = [
    { id: "profile", label: "核心画像" },
    { id: "facts", label: "事实记忆", count: scopedFacts.length },
    { id: "conflicts", label: "待裁决冲突", count: scopedConflicts.length },
    { id: "episodes", label: "历史摘要", count: scopedEpisodes.length },
    { id: "artifacts", label: "文件引用", count: scopedArtifacts.length },
  ];

  const profilePct = profile
    ? Math.min(100, Math.round((profileDraft.length / Math.max(1, profile.max_recommended_chars)) * 100))
    : 0;

  return (
    <div className="space-y-4 pr-8">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="m-0 text-[17px] font-bold tracking-tight">记忆与个人画像</h2>
          <p className="m-0 text-[12px] text-[var(--text-tertiary)] mt-0.5">
            你在对话中交代的偏好和事实会自动沉淀在此，也可随时手动修改、锁定或裁决冲突。
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={auditing}
            onClick={() => void handleRunAudit()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--accent)] cursor-pointer disabled:opacity-50"
            title="扫描过时运行快照、同义重复键与 L2/L3 跨层冲突"
          >
            <Sparkles className={`w-3.5 h-3.5 ${auditing ? "animate-pulse" : ""}`} />
            <span>{auditing ? "体检中…" : "记忆体检"}</span>
          </button>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--accent)] cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>刷新</span>
          </button>
        </div>
      </div>

      {/* 记忆体检结果卡 */}
      {auditReport && (
        <div className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-[12.5px] font-semibold text-[var(--text-primary)]">
              <ShieldCheck className="w-4 h-4 text-[var(--accent)] shrink-0" />
              <span>{auditReport.summary}</span>
            </div>
            <button
              type="button"
              onClick={() => setAuditReport(null)}
              className="p-1 rounded-full text-[var(--text-tertiary)] hover:text-[var(--text-primary)] cursor-pointer"
              title="收起体检结果"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          {auditReport.findings.length > 0 && (
            <div className="space-y-2">
              {auditReport.findings.map((finding) => (
                <div
                  key={finding.finding_id}
                  className="rounded-xl p-2.5 bg-black/[0.025] dark:bg-white/[0.04] border border-[var(--divider)] flex items-start justify-between gap-3"
                >
                  <div className="space-y-0.5 min-w-0">
                    <div className="flex items-center gap-1.5 flex-wrap text-[12px] font-semibold">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                          finding.severity === "high"
                            ? "bg-rose-500/15 text-rose-600 dark:text-rose-300"
                            : finding.severity === "medium"
                            ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                            : "bg-black/8 dark:bg-white/12 text-[var(--text-secondary)]"
                        }`}
                      >
                        {finding.kind === "stale_snapshot"
                          ? "过时快照"
                          : finding.kind === "duplicate_key"
                          ? "同义重复键"
                          : finding.kind === "profile_conflict"
                          ? "画像冲突"
                          : "跨键冲突"}
                      </span>
                      <span className="truncate">{finding.title}</span>
                    </div>
                    <div className="text-[11.5px] text-[var(--text-secondary)] leading-relaxed">
                      {finding.detail}
                    </div>
                  </div>
                  {finding.recommended_delete_id && (
                    <button
                      type="button"
                      onClick={() => void handleDeleteAuditFact(finding.recommended_delete_id!)}
                      className="shrink-0 px-2.5 py-1 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[11px] font-semibold cursor-pointer"
                    >
                      一键清理
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* 作用域筛选胶囊条（全部 / 全局 / 各项目专属记忆） */}
      <div className="space-y-1.5">
        <div className="flex items-center gap-1.5 flex-wrap">
          <button
            type="button"
            onClick={() => setMemoryScopeFilter("all")}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11.5px] font-semibold transition-colors cursor-pointer ${
              memoryScopeFilter === "all"
                ? "bg-[var(--accent)] text-[var(--accent-fg)] shadow-xs"
                : "liquid-pill text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <span>全部范围</span>
          </button>
          <button
            type="button"
            onClick={() => setMemoryScopeFilter("global")}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11.5px] font-semibold transition-colors cursor-pointer ${
              memoryScopeFilter === "global"
                ? "bg-[var(--accent)] text-[var(--accent-fg)] shadow-xs"
                : "liquid-pill text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Globe className="w-3 h-3" />
            <span>全局记忆</span>
          </button>
          {projectScopeOptions.map((opt) => {
            const active = memoryScopeFilter === opt.scope;
            return (
              <button
                key={opt.scope}
                type="button"
                onClick={() => setMemoryScopeFilter(opt.scope)}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11.5px] font-semibold transition-colors cursor-pointer max-w-[200px] ${
                  active
                    ? "bg-[var(--accent)] text-[var(--accent-fg)] shadow-xs"
                    : "liquid-pill text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
                title={opt.workspacePath ? `项目目录：${opt.workspacePath}` : opt.scope}
              >
                <Folder className="w-3 h-3 shrink-0" />
                <span className="truncate">{opt.label}</span>
              </button>
            );
          })}
        </div>
        {memoryScopeFilter !== "all" && memoryScopeFilter !== "global" && (
          <div className="text-[11.5px] text-[var(--text-tertiary)] px-1">
            当前正在查看项目「
            <strong className="text-[var(--text-primary)]">
              {formatMemoryScopeLabel(memoryScopeFilter, sessions)}
            </strong>
            」的专属记忆——在该项目文件夹内对话时会自动融合「本项目 + 全局」记忆，并与其他项目严格隔离。
          </div>
        )}
      </div>

      {/* 子标签 */}
      <div className="relative inline-flex flex-wrap p-1 rounded-full bg-black/[0.045] dark:bg-white/[0.06] border border-[var(--divider)]">
        {subTabs.map((t) => {
          const active = memorySubTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setMemorySubTab(t.id)}
              className={`relative z-10 px-3 py-1.5 text-[12px] font-semibold rounded-full flex items-center gap-1.5 transition-colors cursor-pointer ${
                active
                  ? "text-[var(--text-primary)]"
                  : "text-[var(--text-tertiary)] hover:text-[var(--text-secondary)]"
              }`}
            >
              {active && (
                <motion.span
                  layoutId="memory-subtab-pill"
                  transition={{ type: "spring", stiffness: 440, damping: 32 }}
                  className="pointer-events-none absolute inset-0 -z-10 rounded-full liquid-glass-strong"
                />
              )}
              <span>{t.label}</span>
              {t.count != null && t.count > 0 && (
                <span
                  className={`px-1.5 rounded-full text-[10.5px] font-bold ${
                    t.id === "conflicts"
                      ? "bg-amber-500 text-white"
                      : "bg-black/8 dark:bg-white/15 text-[var(--text-secondary)]"
                  }`}
                >
                  {t.count}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* 1. 核心画像 */}
      {memorySubTab === "profile" && (
        <div className="rounded-[24px] bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-4 space-y-3">
          {memoryScopeFilter !== "all" && memoryScopeFilter !== "global" && (
            <div className="rounded-xl bg-[var(--accent-soft)] border border-[var(--divider)] px-3 py-2 flex items-start gap-2 text-[11.5px] text-[var(--text-secondary)]">
              <Info className="w-3.5 h-3.5 text-[var(--text-tertiary)] shrink-0 mt-0.5" />
              <span>
                <strong className="text-[var(--text-primary)]">全局最高准则（L2）：</strong>
                核心画像（<code>profile.md</code>）在所有普通对话与项目文件夹中统一生效，不随单个项目隔离；项目专属规范请记录在「事实记忆」中。
              </span>
            </div>
          )}
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] text-[var(--text-tertiary)]">
              当前 {profileDraft.length} 字（建议 ≤ {profile?.max_recommended_chars ?? 1500} 字，已用 {profilePct}%）
            </span>
            <button
              type="button"
              disabled={savingProfile}
              onClick={() => void handleSaveProfile()}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 cursor-pointer disabled:opacity-50"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{savingProfile ? "保存中…" : "保存画像"}</span>
            </button>
          </div>

          <textarea
            value={profileDraft}
            onChange={(e) => setProfileDraft(e.target.value)}
            rows={13}
            className="w-full rounded-2xl p-3.5 font-mono text-[12.8px] leading-relaxed bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/30 resize-y"
          />
        </div>
      )}

      {/* 2. 精确事实 */}
      {memorySubTab === "facts" && (
        <div className="space-y-3">
          <div className="flex items-center gap-2 flex-wrap">
            <div className="relative flex-1 min-w-[200px]">
              <Search className="w-3.5 h-3.5 text-[var(--text-tertiary)] absolute left-3.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={factSearch}
                onChange={(e) => setFactSearch(e.target.value)}
                placeholder="搜索实体或内容…"
                className="w-full pl-9 pr-3 py-1.5 rounded-full liquid-pill text-[12.5px] text-[var(--text-primary)] focus:outline-none"
              />
            </div>
            <button
              type="button"
              onClick={() => setShowAddFact((v) => !v)}
              className="inline-flex items-center gap-1 px-3.5 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>手动添加</span>
            </button>
          </div>

          {showAddFact && (
            <form
              onSubmit={(e) => void handleCreateFact(e)}
              className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 grid grid-cols-1 sm:grid-cols-2 gap-2.5"
            >
              <select
                value={newFact.scope}
                onChange={(e) => setNewFact((s) => ({ ...s, scope: e.target.value }))}
                className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
                title="选择这条记忆归属全局还是某个项目文件夹"
              >
                <option value="global">🌐 全局记忆（跨所有对话生效）</option>
                {projectScopeOptions.map((opt) => (
                  <option key={opt.scope} value={opt.scope}>
                    📁 项目记忆：{opt.label}
                  </option>
                ))}
              </select>
              <select
                value={newFact.category}
                onChange={(e) =>
                  setNewFact((s) => ({ ...s, category: e.target.value as FactCategory }))
                }
                className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
              >
                {FACT_CATEGORIES.map((c) => (
                  <option key={c.value} value={c.value}>
                    {c.label}
                  </option>
                ))}
              </select>
              <input
                type="text"
                value={newFact.entity}
                onChange={(e) => setNewFact((s) => ({ ...s, entity: e.target.value }))}
                placeholder="对象（如：张三 / 当前项目）"
                className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
              />
              <input
                type="text"
                value={newFact.key}
                onChange={(e) => setNewFact((s) => ({ ...s, key: e.target.value }))}
                placeholder="属性（如：邮箱 / 打包方式 / 代码规范）"
                className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
              />
              <input
                type="text"
                value={newFact.value}
                onChange={(e) => setNewFact((s) => ({ ...s, value: e.target.value }))}
                placeholder="内容值"
                className="sm:col-span-2 rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
              />
              <div className="sm:col-span-2 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowAddFact(false)}
                  className="px-3 py-1 rounded-full liquid-pill text-[12px] cursor-pointer"
                >
                  取消
                </button>
                <button
                  type="submit"
                  className="px-3.5 py-1 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold cursor-pointer"
                >
                  保存
                </button>
              </div>
            </form>
          )}

          {filteredFacts.length === 0 ? (
            <div className="py-12 text-center text-[12.5px] text-[var(--text-tertiary)]">
              暂无匹配的事实记忆
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {filteredFacts.map((fact) => {
                const isEditing = editingFactId === fact.fact_id;
                return (
                  <div
                    key={fact.fact_id}
                    className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {fact.scope && fact.scope !== "global" && (
                          <span
                            className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-md bg-[var(--accent-soft)] text-[10px] font-semibold text-[var(--text-secondary)] shrink-0"
                            title={`项目专属记忆：${fact.scope}`}
                          >
                            <Folder className="w-2.5 h-2.5" />
                            <span className="max-w-[78px] truncate">
                              {formatMemoryScopeLabel(fact.scope, sessions)}
                            </span>
                          </span>
                        )}
                        <div className="text-[13px] font-semibold truncate">
                          {fact.entity} · <span className="text-[var(--text-tertiary)] font-normal">{fact.key}</span>
                        </div>
                      </div>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() =>
                            void handleUpdateFact(fact.fact_id, { locked: !fact.locked })
                          }
                          className={`p-1 rounded-lg cursor-pointer ${
                            fact.locked ? "text-amber-500" : "text-[var(--text-tertiary)]"
                          }`}
                          title={fact.locked ? "已锁定" : "锁定防覆盖"}
                        >
                          {fact.locked ? <Lock className="w-3.5 h-3.5" /> : <Unlock className="w-3.5 h-3.5" />}
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            void handleUpdateFact(fact.fact_id, { pinned: !fact.pinned })
                          }
                          className={`p-1 rounded-lg cursor-pointer ${
                            fact.pinned ? "text-[var(--accent)]" : "text-[var(--text-tertiary)]"
                          }`}
                          title={
                            fact.category === "rule" || fact.category === "preference"
                              ? fact.pinned
                                ? "已置顶常驻（每轮自动生效）"
                                : "置顶常驻：规则/偏好置顶后每轮自动生效"
                              : "置顶优先召回"
                          }
                        >
                          <Pin className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            await lucidApi.deleteFact(fact.fact_id);
                            pushToast("success", "已删除");
                            void loadAll();
                          }}
                          className="p-1 rounded-lg text-[var(--text-tertiary)] hover:text-rose-500 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>

                    {isEditing ? (
                      <div className="flex items-center gap-1.5">
                        <input
                          type="text"
                          value={editingFactValue}
                          onChange={(e) => setEditingFactValue(e.target.value)}
                          className="flex-1 rounded-xl px-2.5 py-1 text-[12.5px] bg-[var(--code-bg)] border border-[var(--accent)]/40"
                        />
                        <button
                          type="button"
                          onClick={() =>
                            void handleUpdateFact(fact.fact_id, { value: editingFactValue })
                          }
                          className="p-1.5 rounded-xl bg-[var(--accent)] text-[var(--accent-fg)] cursor-pointer"
                        >
                          <Check className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ) : (
                      <div
                        onClick={() => {
                          setEditingFactId(fact.fact_id);
                          setEditingFactValue(fact.value);
                        }}
                        className="text-[13px] text-[var(--text-primary)] cursor-text"
                        title="点击修改"
                      >
                        {fact.value}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* 3. 冲突裁决 */}
      {memorySubTab === "conflicts" && (
        <div className="space-y-3">
          <div className="rounded-2xl bg-[var(--accent-soft)] border border-[var(--divider)] px-3.5 py-2.5 flex items-start gap-2.5 text-[12px] text-[var(--text-secondary)] leading-relaxed">
            <Info className="w-4 h-4 text-[var(--text-tertiary)] shrink-0 mt-0.5" />
            <div>
              <strong className="text-[var(--text-primary)]">什么是待裁决冲突？</strong>
              当后台从新对话中提炼出的记忆值与「已有 / 已锁定」记录不一致时，系统不会静默覆盖，而是先挂在此处由你决定：
              新信息更准确点「采纳新值」，仅措辞略有差异或属误提取点「保留旧值」，两者都有效点「二者并存」。
            </div>
          </div>

          {scopedConflicts.length === 0 ? (
            <div className="py-14 text-center text-[13px] text-[var(--text-tertiary)]">
              当前范围下没有待处理的记忆冲突
            </div>
          ) : (
            scopedConflicts.map((item) => {
              const isL2ProfileConflict =
                item.proposal.conflict_with === "__l2_profile__" ||
                (!item.existing && item.proposal.note.includes("L2 核心画像"));
              const isCrossKey =
                Boolean(item.existing) &&
                (item.existing!.key.toLowerCase() !== item.proposal.key.toLowerCase() ||
                  item.existing!.category !== item.proposal.category);

              return (
                <div
                  key={item.proposal.fact_id}
                  className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-amber-500/35 p-4 space-y-3"
                >
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <div className="flex items-center gap-2 font-semibold text-[14px]">
                      <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
                      <span>
                        {item.proposal.entity} · {item.proposal.key}
                      </span>
                      {isL2ProfileConflict && (
                        <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-amber-500/15 text-amber-700 dark:text-amber-300">
                          与 L2 画像冲突
                        </span>
                      )}
                      {isCrossKey && (
                        <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-black/8 dark:bg-white/12 text-[var(--text-secondary)]">
                          跨键冲突
                        </span>
                      )}
                    </div>
                    <span className="text-[11px] font-mono text-[var(--text-tertiary)]">
                      发现于 {formatDateTime(item.proposal.created_at)}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-[13px]">
                    <div className="rounded-xl p-3 bg-black/[0.03] dark:bg-white/[0.04] space-y-1.5">
                      <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--text-tertiary)]">
                        <span>
                          {isL2ProfileConflict
                            ? "L2 核心画像（profile.md）"
                            : isCrossKey && item.existing
                            ? `现有记录（${item.existing.entity} · ${item.existing.key}）`
                            : "现有记录"}
                        </span>
                        <span className="inline-flex items-center gap-1">
                          {(item.existing?.locked || isL2ProfileConflict) && (
                            <Lock className="w-3 h-3 text-amber-500" />
                          )}
                          <span>
                            {isL2ProfileConflict
                              ? "最高个人准则"
                              : item.existing
                              ? FACT_SOURCE_LABEL[item.existing.source]
                              : "无旧值"}
                          </span>
                        </span>
                      </div>
                      <div className="font-semibold break-words">
                        {isL2ProfileConflict
                          ? "以你的手写核心画像（profile.md）为准"
                          : item.existing?.value ?? "无旧值"}
                      </div>
                      {isL2ProfileConflict && (
                        <button
                          type="button"
                          onClick={() => setMemorySubTab("profile")}
                          className="text-[11px] font-semibold text-[var(--accent)] hover:underline cursor-pointer"
                        >
                          查看 / 编辑核心画像 →
                        </button>
                      )}
                    </div>
                    <div className="rounded-xl p-3 bg-amber-500/10 space-y-1.5">
                      <div className="flex items-center justify-between gap-2 text-[11px] text-amber-700 dark:text-amber-300">
                        <span>新发现提案</span>
                        <span>{FACT_SOURCE_LABEL[item.proposal.source]}</span>
                      </div>
                      <div className="font-semibold break-words">{item.proposal.value}</div>
                      {item.proposal.note && (
                        <div className="text-[11px] text-[var(--text-tertiary)] pt-0.5">
                          来源说明：{item.proposal.note}
                        </div>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => void handleResolveConflict(item.proposal.fact_id, "accept_new")}
                      className="px-3.5 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold cursor-pointer"
                    >
                      采纳新值
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleResolveConflict(item.proposal.fact_id, "keep_old")}
                      className="px-3.5 py-1.5 rounded-full liquid-pill text-[12px] cursor-pointer"
                    >
                      {isL2ProfileConflict ? "保持画像为准" : "保留旧值"}
                    </button>
                    {!isL2ProfileConflict && (
                      <button
                        type="button"
                        onClick={() => void handleResolveConflict(item.proposal.fact_id, "keep_both")}
                        className="px-3.5 py-1.5 rounded-full liquid-pill text-[12px] text-[var(--accent)] cursor-pointer"
                      >
                        二者并存
                      </button>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}

      {/* 4. 情景摘要 */}
      {memorySubTab === "episodes" && (
        <div className="space-y-2.5">
          {scopedEpisodes.length === 0 ? (
            <div className="py-12 text-center text-[13px] text-[var(--text-tertiary)]">
              当前范围下暂无历史情景记忆
            </div>
          ) : (
            scopedEpisodes.map((ep) => (
              <div
                key={ep.episode_id}
                className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 flex items-start justify-between gap-3"
              >
                <div className="space-y-1 min-w-0">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {ep.scope && ep.scope !== "global" && (
                      <span className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-md bg-[var(--accent-soft)] text-[10px] font-semibold text-[var(--text-secondary)]">
                        <Folder className="w-2.5 h-2.5" />
                        <span>{formatMemoryScopeLabel(ep.scope, sessions)}</span>
                      </span>
                    )}
                    <div className="text-[13.5px] font-semibold">{ep.title}</div>
                  </div>
                  <p className="m-0 text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
                    {ep.summary}
                  </p>
                  <div className="text-[11px] text-[var(--text-tertiary)]">
                    {formatDateTime(ep.event_time)}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    await lucidApi.deleteEpisode(ep.episode_id);
                    pushToast("success", "已删除");
                    void loadAll();
                  }}
                  className="p-1.5 rounded-lg text-[var(--text-tertiary)] hover:text-rose-500 cursor-pointer shrink-0"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            ))
          )}
        </div>
      )}

      {/* 5. 大文件引用 */}
      {memorySubTab === "artifacts" && (
        <div className="grid grid-cols-1 md:grid-cols-[248px_minmax(0,1fr)] gap-3 items-start">
          <div className="space-y-2 max-h-[540px] overflow-y-auto pr-0.5">
            {scopedArtifacts.length === 0 ? (
              <div className="py-12 text-center text-[12.5px] text-[var(--text-tertiary)]">
                当前范围下暂无大文本与上传文件引用
              </div>
            ) : (
              scopedArtifacts.map((art) => {
                const selected = activeArtifact?.meta.artifact_id === art.artifact_id;
                return (
                  <button
                    key={art.artifact_id}
                    type="button"
                    onClick={() => void handleOpenArtifact(art)}
                    className={`w-full text-left p-3 rounded-2xl border transition-colors cursor-pointer ${
                      selected
                        ? "bg-[var(--accent-soft)] border-[var(--accent)]/45 shadow-xs"
                        : "bg-[var(--glass-surface-subtle)] border-[var(--divider)] hover:border-[var(--accent)]/25"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-[12px]">
                      <span className="font-semibold flex items-center gap-1.5 min-w-0">
                        <FileCode2 className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />
                        <span className="truncate">{art.title || art.artifact_id}</span>
                      </span>
                      <span className="text-[11px] font-mono text-[var(--text-tertiary)] shrink-0">
                        {art.line_count} 行
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>

          <div className="min-w-0">
            {loadingArtifact ? (
              <div className="rounded-2xl liquid-pill min-h-[280px] flex items-center justify-center gap-2 text-[12.5px] text-[var(--text-tertiary)]">
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>正在加载文件内容…</span>
              </div>
            ) : activeArtifact ? (
              <ArtifactViewer
                artifact={activeArtifact}
                onTogglePin={() => void handleToggleArtifactPin()}
                onArtifactClick={(aid) => void handleOpenArtifact({ artifact_id: aid })}
                onCopySuccess={() => pushToast("success", "已复制文件内容")}
                maxBodyHeightClass="max-h-[440px]"
              />
            ) : (
              <div className="rounded-2xl liquid-pill min-h-[280px] flex items-center justify-center text-[12px] text-[var(--text-tertiary)]">
                点击左侧条目以 Markdown 排版预览全文
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
