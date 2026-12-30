/** 管家设置内嵌面板：四层记忆与核心画像管理 */

import React, { useCallback, useEffect, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  Check,
  FileCode2,
  Lock,
  Pin,
  Plus,
  RefreshCw,
  Save,
  Search,
  Trash2,
  Unlock,
} from "lucide-react";
import { lucidApi } from "../api/client";
import { useLucidStore, type MemorySubTab } from "../store/useLucidStore";
import type {
  ArtifactMeta,
  ArtifactReadResult,
  ConflictItem,
  EpisodeItem,
  FactCategory,
  FactItem,
  ProfileDTO,
} from "../types/lucid";
import { formatDateTime } from "../utils/format";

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
    memorySubTab,
    setMemorySubTab,
    memorySearchHint,
    setMemorySearchHint,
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

  const filteredFacts = useMemo(() => {
    const q = factSearch.trim().toLowerCase();
    if (!q) return facts;
    return facts.filter(
      (f) =>
        f.entity.toLowerCase().includes(q) ||
        f.key.toLowerCase().includes(q) ||
        f.value.toLowerCase().includes(q)
    );
  }, [factSearch, facts]);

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
      setNewFact({ category: "preference", entity: "", key: "", value: "", note: "" });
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
    { id: "facts", label: "事实记忆", count: facts.length },
    { id: "conflicts", label: "待裁决冲突", count: conflicts.length },
    { id: "episodes", label: "历史摘要", count: episodes.length },
    { id: "artifacts", label: "文件引用", count: artifacts.length },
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
        <button
          type="button"
          onClick={() => void loadAll()}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--accent)] cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          <span>刷新</span>
        </button>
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
                placeholder="对象（如：张三 / 用户）"
                className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
              />
              <input
                type="text"
                value={newFact.key}
                onChange={(e) => setNewFact((s) => ({ ...s, key: e.target.value }))}
                placeholder="属性（如：邮箱 / 偏好）"
                className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
              />
              <input
                type="text"
                value={newFact.value}
                onChange={(e) => setNewFact((s) => ({ ...s, value: e.target.value }))}
                placeholder="内容值"
                className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)]"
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
                      <div className="text-[13px] font-semibold truncate">
                        {fact.entity} · <span className="text-[var(--text-tertiary)] font-normal">{fact.key}</span>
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
                          title="置顶"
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
          {conflicts.length === 0 ? (
            <div className="py-14 text-center text-[13px] text-[var(--text-tertiary)]">
              当前没有待处理的记忆冲突
            </div>
          ) : (
            conflicts.map((item) => (
              <div
                key={item.proposal.fact_id}
                className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-amber-500/35 p-4 space-y-3"
              >
                <div className="flex items-center gap-2 font-semibold text-[14px]">
                  <AlertTriangle className="w-4 h-4 text-amber-500" />
                  <span>
                    {item.proposal.entity} · {item.proposal.key}
                  </span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-[13px]">
                  <div className="rounded-xl p-3 bg-black/[0.03] dark:bg-white/[0.04]">
                    <div className="text-[11px] text-[var(--text-tertiary)] mb-1">现有记录</div>
                    <div className="font-semibold">{item.existing?.value ?? "无旧值"}</div>
                  </div>
                  <div className="rounded-xl p-3 bg-amber-500/10">
                    <div className="text-[11px] text-amber-700 dark:text-amber-300 mb-1">新发现提案</div>
                    <div className="font-semibold">{item.proposal.value}</div>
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
                    保留旧值
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleResolveConflict(item.proposal.fact_id, "keep_both")}
                    className="px-3.5 py-1.5 rounded-full liquid-pill text-[12px] text-[var(--accent)] cursor-pointer"
                  >
                    二者并存
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      )}

      {/* 4. 情景摘要 */}
      {memorySubTab === "episodes" && (
        <div className="space-y-2.5">
          {episodes.length === 0 ? (
            <div className="py-12 text-center text-[13px] text-[var(--text-tertiary)]">
              暂无历史情景记忆
            </div>
          ) : (
            episodes.map((ep) => (
              <div
                key={ep.episode_id}
                className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 flex items-start justify-between gap-3"
              >
                <div className="space-y-1 min-w-0">
                  <div className="text-[13.5px] font-semibold">{ep.title}</div>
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
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="space-y-2">
            {artifacts.length === 0 ? (
              <div className="py-12 text-center text-[12.5px] text-[var(--text-tertiary)]">
                暂无大文本与上传文件引用
              </div>
            ) : (
              artifacts.map((art) => (
                <button
                  key={art.artifact_id}
                  type="button"
                  onClick={async () => {
                    const data = await lucidApi.readArtifact(art.artifact_id, 1, 200);
                    setActiveArtifact(data);
                  }}
                  className={`w-full text-left p-3 rounded-2xl border transition-colors cursor-pointer ${
                    activeArtifact?.meta.artifact_id === art.artifact_id
                      ? "bg-[var(--accent-soft)] border-[var(--accent)]/40"
                      : "bg-[var(--glass-surface-subtle)] border-[var(--divider)]"
                  }`}
                >
                  <div className="flex items-center justify-between text-[12px]">
                    <span className="font-semibold flex items-center gap-1.5 truncate">
                      <FileCode2 className="w-3.5 h-3.5 text-[var(--accent)] shrink-0" />
                      <span className="truncate">{art.title || art.artifact_id}</span>
                    </span>
                    <span className="text-[11px] text-[var(--text-tertiary)] shrink-0">
                      {art.line_count} 行
                    </span>
                  </div>
                </button>
              ))
            )}
          </div>

          <div className="rounded-2xl bg-[var(--code-bg)] border border-[var(--code-border)] p-3 min-h-[260px]">
            {activeArtifact ? (
              <pre className="m-0 font-mono text-[11.5px] leading-relaxed max-h-[380px] overflow-auto whitespace-pre-wrap break-all">
                {activeArtifact.content}
              </pre>
            ) : (
              <div className="h-full flex items-center justify-center text-[12px] text-[var(--text-tertiary)]">
                点击左侧条目预览全文
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
