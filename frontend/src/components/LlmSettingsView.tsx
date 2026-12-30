/** 管家设置内嵌面板：多方案大模型配置（自定义 API Key / Base URL / Model + 一键切换 + 连通性测试） */

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  Brain,
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  Link2,
  Loader2,
  Pencil,
  PlugZap,
  Plus,
  RefreshCw,
  Server,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { lucidApi } from "../api/client";
import { useLucidStore } from "../store/useLucidStore";
import type {
  LLMConfigResponse,
  LLMProfileDTO,
  LLMProviderPresetDTO,
  LLMTestResponse,
} from "../types/lucid";

interface DraftFormState {
  editingId: string | null; // null = 新增
  name: string;
  provider: string;
  model: string;
  baseUrl: string;
  apiKey: string;
  clearApiKey: boolean;
  note: string;
  hasExistingKey: boolean;
  existingMaskedKey: string;
}

const EMPTY_DRAFT: DraftFormState = {
  editingId: null,
  name: "",
  provider: "deepseek",
  model: "deepseek-chat",
  baseUrl: "https://api.deepseek.com",
  apiKey: "",
  clearApiKey: false,
  note: "",
  hasExistingKey: false,
  existingMaskedKey: "",
};

export const LlmSettingsView: React.FC = () => {
  const { llmConfig, setLlmConfig, pushToast } = useLucidStore();
  const [config, setConfig] = useState<LLMConfigResponse | null>(llmConfig);
  const [loading, setLoading] = useState(!llmConfig);

  const [formOpen, setFormOpen] = useState(false);
  const [draft, setDraft] = useState<DraftFormState>(EMPTY_DRAFT);
  const [showKey, setShowKey] = useState(false);
  const [saving, setSaving] = useState(false);

  const [testingDraft, setTestingDraft] = useState(false);
  const [draftTestResult, setDraftTestResult] = useState<LLMTestResponse | null>(null);
  const [testingProfileId, setTestingProfileId] = useState<string | null>(null);
  const [profileTestResults, setProfileTestResults] = useState<Record<string, LLMTestResponse>>({});

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const data = await lucidApi.getLlmConfig();
      setConfig(data);
      setLlmConfig(data);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "加载模型配置失败");
    } finally {
      setLoading(false);
    }
  }, [pushToast, setLlmConfig]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const presets = useMemo(() => config?.presets ?? [], [config?.presets]);
  const currentPreset = useMemo(
    () => presets.find((p) => p.provider === draft.provider) ?? null,
    [draft.provider, presets]
  );

  const openCreateForm = () => {
    const firstPreset = presets[0];
    setDraft({
      editingId: null,
      name: firstPreset ? `${firstPreset.label} 方案` : "新模型方案",
      provider: firstPreset?.provider || "compatible",
      model: firstPreset?.default_model || "",
      baseUrl: firstPreset?.default_base_url || "",
      apiKey: "",
      clearApiKey: false,
      note: "",
      hasExistingKey: false,
      existingMaskedKey: "",
    });
    setShowKey(false);
    setDraftTestResult(null);
    setFormOpen(true);
  };

  const openEditForm = (profile: LLMProfileDTO) => {
    setDraft({
      editingId: profile.profile_id,
      name: profile.name,
      provider: profile.provider,
      model: profile.model,
      baseUrl: profile.base_url,
      apiKey: "",
      clearApiKey: false,
      note: profile.note || "",
      hasExistingKey: profile.has_api_key,
      existingMaskedKey: profile.api_key_masked,
    });
    setShowKey(false);
    setDraftTestResult(null);
    setFormOpen(true);
  };

  const applyPreset = (preset: LLMProviderPresetDTO) => {
    setDraft((prev) => ({
      ...prev,
      provider: preset.provider,
      baseUrl: preset.default_base_url,
      model: preset.default_model || prev.model,
      name:
        !prev.editingId && (!prev.name.trim() || prev.name.endsWith(" 方案"))
          ? `${preset.label} 方案`
          : prev.name,
    }));
    setDraftTestResult(null);
  };

  const handleSaveDraft = async (activate: boolean) => {
    if (!draft.name.trim()) {
      pushToast("warning", "请填写方案名称");
      return;
    }
    if (!draft.model.trim()) {
      pushToast("warning", "请填写模型名称（如 deepseek-chat / gpt-4o）");
      return;
    }
    setSaving(true);
    try {
      const payload = {
        name: draft.name.trim(),
        provider: draft.provider.trim().toLowerCase() || "compatible",
        model: draft.model.trim(),
        base_url: draft.baseUrl.trim(),
        api_key: draft.apiKey.trim() ? draft.apiKey.trim() : null,
        clear_api_key: draft.clearApiKey,
        note: draft.note.trim(),
        activate,
      };
      const updated = draft.editingId
        ? await lucidApi.updateLlmProfile(draft.editingId, payload)
        : await lucidApi.createLlmProfile(payload);
      setConfig(updated);
      setLlmConfig(updated);
      setFormOpen(false);
      setDraftTestResult(null);
      pushToast(
        "success",
        activate
          ? `已保存并热切换至「${updated.active_profile_name}」`
          : "模型方案已保存（无需重启即可切换）"
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "保存模型方案失败");
    } finally {
      setSaving(false);
    }
  };

  const handleTestDraft = async () => {
    if (!draft.model.trim()) {
      pushToast("warning", "请先填写模型名称");
      return;
    }
    setTestingDraft(true);
    setDraftTestResult(null);
    try {
      const res = await lucidApi.testLlmConnection({
        profile_id: draft.editingId,
        provider: draft.provider,
        model: draft.model.trim(),
        base_url: draft.baseUrl.trim(),
        api_key: draft.apiKey.trim() || undefined,
      });
      setDraftTestResult(res);
      if (res.ok) {
        pushToast("success", `连通成功（${res.latency_ms} ms）`);
      } else {
        pushToast("error", res.error || "模型端点连通失败");
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "测试请求失败");
    } finally {
      setTestingDraft(false);
    }
  };

  const handleTestProfile = async (profileId: string) => {
    setTestingProfileId(profileId);
    try {
      const res = await lucidApi.testLlmConnection({ profile_id: profileId });
      setProfileTestResults((prev) => ({ ...prev, [profileId]: res }));
      if (res.ok) {
        pushToast("success", `连通成功：${res.model}（${res.latency_ms} ms）`);
      } else {
        pushToast("error", res.error || "连接测试失败");
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "测试连接失败");
    } finally {
      setTestingProfileId(null);
    }
  };

  const handleActivateProfile = async (profileId: string) => {
    try {
      const updated = await lucidApi.activateLlmProfile(profileId);
      setConfig(updated);
      setLlmConfig(updated);
      pushToast("success", `已切换主模型：${updated.active_profile_name}（${updated.active_model}）`);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "切换主模型失败");
    }
  };

  const handleToggleMemoryProfile = async (profile: LLMProfileDTO) => {
    try {
      const targetId = profile.is_memory_active ? null : profile.profile_id;
      const updated = await lucidApi.activateMemoryLlmProfile(targetId);
      setConfig(updated);
      setLlmConfig(updated);
      pushToast(
        "success",
        targetId
          ? `后台记忆提炼已切至「${profile.name}」`
          : "后台记忆提炼已恢复跟随主模型"
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "更新记忆模型失败");
    }
  };

  const handleDeleteProfile = async (profile: LLMProfileDTO) => {
    try {
      const updated = await lucidApi.deleteLlmProfile(profile.profile_id);
      setConfig(updated);
      setLlmConfig(updated);
      pushToast("success", `已删除方案「${profile.name}」`);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "删除方案失败");
    }
  };

  const activeMemoryProfile = useMemo(
    () => config?.profiles.find((p) => p.is_memory_active) ?? null,
    [config?.profiles]
  );

  return (
    <div className="space-y-4 pr-8">
      {/* 顶栏标题与操作 */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="m-0 text-[17px] font-bold tracking-tight">模型与 API 端点</h2>
          <p className="m-0 text-[12px] text-[var(--text-tertiary)] mt-0.5">
            支持保存多套 OpenAI 兼容端点、API Key 与模型方案并零重启一键热切换（密钥仅保存在本机）。
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void refresh()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>刷新</span>
          </button>
          <button
            type="button"
            onClick={openCreateForm}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 cursor-pointer shadow-sm"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>新增方案</span>
          </button>
        </div>
      </div>

      {/* 当前生效总览卡 */}
      {config && (
        <div className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-4 grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div className="space-y-1 min-w-0">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-tertiary)]">
              <Sparkles className="w-3.5 h-3.5 text-[var(--text-primary)]" />
              <span>当前主对话模型（实时热生效）</span>
            </div>
            <div className="text-[14px] font-bold text-[var(--text-primary)] truncate">
              {config.active_profile_name || "默认方案"} ·{" "}
              <span className="font-mono text-[13px]">{config.active_model || "未配置"}</span>
            </div>
            <div className="text-[11px] font-mono text-[var(--text-tertiary)] truncate" title={config.active_base_url}>
              {config.active_base_url || "OpenAI 默认端点"}
            </div>
          </div>

          <div className="space-y-1 min-w-0 sm:border-l sm:border-[var(--divider)] sm:pl-4">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[var(--text-tertiary)]">
              <Brain className="w-3.5 h-3.5" />
              <span>后台摘要与记忆提炼模型</span>
            </div>
            <div className="text-[13.5px] font-semibold text-[var(--text-primary)] truncate">
              {activeMemoryProfile
                ? `${activeMemoryProfile.name} · ${activeMemoryProfile.model}`
                : "自动跟随主模型"}
            </div>
            <div className="text-[11px] text-[var(--text-tertiary)]">
              {activeMemoryProfile
                ? "已单独指定轻量模型执行摘要与记忆提炼，节省主模型费用。"
                : "可在下方任意方案上点击「设为记忆模型」单独分配低价小模型。"}
            </div>
          </div>
        </div>
      )}

      {/* 新增 / 编辑方案表单 */}
      {formOpen && (
        <div className="rounded-[24px] liquid-glass-strong border border-[var(--divider)] p-4 space-y-3.5">
          <div className="flex items-center justify-between gap-2">
            <div className="text-[14px] font-bold text-[var(--text-primary)]">
              {draft.editingId ? "编辑模型方案" : "新增模型方案"}
            </div>
            <button
              type="button"
              onClick={() => {
                setFormOpen(false);
                setDraftTestResult(null);
              }}
              className="p-1 rounded-full hover:bg-[var(--accent-soft)] text-[var(--text-tertiary)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* 快捷预设提供商胶囊 */}
          <div className="space-y-1.5">
            <div className="text-[11.5px] font-medium text-[var(--text-tertiary)]">
              快捷选择提供商模板（所有端点和模型名均可下方自由修改）
            </div>
            <div className="flex items-center gap-1.5 flex-wrap">
              {presets.map((preset) => {
                const active = draft.provider === preset.provider;
                return (
                  <button
                    key={preset.provider}
                    type="button"
                    onClick={() => applyPreset(preset)}
                    className={`px-2.5 py-1 rounded-full text-[11.5px] font-semibold transition-colors cursor-pointer ${
                      active
                        ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                        : "liquid-pill text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                    }`}
                    title={preset.description}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <label className="space-y-1 block">
              <span className="text-[11.5px] font-medium text-[var(--text-secondary)]">方案名称</span>
              <input
                type="text"
                value={draft.name}
                onChange={(e) => setDraft((s) => ({ ...s, name: e.target.value }))}
                placeholder="例如：DeepSeek 日常 / 中转 GPT-4o / 本地 Ollama"
                className="w-full rounded-xl px-3 py-2 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/25"
              />
            </label>

            <label className="space-y-1 block">
              <span className="text-[11.5px] font-medium text-[var(--text-secondary)]">模型名称（Model ID）</span>
              <input
                type="text"
                value={draft.model}
                onChange={(e) => setDraft((s) => ({ ...s, model: e.target.value }))}
                placeholder="例如：deepseek-chat / gpt-4o-mini / qwen-plus"
                className="w-full rounded-xl px-3 py-2 font-mono text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/25"
              />
              {currentPreset && currentPreset.suggested_models.length > 0 && (
                <div className="flex items-center gap-1 flex-wrap pt-0.5">
                  {currentPreset.suggested_models.map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setDraft((s) => ({ ...s, model: m }))}
                      className={`px-2 py-0.5 rounded-md font-mono text-[10.5px] cursor-pointer transition-colors ${
                        draft.model === m
                          ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                          : "bg-[var(--accent-soft)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              )}
            </label>

            <label className="space-y-1 block sm:col-span-2">
              <span className="text-[11.5px] font-medium text-[var(--text-secondary)] flex items-center gap-1">
                <Link2 className="w-3.5 h-3.5" />
                <span>请求端点（Base URL）</span>
              </span>
              <input
                type="text"
                value={draft.baseUrl}
                onChange={(e) => setDraft((s) => ({ ...s, baseUrl: e.target.value }))}
                placeholder="https://api.openai.com/v1 或 https://你的中转域名/v1 或 http://127.0.0.1:11434/v1"
                className="w-full rounded-xl px-3 py-2 font-mono text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/25"
              />
            </label>

            <div className="space-y-1 sm:col-span-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11.5px] font-medium text-[var(--text-secondary)] flex items-center gap-1">
                  <KeyRound className="w-3.5 h-3.5" />
                  <span>API Key</span>
                  {currentPreset && !currentPreset.requires_api_key && (
                    <span className="text-[10.5px] text-emerald-600 dark:text-emerald-400">
                      （本地服务可留空免密）
                    </span>
                  )}
                </span>
                {draft.editingId && draft.hasExistingKey && !draft.clearApiKey && (
                  <span className="font-mono text-[11px] text-[var(--text-tertiary)]">
                    当前已保存：{draft.existingMaskedKey}（留空则保留不变）
                  </span>
                )}
              </div>
              <div className="relative flex items-center gap-2">
                <div className="relative flex-1">
                  <input
                    type={showKey ? "text" : "password"}
                    value={draft.apiKey}
                    onChange={(e) =>
                      setDraft((s) => ({ ...s, apiKey: e.target.value, clearApiKey: false }))
                    }
                    placeholder={
                      draft.editingId && draft.hasExistingKey
                        ? "留空保留现有 API Key，或输入新 Key 覆盖…"
                        : currentPreset && !currentPreset.requires_api_key
                        ? "本地 Ollama 可留空"
                        : "sk-..."
                    }
                    autoComplete="off"
                    className="w-full rounded-xl pl-3 pr-9 py-2 font-mono text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]/25"
                  />
                  <button
                    type="button"
                    onClick={() => setShowKey((v) => !v)}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[var(--text-tertiary)] hover:text-[var(--text-primary)] cursor-pointer"
                    title={showKey ? "隐藏 API Key" : "显示 API Key"}
                  >
                    {showKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
              </div>
            </div>

            <label className="space-y-1 block sm:col-span-2">
              <span className="text-[11.5px] font-medium text-[var(--text-secondary)]">备注（可选）</span>
              <input
                type="text"
                value={draft.note}
                onChange={(e) => setDraft((s) => ({ ...s, note: e.target.value }))}
                placeholder="例如：公司内部中转 / 深度代码审查专用 / 低价记忆提炼"
                className="w-full rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] focus:outline-none"
              />
            </label>
          </div>

          {/* 表单内即时测试结果 */}
          {draftTestResult && (
            <div
              className={`rounded-xl px-3 py-2 text-[12px] flex items-start gap-2 ${
                draftTestResult.ok
                  ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25"
                  : "bg-rose-500/12 text-rose-600 dark:text-rose-300 border border-rose-500/25"
              }`}
            >
              {draftTestResult.ok ? (
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
              ) : (
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              )}
              <div className="min-w-0 break-words">
                {draftTestResult.ok ? (
                  <span>
                    连接成功！模型 <strong className="font-mono">{draftTestResult.model}</strong> 响应耗时{" "}
                    <strong className="font-mono">{draftTestResult.latency_ms} ms</strong>（回复：{draftTestResult.reply_preview}）
                  </span>
                ) : (
                  <span>{draftTestResult.error}</span>
                )}
              </div>
            </div>
          )}

          <div className="flex items-center justify-between gap-2 flex-wrap pt-1">
            <button
              type="button"
              disabled={testingDraft || saving}
              onClick={() => void handleTestDraft()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-semibold text-[var(--text-primary)] hover:bg-[var(--accent-soft)] cursor-pointer disabled:opacity-50"
            >
              {testingDraft ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <PlugZap className="w-3.5 h-3.5" />
              )}
              <span>{testingDraft ? "正在探测端点…" : "测试连接"}</span>
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setFormOpen(false);
                  setDraftTestResult(null);
                }}
                className="px-3 py-1.5 rounded-full liquid-pill text-[12px] cursor-pointer"
              >
                取消
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleSaveDraft(false)}
                className="px-3.5 py-1.5 rounded-full liquid-pill text-[12px] font-semibold text-[var(--text-primary)] hover:bg-[var(--accent-soft)] cursor-pointer disabled:opacity-50"
              >
                仅保存
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleSaveDraft(true)}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 cursor-pointer disabled:opacity-50"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{saving ? "保存中…" : "保存并启用"}</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 已保存方案列表 */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between text-[12px] text-[var(--text-tertiary)] px-0.5">
          <span>已保存的模型方案（{config?.profiles.length ?? 0}）</span>
          {config?.config_path && (
            <span className="font-mono text-[10.5px] truncate max-w-[360px]" title={config.config_path}>
              本地存储：{config.config_path}
            </span>
          )}
        </div>

        {!config || config.profiles.length === 0 ? (
          <div className="rounded-2xl liquid-pill py-12 text-center space-y-2 text-[12.5px] text-[var(--text-tertiary)]">
            <Server className="w-7 h-7 mx-auto opacity-35" />
            <div>还没有保存自定义模型方案</div>
            <button
              type="button"
              onClick={openCreateForm}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              <span>新增第一个方案</span>
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {config.profiles.map((profile) => {
              const testRes = profileTestResults[profile.profile_id];
              const isTesting = testingProfileId === profile.profile_id;
              return (
                <div
                  key={profile.profile_id}
                  className={`rounded-2xl p-4 space-y-3 border transition-all ${
                    profile.is_active
                      ? "liquid-glass-strong border-[var(--accent)]/45 shadow-sm"
                      : "bg-[var(--glass-surface-subtle)] border-[var(--divider)]"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="text-[14px] font-bold text-[var(--text-primary)] truncate">
                          {profile.name}
                        </span>
                        {profile.is_active && (
                          <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-[var(--accent)] text-[var(--accent-fg)]">
                            主模型使用中
                          </span>
                        )}
                        {profile.is_memory_active && (
                          <span className="px-2 py-0.5 rounded-full text-[10px] font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                            记忆提炼专用
                          </span>
                        )}
                        {profile.is_env_fallback && (
                          <span className="px-1.5 py-0.5 rounded text-[10px] font-mono bg-[var(--accent-soft)] text-[var(--text-tertiary)]">
                            .env
                          </span>
                        )}
                      </div>
                      <div className="font-mono text-[12px] text-[var(--text-secondary)] truncate">
                        {profile.provider} / {profile.model}
                      </div>
                    </div>

                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() => openEditForm(profile)}
                        className="p-1.5 rounded-lg hover:bg-[var(--accent-soft)] text-[var(--text-tertiary)] hover:text-[var(--text-primary)] cursor-pointer"
                        title="编辑方案"
                      >
                        <Pencil className="w-3.5 h-3.5" />
                      </button>
                      {!profile.is_env_fallback && (
                        <button
                          type="button"
                          onClick={() => void handleDeleteProfile(profile)}
                          className="p-1.5 rounded-lg hover:bg-rose-500/15 text-[var(--text-tertiary)] hover:text-rose-500 cursor-pointer"
                          title="删除方案"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="space-y-1 text-[11.5px] text-[var(--text-tertiary)]">
                    <div className="flex items-center gap-1.5 font-mono truncate" title={profile.base_url}>
                      <Link2 className="w-3 h-3 shrink-0 opacity-75" />
                      <span className="truncate">{profile.base_url || "默认官方端点"}</span>
                    </div>
                    <div className="flex items-center gap-1.5 font-mono">
                      <KeyRound className="w-3 h-3 shrink-0 opacity-75" />
                      <span>
                        {profile.has_api_key
                          ? profile.api_key_masked
                          : profile.provider === "ollama"
                          ? "本地免密"
                          : "未配置 API Key"}
                      </span>
                    </div>
                    {profile.note && (
                      <div className="text-[11.5px] text-[var(--text-secondary)] pt-0.5 truncate">
                        {profile.note}
                      </div>
                    )}
                  </div>

                  {testRes && (
                    <div
                      className={`rounded-xl px-2.5 py-1.5 text-[11px] flex items-start gap-1.5 ${
                        testRes.ok
                          ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                          : "bg-rose-500/12 text-rose-600 dark:text-rose-300"
                      }`}
                    >
                      {testRes.ok ? (
                        <CheckCircle2 className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      ) : (
                        <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      )}
                      <span className="break-words">
                        {testRes.ok
                          ? `连通正常 · ${testRes.latency_ms} ms`
                          : testRes.error}
                      </span>
                    </div>
                  )}

                  <div className="flex items-center gap-1.5 flex-wrap pt-1 border-t border-[var(--divider)]">
                    {!profile.is_active ? (
                      <button
                        type="button"
                        onClick={() => void handleActivateProfile(profile.profile_id)}
                        className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[11.5px] font-semibold hover:opacity-85 cursor-pointer"
                      >
                        <Check className="w-3 h-3" />
                        <span>启用为主模型</span>
                      </button>
                    ) : (
                      <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-emerald-500/12 text-emerald-700 dark:text-emerald-300 text-[11px] font-semibold">
                        <CheckCircle2 className="w-3 h-3" />
                        <span>已启用</span>
                      </span>
                    )}

                    <button
                      type="button"
                      onClick={() => void handleToggleMemoryProfile(profile)}
                      className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-medium cursor-pointer transition-colors ${
                        profile.is_memory_active
                          ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                          : "bg-[var(--accent-soft)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                      title={
                        profile.is_memory_active
                          ? "点击取消专用，恢复跟随主模型"
                          : "指定此方案专用于后台摘要与长期记忆提炼"
                      }
                    >
                      <Brain className="w-3 h-3" />
                      <span>{profile.is_memory_active ? "取消记忆专用" : "设为记忆模型"}</span>
                    </button>

                    <button
                      type="button"
                      disabled={isTesting}
                      onClick={() => void handleTestProfile(profile.profile_id)}
                      className="ml-auto inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[var(--accent-soft)] text-[11px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer disabled:opacity-50"
                    >
                      {isTesting ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <PlugZap className="w-3 h-3" />
                      )}
                      <span>{isTesting ? "探测中" : "测速"}</span>
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
