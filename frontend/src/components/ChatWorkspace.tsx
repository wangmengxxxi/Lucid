/** Codex 黑白极简主对话工作区 + 常驻「透明审计」状态胶囊 + 全链路文件上传 */

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowDown,
  ArrowUp,
  Brain,
  Check,
  ChevronDown,
  Clock3,
  CornerDownRight,
  FileCode2,
  FileText,
  FolderOpen,
  FolderPlus,
  Image as ImageIcon,
  Loader2,
  Moon,
  PanelLeft,
  Paperclip,
  RotateCcw,
  ScanEye,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Sun,
  UploadCloud,
  X,
} from "lucide-react";
import { lucidApi } from "../api/client";
import {
  extractFolderBasename,
  parseMessageWithAttachments,
  useLucidStore,
} from "../store/useLucidStore";
import type { ApprovalItem, LucidEvent, UploadedFileDTO } from "../types/lucid";
import { resolveBackendUrl } from "../utils/desktop";
import { InlineApprovalCard } from "./InlineApprovalCard";
import { MarkdownContent } from "./MarkdownContent";
import { NomiAvatar } from "./NomiAvatar";
import { ThinkingCapsule } from "./ThinkingCapsule";

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

interface PendingAttachment {
  localId: string;
  file: File;
  previewUrl?: string;
  status: "uploading" | "ready" | "error";
  uploaded?: UploadedFileDTO;
  error?: string;
}

export const ChatWorkspace: React.FC = () => {
  const {
    theme,
    toggleTheme,
    sidebarOpen,
    toggleSidebar,
    inspectorOpen,
    toggleInspector,
    openSettings,
    llmConfig,
    switchActiveLlmProfile,
    sessions,
    currentSessionId,
    messages,
    events,
    dags,
    sessionApprovals,
    pendingApprovals,
    interruptedRun,
    isStreaming,
    streamingText,
    streamingRunId,
    streamingEvents,
    streamingSteerNotes,
    streamingStartedAt,
    sendMessage,
    cancelCurrentRun,
    steerCurrentRun,
    resumeInterruptedRun,
    inspectRun,
    inspectArtifact,
    openWorkspaceFiles,
    pickAndBindCurrentWorkspace,
    pendingComposerInsert,
    consumeComposerInsert,
    refreshSessionData,
    pushToast,
  } = useLucidStore();

  const [input, setInput] = useState("");
  const [attachments, setAttachments] = useState<PendingAttachment[]>([]);
  const [draggingOver, setDraggingOver] = useState(false);
  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [modelMenuOpen, setModelMenuOpen] = useState(false);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const modelMenuRef = useRef<HTMLDivElement | null>(null);
  const dragDepthRef = useRef(0);
  const lastCenteredSessionRef = useRef<string | null>(null);

  useEffect(() => {
    if (!modelMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (modelMenuRef.current && !modelMenuRef.current.contains(e.target as Node)) {
        setModelMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModelMenuOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [modelMenuOpen]);

  const currentSession = useMemo(
    () => sessions.find((s) => s.session_id === currentSessionId) ?? null,
    [currentSessionId, sessions]
  );
  const workspaceFolderName = useMemo(
    () => extractFolderBasename(currentSession?.workspace_path),
    [currentSession?.workspace_path]
  );

  // 响应工作区文件浏览器的「引用到对话」快捷填入
  useEffect(() => {
    if (!pendingComposerInsert) return;
    setInput((prev) =>
      prev.trim() ? `${prev.trimEnd()}\n${pendingComposerInsert}` : pendingComposerInsert
    );
    consumeComposerInsert();
    window.requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (el) {
        el.focus();
        el.style.height = "auto";
        el.style.height = `${Math.min(180, el.scrollHeight)}px`;
      }
    });
  }, [consumeComposerInsert, pendingComposerInsert]);

  const eventsByRun = useMemo(() => {
    const map = new Map<string, LucidEvent[]>();
    for (const ev of events) {
      // B5: 将 DAG 子 Agent（parent_run_id）事件一并归组到主运行胶囊下
      const rootRunId = ev.parent_run_id || ev.run_id;
      const arr = map.get(rootRunId) ?? [];
      arr.push(ev);
      map.set(rootRunId, arr);
    }
    return map;
  }, [events]);

  const dagRunIds = useMemo(() => new Set(dags.map((d) => d.run_id)), [dags]);

  const approvalsByRun = useMemo(() => {
    const map = new Map<string, ApprovalItem[]>();
    for (const ap of sessionApprovals) {
      const arr = map.get(ap.run_id) ?? [];
      arr.push(ap);
      map.set(ap.run_id, arr);
    }
    return map;
  }, [sessionApprovals]);

  const displayMessages = useMemo(() => {
    return messages.filter((m) => {
      if (m.role === "human") return Boolean(m.content?.trim());
      if (m.role === "ai") return Boolean(m.content?.trim());
      return false;
    });
  }, [messages]);

  const orphanPendingApprovals = useMemo(() => {
    const renderedIds = new Set<string>();
    for (const m of displayMessages) {
      if (m.role === "ai" && m.run_id) {
        (approvalsByRun.get(m.run_id) ?? []).forEach((a) => renderedIds.add(a.approval_id));
      }
    }
    return sessionApprovals.filter(
      (a) => a.status === "pending" && !renderedIds.has(a.approval_id)
    );
  }, [approvalsByRun, displayMessages, sessionApprovals]);

  const updateScrollBottomVisibility = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceToBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowScrollBottom(distanceToBottom > 48);
  }, []);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = "smooth") => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior });
  }, []);

  // 仅在切换会话首次加载完成时定位到底部一次；AI 流式输出期间绝不抢占用户当前阅读视角
  useEffect(() => {
    if (!currentSessionId) return;
    if (lastCenteredSessionRef.current !== currentSessionId && displayMessages.length > 0) {
      lastCenteredSessionRef.current = currentSessionId;
      window.requestAnimationFrame(() => {
        scrollToBottom("auto");
        updateScrollBottomVisibility();
      });
    } else if (lastCenteredSessionRef.current !== currentSessionId) {
      lastCenteredSessionRef.current = currentSessionId;
      setShowScrollBottom(false);
    }
  }, [currentSessionId, displayMessages.length, scrollToBottom, updateScrollBottomVisibility]);

  // 内容增长时仅刷新「回到底部」按钮可见状态，绝不强制移动用户滚动位置
  useEffect(() => {
    const frame = window.requestAnimationFrame(updateScrollBottomVisibility);
    return () => window.cancelAnimationFrame(frame);
  }, [
    displayMessages.length,
    isStreaming,
    streamingText,
    streamingEvents.length,
    orphanPendingApprovals.length,
    updateScrollBottomVisibility,
  ]);

  const handleFilesSelected = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (!files.length) return;

    const sid = currentSessionId || "global";
    const items: PendingAttachment[] = files.map((file) => ({
      localId: `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
      file,
      previewUrl: file.type.startsWith("image/") ? URL.createObjectURL(file) : undefined,
      status: "uploading",
    }));

    setAttachments((prev) => [...prev, ...items]);

    await Promise.all(
      items.map(async (item) => {
        try {
          const uploaded = await lucidApi.uploadFile(item.file, sid);
          setAttachments((prev) =>
            prev.map((p) =>
              p.localId === item.localId ? { ...p, status: "ready", uploaded } : p
            )
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : "上传失败";
          setAttachments((prev) =>
            prev.map((p) =>
              p.localId === item.localId ? { ...p, status: "error", error: msg } : p
            )
          );
          pushToast("error", `${item.file.name}：${msg}`);
        }
      })
    );
  };

  const removeAttachment = (localId: string) => {
    setAttachments((prev) => {
      const target = prev.find((p) => p.localId === localId);
      if (target?.previewUrl) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((p) => p.localId !== localId);
    });
  };

  const uploadingCount = attachments.filter((a) => a.status === "uploading").length;
  const readyAttachments = attachments
    .filter((a) => a.status === "ready" && a.uploaded)
    .map((a) => a.uploaded!);

  const canSend =
    !isStreaming &&
    uploadingCount === 0 &&
    (Boolean(input.trim()) || readyAttachments.length > 0);

  const handleSubmit = () => {
    const text = input.trim();
    if (isStreaming) {
      if (!text) return;
      setInput("");
      if (textareaRef.current) textareaRef.current.style.height = "auto";
      void steerCurrentRun(text);
      return;
    }
    if (!canSend) return;
    const toSend = [...readyAttachments];
    attachments.forEach((a) => {
      if (a.previewUrl) URL.revokeObjectURL(a.previewUrl);
    });
    setInput("");
    setAttachments([]);
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
    void sendMessage(text, toSend);
    // 发送瞬间滚到新提问位置一次，随后完全锁定在用户当前阅读区
    window.requestAnimationFrame(() => scrollToBottom("smooth"));
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const pastedFiles = Array.from(e.clipboardData.files || []);
    if (pastedFiles.length > 0) {
      e.preventDefault();
      void handleFilesSelected(pastedFiles);
    }
  };

  const handleTextareaInput = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    const el = e.target;
    el.style.height = "auto";
    el.style.height = `${Math.min(180, el.scrollHeight)}px`;
  };

  const handleDragEnter = (e: React.DragEvent) => {
    e.preventDefault();
    dragDepthRef.current += 1;
    if (e.dataTransfer.types.includes("Files")) setDraggingOver(true);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDraggingOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    dragDepthRef.current = 0;
    setDraggingOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      void handleFilesSelected(e.dataTransfer.files);
    }
  };

  const quickSuggestions = [
    {
      icon: FolderPlus,
      label: workspaceFolderName
        ? `盘点当前工作区 ${workspaceFolderName} 的目录结构与核心模块`
        : "选择本地文件夹，像 Codex 一样浏览并分析项目",
      action: () =>
        workspaceFolderName
          ? void sendMessage("请先盘点当前绑定工作区的目录结构与核心模块，给出项目概览。")
          : void pickAndBindCurrentWorkspace(),
    },
    {
      icon: Paperclip,
      label: "上传代码或文档，让我帮你分析要点",
      action: () => fileInputRef.current?.click(),
    },
    {
      icon: Clock3,
      label: "每天早上 9 点帮我巡检昨日进度并提醒我",
      action: () => void sendMessage("每天早上 9 点帮我巡检昨日进度并提醒我"),
    },
    {
      icon: Brain,
      label: "列出你目前记得的关于我的长期偏好",
      action: () => void sendMessage("列出你目前记得的关于我的长期偏好和重要事实。"),
    },
  ];

  const auditPillars = [
    { icon: ScanEye, label: "全链路行为可审计" },
    { icon: Brain, label: "记忆来源可核验" },
    { icon: ShieldCheck, label: "高风险动作必确认" },
  ];

  return (
    <main
      className="flex-1 min-w-0 h-full flex flex-col relative"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <input
        ref={fileInputRef}
        type="file"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            void handleFilesSelected(e.target.files);
          }
          e.target.value = "";
        }}
      />

      {/* 极简透明顶栏：左侧收起按钮与标题，右侧醒目「透明审计」胶囊 + 主题切换 */}
      <header className="shrink-0 h-12 px-2 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={toggleSidebar}
            className="w-8 h-8 rounded-full liquid-pill flex items-center justify-center text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            title={sidebarOpen ? "收起对话列表" : "展开对话列表"}
          >
            <PanelLeft className="w-4 h-4" />
          </button>

          {displayMessages.length > 0 && (
            <h1 className="m-0 text-[14px] font-semibold tracking-tight text-[var(--text-secondary)] truncate">
              {currentSession?.title || "新对话"}
            </h1>
          )}

          {workspaceFolderName ? (
            <button
              type="button"
              onClick={openWorkspaceFiles}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-primary)] hover:bg-[var(--accent-soft)] transition-colors cursor-pointer max-w-[240px]"
              title={`已挂载本地工作区：${currentSession?.workspace_path}（点击浏览工作区文件）`}
            >
              <FolderOpen className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate font-mono text-[11.5px]">{workspaceFolderName}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void pickAndBindCurrentWorkspace()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full liquid-pill text-[11.5px] font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--accent-soft)] transition-colors cursor-pointer shrink-0"
              title="为当前对话挂载一个本地文件夹，让 Lucid 直接阅读和检索其中的项目文件"
            >
              <FolderPlus className="w-3.5 h-3.5 shrink-0" />
              <span>打开本地目录</span>
            </button>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {/* 当前模型多方案快捷切换胶囊 */}
          <div ref={modelMenuRef} className="relative">
            <button
              type="button"
              onClick={() => setModelMenuOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[11.5px] font-medium text-[var(--text-primary)] hover:bg-[var(--accent-soft)] transition-colors cursor-pointer max-w-[200px]"
              title={
                llmConfig
                  ? `当前模型：${llmConfig.active_profile_name} (${llmConfig.active_model}) · 点击切换方案`
                  : "配置大模型 API Key 与请求端点"
              }
            >
              <Sparkles className="w-3.5 h-3.5 shrink-0 opacity-80" />
              <span className="font-mono truncate">
                {llmConfig?.active_model || "配置模型"}
              </span>
              <ChevronDown
                className={`w-3 h-3 shrink-0 opacity-65 transition-transform ${
                  modelMenuOpen ? "rotate-180" : ""
                }`}
              />
            </button>

            <AnimatePresence>
              {modelMenuOpen && (
                <motion.div
                  initial={{ opacity: 0, y: 6, scale: 0.97 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: 4, scale: 0.97 }}
                  transition={{ duration: 0.14 }}
                  className="absolute right-0 mt-2 w-[272px] rounded-2xl liquid-glass-strong border border-[var(--divider)] p-2 shadow-xl z-40 space-y-1"
                >
                  <div className="px-2.5 py-1 flex items-center justify-between text-[10.5px] font-semibold text-[var(--text-tertiary)]">
                    <span>切换主对话模型（热生效）</span>
                    <span>{llmConfig?.profiles.length ?? 0} 套</span>
                  </div>

                  <div className="max-h-[240px] overflow-y-auto space-y-0.5">
                    {(llmConfig?.profiles ?? []).map((p) => (
                      <button
                        key={p.profile_id}
                        type="button"
                        onClick={() => {
                          setModelMenuOpen(false);
                          if (!p.is_active) {
                            void switchActiveLlmProfile(p.profile_id);
                          }
                        }}
                        className={`w-full text-left px-2.5 py-2 rounded-xl flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                          p.is_active
                            ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                            : "hover:bg-[var(--accent-soft)] text-[var(--text-primary)]"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="text-[12px] font-semibold truncate">{p.name}</div>
                          <div
                            className={`font-mono text-[10.5px] truncate ${
                              p.is_active ? "opacity-80" : "text-[var(--text-tertiary)]"
                            }`}
                          >
                            {p.model}
                          </div>
                        </div>
                        {p.is_active && <Check className="w-3.5 h-3.5 shrink-0" />}
                      </button>
                    ))}
                  </div>

                  <div className="pt-1 border-t border-[var(--divider)]">
                    <button
                      type="button"
                      onClick={() => {
                        setModelMenuOpen(false);
                        openSettings("models");
                      }}
                      className="w-full px-2.5 py-2 rounded-xl text-[12px] font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--accent-soft)] flex items-center gap-2 transition-colors cursor-pointer"
                    >
                      <SlidersHorizontal className="w-3.5 h-3.5" />
                      <span>管理 API Key 与请求端点…</span>
                    </button>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* 待确认高风险操作提醒 */}
          {pendingApprovals.length > 0 && (
            <button
              type="button"
              onClick={() => openSettings("approvals")}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-amber-500/14 border border-amber-500/35 text-amber-700 dark:text-amber-300 text-[12px] font-semibold hover:bg-amber-500/20 transition-colors cursor-pointer"
            >
              <ShieldAlert className="w-3.5 h-3.5" />
              <span>{pendingApprovals.length} 项待确认</span>
            </button>
          )}

          {/* 标志性「透明审计」玻璃胶囊入口（常驻可见，一键展开完整审计台） */}
          <button
            type="button"
            onClick={toggleInspector}
            className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-[12px] font-semibold transition-colors duration-150 cursor-pointer ${
              inspectorOpen
                ? "bg-[var(--accent)] text-[var(--accent-fg)] shadow-sm"
                : "liquid-pill text-[var(--text-primary)] hover:bg-[var(--accent-soft)]"
            }`}
            title={inspectorOpen ? "收起透明审计台" : "打开透明审计台（查看行为轨迹、协作图与证据）"}
          >
            <span
              className={`inline-flex items-center justify-center ${
                isStreaming ? "audit-live-ring rounded-full" : ""
              }`}
            >
              <ScanEye className="w-3.5 h-3.5" />
            </span>
            <span>透明审计</span>
            {events.length > 0 && (
              <span
                className={`font-mono text-[10.5px] px-1.5 py-0.2 rounded-full ${
                  inspectorOpen
                    ? "bg-white/20 dark:bg-black/20"
                    : "bg-[var(--accent-soft)] text-[var(--text-secondary)]"
                }`}
              >
                {events.length}
              </span>
            )}
          </button>

          {/* 瓷白浅色 / 曜石纯黑一键切换 */}
          <button
            type="button"
            onClick={toggleTheme}
            className="w-8 h-8 rounded-full liquid-pill flex items-center justify-center text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors cursor-pointer"
            title={theme === "light" ? "切换至曜石黑极简模式" : "切换至瓷白极简模式"}
          >
            {theme === "light" ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* 居中聚焦主对话画布 */}
      <div
        ref={scrollRef}
        onScroll={updateScrollBottomVisibility}
        className="flex-1 overflow-y-auto px-4 pb-8"
      >
        <div className="max-w-[760px] mx-auto space-y-6 pt-4">
          {/* 黑白极简空状态欢迎页（突出透明审计主题） */}
          {displayMessages.length === 0 && !isStreaming && (
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35 }}
              className="pt-14 pb-8 space-y-8 text-center"
            >
              <div className="space-y-4">
                <div className="flex justify-center">
                  <NomiAvatar size={68} mood="idle" interactive trackCursor />
                </div>
                <div className="space-y-1.5">
                  <h2 className="m-0 text-[28px] font-bold tracking-tight text-[var(--text-primary)]">
                    Lucid
                  </h2>
                  <p className="m-0 text-[14px] text-[var(--text-secondary)] max-w-md mx-auto">
                    明晰、透明、全链路可审计的本地 AI 管家
                  </p>
                </div>

                {/* 三枚克制黑白透明审计徽章 */}
                <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                  {auditPillars.map((p) => {
                    const Icon = p.icon;
                    return (
                      <span
                        key={p.label}
                        className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[var(--accent-soft)] border border-[var(--divider)] text-[11.5px] font-medium text-[var(--text-secondary)]"
                      >
                        <Icon className="w-3 h-3 text-[var(--text-primary)]" />
                        <span>{p.label}</span>
                      </span>
                    );
                  })}
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-center gap-2.5 max-w-2xl mx-auto">
                {quickSuggestions.map((s) => {
                  const Icon = s.icon;
                  return (
                    <button
                      key={s.label}
                      type="button"
                      onClick={s.action}
                      className="inline-flex items-center gap-2 px-4 py-2.5 rounded-full liquid-pill text-[13px] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:liquid-glass-strong hover:-translate-y-0.5 transition-all cursor-pointer"
                    >
                      <Icon className="w-3.5 h-3.5 text-[var(--text-primary)] opacity-75 shrink-0" />
                      <span>{s.label}</span>
                    </button>
                  );
                })}
              </div>
            </motion.div>
          )}

          {/* 历史对话消息流 */}
          {(() => {
            const shownAuditRuns = new Set<string>();
            const shownApprovalRuns = new Set<string>();
            return displayMessages.map((msg, idx) => {
            if (msg.role === "human") {
              const parsed = parseMessageWithAttachments(msg.content);
              return (
                <motion.div
                  key={`h_${idx}`}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.2 }}
                  className="flex flex-col items-end gap-2"
                >
                  {parsed.attachments.length > 0 && (
                    <div className="flex flex-wrap justify-end gap-2 max-w-[85%]">
                      {parsed.attachments.map((att, aIdx) =>
                        att.kind === "image" && att.downloadUrl ? (
                          <a
                            key={aIdx}
                            href={resolveBackendUrl(att.downloadUrl)}
                            target="_blank"
                            rel="noreferrer"
                            className="block rounded-2xl overflow-hidden liquid-glass p-1 hover:scale-[1.02] transition-transform"
                            title={att.filename}
                          >
                            <img
                              src={resolveBackendUrl(att.downloadUrl)}
                              alt={att.filename}
                              className="max-h-40 max-w-[220px] rounded-xl object-cover block"
                            />
                          </a>
                        ) : (
                          <button
                            key={aIdx}
                            type="button"
                            onClick={() => {
                              if (att.artifactId) {
                                inspectArtifact(att.artifactId);
                              } else if (att.downloadUrl && att.downloadUrl.startsWith("/api/files/")) {
                                window.open(
                                  resolveBackendUrl(att.downloadUrl),
                                  "_blank",
                                  "noopener,noreferrer"
                                );
                              }
                            }}
                            className="inline-flex items-center gap-2 px-3 py-2 rounded-2xl liquid-glass text-[12.5px] text-[var(--text-primary)] hover:liquid-glass-strong transition-all cursor-pointer"
                            title={
                              att.artifactId
                                ? "点击在透明审计台查看完整文件内容"
                                : `下载 ${att.filename}`
                            }
                          >
                            {att.kind === "text" ? (
                              <FileCode2 className="w-4 h-4 text-[var(--text-primary)] shrink-0" />
                            ) : (
                              <FileText className="w-4 h-4 text-[var(--text-primary)] shrink-0" />
                            )}
                            <span className="font-medium truncate max-w-[200px]">
                              {att.filename}
                            </span>
                            <span className="text-[11px] font-mono text-[var(--text-tertiary)] shrink-0">
                              {att.lines
                                ? `${att.lines} 行`
                                : formatFileSize(att.sizeBytes)}
                            </span>
                          </button>
                        )
                      )}
                    </div>
                  )}

                  {parsed.text && (
                    <div
                      className="max-w-[80%] px-4 py-2.5 rounded-[22px] rounded-br-[8px] text-[14.5px] leading-relaxed shadow-sm whitespace-pre-wrap break-words"
                      style={{
                        background: "var(--bubble-user-bg)",
                        color: "var(--bubble-user-text)",
                      }}
                    >
                      {parsed.text}
                    </div>
                  )}
                </motion.div>
              );
            }

            const runEvents = msg.run_id ? eventsByRun.get(msg.run_id) ?? [] : [];
            const showAuditBar = Boolean(
              msg.run_id && runEvents.length > 0 && !shownAuditRuns.has(msg.run_id)
            );
            if (showAuditBar && msg.run_id) shownAuditRuns.add(msg.run_id);

            const runApprovals =
              msg.run_id && !shownApprovalRuns.has(msg.run_id)
                ? approvalsByRun.get(msg.run_id) ?? []
                : [];
            if (runApprovals.length > 0 && msg.run_id) shownApprovalRuns.add(msg.run_id);

            const hasDag = Boolean(msg.run_id && dagRunIds.has(msg.run_id));

            return (
              <motion.div
                key={`a_${idx}_${msg.run_id ?? ""}`}
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.24 }}
                className="space-y-2.5 px-1"
              >
                {showAuditBar && (
                  <ThinkingCapsule
                    events={runEvents}
                    isLive={false}
                    runId={msg.run_id}
                    hasDag={hasDag}
                    onInspectDetails={(rid, tab) => inspectRun(rid, tab)}
                  />
                )}

                <div className="pl-0.5">
                  <MarkdownContent
                    content={msg.content}
                    onArtifactClick={inspectArtifact}
                  />
                </div>

                {runApprovals.map((ap) => (
                  <InlineApprovalCard
                    key={ap.approval_id}
                    approval={ap}
                    onResolved={(res) => {
                      pushToast(
                        "success",
                        res.executed ? "已按你的确认执行完成" : "已取消该操作"
                      );
                      void refreshSessionData();
                    }}
                  />
                ))}
              </motion.div>
            );
          });
          })()}

          {orphanPendingApprovals.map((ap) => (
            <InlineApprovalCard
              key={ap.approval_id}
              approval={ap}
              onResolved={(res) => {
                pushToast(
                  "success",
                  res.executed ? "已确认并恢复执行" : "已取消该操作"
                );
                void refreshSessionData();
              }}
            />
          ))}

          {/* 实时思考与流式输出 */}
          {isStreaming && (
            <div className="space-y-2.5 px-1">
              <ThinkingCapsule
                events={streamingEvents}
                isLive={true}
                hasStreamingText={Boolean(streamingText)}
                startedAt={streamingStartedAt}
                runId={streamingRunId}
                hasDag={streamingEvents.some((e) => e.event_type === "dag_plan_created")}
                onInspectDetails={(rid, tab) => inspectRun(rid, tab)}
              />

              {streamingSteerNotes.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {streamingSteerNotes.map((n) => (
                    <span
                      key={n.note_id}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[var(--accent-soft)] border border-[var(--divider)] text-[11.5px] text-[var(--text-primary)]"
                    >
                      <CornerDownRight className="w-3 h-3 shrink-0 opacity-75" />
                      <span>已追加引导：{n.content}</span>
                    </span>
                  ))}
                </div>
              )}

              {streamingText && (
                <div className="pl-0.5">
                  <MarkdownContent
                    content={streamingText}
                    onArtifactClick={inspectArtifact}
                    streaming={true}
                  />
                </div>
              )}
            </div>
          )}

          {/* 中断 / 停止 / 失败任务断点续跑提示卡 */}
          {!isStreaming && interruptedRun && (
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              className="rounded-[24px] liquid-glass-strong p-4 flex items-center justify-between gap-3 flex-wrap border border-[var(--divider)]"
            >
              <div className="space-y-1 min-w-0 flex-1">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-[13.5px] font-semibold text-[var(--text-primary)]">
                    {interruptedRun.status === "paused_interrupted"
                      ? "检测到上次服务重启中断的后台任务"
                      : interruptedRun.status === "cancelled"
                      ? "上次任务已手动停止"
                      : "上次任务执行中断"}
                  </span>
                  {interruptedRun.dag_run_id && (
                    <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-[var(--accent-soft)] text-[var(--text-primary)]">
                      已保留协作断点 · 自动跳过已完成节点
                    </span>
                  )}
                </div>
                <div className="text-[12px] text-[var(--text-secondary)] truncate">
                  {interruptedRun.error_message || interruptedRun.progress_summary || interruptedRun.prompt}
                </div>
              </div>
              <button
                type="button"
                onClick={() => void resumeInterruptedRun(interruptedRun.run_id)}
                className="shrink-0 inline-flex items-center gap-1.5 px-4 py-2 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12.5px] font-semibold hover:opacity-85 active:scale-95 transition-all cursor-pointer shadow-sm"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>从断点继续</span>
              </button>
            </motion.div>
          )}
        </div>
      </div>

      {/* 底部悬浮黑白液态玻璃输入框 + 浮动「一键回到底部」按钮 */}
      <div className="shrink-0 px-4 pb-3 pt-1 relative">
        <AnimatePresence>
          {showScrollBottom && (
            <motion.div
              initial={{ opacity: 0, y: 10, scale: 0.92 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 8, scale: 0.92 }}
              transition={{ type: "spring", stiffness: 420, damping: 30 }}
              className="pointer-events-none absolute -top-11 left-0 right-0 flex justify-center z-20"
            >
              <button
                type="button"
                onClick={() => scrollToBottom("smooth")}
                className="pointer-events-auto inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full liquid-glass-strong text-[12px] font-semibold text-[var(--text-primary)] hover:bg-[var(--accent)] hover:text-[var(--accent-fg)] active:scale-95 transition-colors duration-150 cursor-pointer"
                title="回到底部最新内容"
              >
                {isStreaming && (
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                )}
                <span>{isStreaming ? "查看最新输出" : "回到底部"}</span>
                <ArrowDown className="w-3.5 h-3.5" />
              </button>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="max-w-[760px] mx-auto">
          <div
            className={`liquid-glass-strong rounded-[28px] px-3.5 py-2.5 transition-all ${
              isStreaming ? "composer-streaming-aura" : ""
            }`}
          >
            <AnimatePresence initial={false}>
              {attachments.length > 0 && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: "auto", opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  className="overflow-hidden"
                >
                  <div className="flex flex-wrap gap-2 pb-2.5 mb-1.5 border-b border-[var(--divider)]">
                    {attachments.map((att) => (
                      <div
                        key={att.localId}
                        className={`inline-flex items-center gap-2 pl-2 pr-2.5 py-1.5 rounded-2xl text-[12px] border ${
                          att.status === "error"
                            ? "bg-rose-500/10 border-rose-500/30 text-rose-600 dark:text-rose-300"
                            : "bg-[var(--accent-soft)] border-[var(--divider)] text-[var(--text-primary)]"
                        }`}
                      >
                        {att.previewUrl ? (
                          <img
                            src={att.previewUrl}
                            alt={att.file.name}
                            className="w-7 h-7 rounded-lg object-cover shrink-0"
                          />
                        ) : att.status === "uploading" ? (
                          <Loader2 className="w-4 h-4 text-[var(--text-primary)] animate-spin shrink-0" />
                        ) : att.file.type.startsWith("image/") ? (
                          <ImageIcon className="w-4 h-4 text-[var(--text-primary)] shrink-0" />
                        ) : (
                          <FileCode2 className="w-4 h-4 text-[var(--text-primary)] shrink-0" />
                        )}

                        <div className="min-w-0 max-w-[160px]">
                          <div className="font-medium truncate leading-tight">
                            {att.file.name}
                          </div>
                          <div className="text-[10.5px] font-mono text-[var(--text-tertiary)] leading-tight">
                            {att.status === "uploading"
                              ? "上传中…"
                              : att.status === "error"
                              ? "上传失败"
                              : att.uploaded?.line_count
                              ? `${att.uploaded.line_count} 行 · ${formatFileSize(att.file.size)}`
                              : formatFileSize(att.file.size)}
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={() => removeAttachment(att.localId)}
                          className="p-0.5 rounded-full text-[var(--text-tertiary)] hover:text-[var(--text-primary)] hover:bg-black/5 dark:hover:bg-white/10 cursor-pointer"
                          title="移除附件"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            <div className="flex items-end gap-2">
              <button
                type="button"
                disabled={isStreaming}
                onClick={() => fileInputRef.current?.click()}
                className="w-9 h-9 rounded-full flex items-center justify-center shrink-0 text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--accent-soft)] active:scale-95 transition-all disabled:opacity-40 cursor-pointer"
                title="上传文件（支持代码、文档、日志、图片，或直接拖入/粘贴）"
              >
                <Paperclip className="w-[18px] h-[18px]" />
              </button>

              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={handleTextareaInput}
                onKeyDown={handleKeyDown}
                onPaste={handlePaste}
                placeholder={
                  isStreaming
                    ? "后台任务运行中（切对话/刷新不断线）· 输入补充要求回车可中途引导…"
                    : "给 Lucid 发消息，或拖入 / 粘贴文件…"
                }
                className="flex-1 bg-transparent border-0 resize-none py-1.5 text-[14.5px] leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-tertiary)] focus:outline-none max-h-[180px]"
              />

              {isStreaming ? (
                <div className="flex items-center gap-1.5 shrink-0">
                  {input.trim() && (
                    <button
                      type="button"
                      onClick={handleSubmit}
                      className="inline-flex items-center gap-1 px-3 h-9 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 active:scale-95 transition-all cursor-pointer shadow-sm"
                      title="在不中断任务的前提下追加补充/纠偏要求"
                    >
                      <CornerDownRight className="w-3.5 h-3.5" />
                      <span>追加引导</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void cancelCurrentRun()}
                    className="w-9 h-9 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] flex items-center justify-center shrink-0 hover:opacity-85 active:scale-95 transition-all cursor-pointer shadow-sm"
                    title="停止后台运行任务"
                  >
                    <Square className="w-3.5 h-3.5 fill-current" />
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={!canSend}
                  onClick={handleSubmit}
                  className="w-9 h-9 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] flex items-center justify-center shrink-0 hover:opacity-85 active:scale-95 transition-all disabled:opacity-25 disabled:cursor-not-allowed cursor-pointer shadow-sm"
                  title="发送"
                >
                  <ArrowUp className="w-4.5 h-4.5" />
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* 全工作区拖拽上传黑白磨砂浮层 */}
      <AnimatePresence>
        {draggingOver && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="absolute inset-2 z-40 rounded-[32px] liquid-glass-strong border-2 border-dashed border-[var(--text-primary)]/45 flex flex-col items-center justify-center gap-3 pointer-events-none"
          >
            <div className="w-14 h-14 rounded-3xl bg-[var(--accent)] text-[var(--accent-fg)] flex items-center justify-center shadow-md">
              <UploadCloud className="w-7 h-7" />
            </div>
            <div className="text-[16px] font-bold text-[var(--text-primary)]">
              松手即可添加附件
            </div>
            <div className="text-[13px] text-[var(--text-secondary)]">
              支持代码、Markdown、文本、日志与图片，AI 将自动分析并归档为可审计证据
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </main>
  );
};
