/** Lucid 极简对话中心全局状态管理（Zustand） */

import { create } from "zustand";
import { lucidApi, streamChatOverWebSocket } from "../api/client";
import type {
  ApprovalItem,
  ChatMessageDTO,
  DAGRunRecord,
  HealthData,
  LucidEvent,
  SessionInfo,
  UploadedFileDTO,
} from "../types/lucid";

export type ThemeMode = "light" | "dark";
export type InspectorTab = "timeline" | "dag" | "memory" | "artifact";
export type SettingsTab = "memory" | "tasks" | "tools" | "approvals";
export type MemorySubTab = "profile" | "facts" | "conflicts" | "episodes" | "artifacts";

export interface ToastItem {
  id: string;
  tone: "info" | "success" | "warning" | "error";
  message: string;
}

/** 序列化带附件的用户消息（确保 AI 读取到路径/摘录，同时前端可无损还原为精致附件胶囊） */
export function composeMessageWithAttachments(
  userText: string,
  attachments: UploadedFileDTO[]
): string {
  if (!attachments.length) return userText;
  const headerLines = attachments.map((f) => {
    const metaParts = [
      `name=${encodeURIComponent(f.filename)}`,
      `path=${encodeURIComponent(f.relative_path)}`,
      `url=${encodeURIComponent(f.download_url)}`,
      `size=${f.size_bytes}`,
      `type=${f.is_image ? "image" : f.is_text ? "text" : "binary"}`,
    ];
    if (f.artifact_id) metaParts.push(`artifact=${encodeURIComponent(f.artifact_id)}`);
    if (f.line_count != null) metaParts.push(`lines=${f.line_count}`);
    return `<!--LUCID_FILE:${metaParts.join("&")}-->`;
  });

  const aiContextBlocks = attachments.map((f) => {
    const base = `[已上传文件: ${f.filename} | 工作区路径: ${f.relative_path}${
      f.artifact_id ? ` | 引用ID: ${f.artifact_id}` : ""
    }${f.line_count != null ? ` | ${f.line_count}行` : ""}]`;
    if (f.is_text && f.inline_excerpt) {
      return `${base}\n\`\`\`\n${f.inline_excerpt}\n\`\`\``;
    }
    return base;
  });

  const body = userText.trim() || `分析附件 ${attachments[0]?.filename ?? ""}`.trim();
  return `${body}\n\n${headerLines.join("\n")}\n<!--LUCID_ATTACH_CTX_START-->\n${aiContextBlocks.join(
    "\n\n"
  )}\n<!--LUCID_ATTACH_CTX_END-->`;
}

export interface ParsedAttachmentMeta {
  filename: string;
  relativePath: string;
  downloadUrl: string;
  sizeBytes: number;
  kind: "image" | "text" | "binary";
  artifactId?: string;
  lines?: number;
}

/** 从历史用户消息中提取结构化附件元信息与干净的用户原话 */
export function parseMessageWithAttachments(raw: string): {
  text: string;
  attachments: ParsedAttachmentMeta[];
} {
  const attachments: ParsedAttachmentMeta[] = [];
  const fileTagRegex = /<!--LUCID_FILE:([^>]+)-->\n?/g;
  let match: RegExpExecArray | null;
  while ((match = fileTagRegex.exec(raw)) !== null) {
    const params = new URLSearchParams(match[1]);
    const filename = params.get("name") || "附件";
    attachments.push({
      filename,
      relativePath: params.get("path") || "",
      downloadUrl: params.get("url") || "",
      sizeBytes: Number(params.get("size") || 0),
      kind: (params.get("type") as "image" | "text" | "binary") || "binary",
      artifactId: params.get("artifact") || undefined,
      lines: params.get("lines") ? Number(params.get("lines")) : undefined,
    });
  }

  let cleaned = raw.replace(/<!--LUCID_FILE:[^>]+-->\n?/g, "");
  cleaned = cleaned.replace(
    /\n*<!--LUCID_ATTACH_CTX_START-->[\s\S]*?<!--LUCID_ATTACH_CTX_END-->/g,
    ""
  );
  return { text: cleaned.trim(), attachments };
}

interface LucidState {
  // Theme & clean layout
  theme: ThemeMode;
  sidebarOpen: boolean;
  inspectorOpen: boolean;
  inspectorTab: InspectorTab;
  settingsOpen: boolean;
  settingsTab: SettingsTab;
  memorySubTab: MemorySubTab;
  memorySearchHint: string;

  // Health & badges
  health: HealthData | null;
  pendingApprovals: ApprovalItem[];
  pendingConflictsCount: number;

  // Unified sessions & active chat
  sessions: SessionInfo[];
  loadingSessions: boolean;
  currentSessionId: string | null;
  messages: ChatMessageDTO[];
  events: LucidEvent[];
  dags: DAGRunRecord[];
  sessionApprovals: ApprovalItem[];
  loadingSessionData: boolean;

  // On-demand inspector selections
  selectedRunId: string | null;
  selectedDagRunId: string | null;
  selectedArtifactId: string | null;
  selectedNodeFilter: string | null;

  // Streaming state (backend always uses smart `auto` orchestration)
  isStreaming: boolean;
  streamingText: string;
  streamingRunId: string | null;
  streamingEvents: LucidEvent[];
  streamingStartedAt: number | null;
  abortStreamFn: (() => void) | null;

  // Notifications
  toasts: ToastItem[];

  // Actions
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  toggleSidebar: () => void;
  setInspectorOpen: (open: boolean) => void;
  toggleInspector: () => void;
  setInspectorTab: (tab: InspectorTab) => void;
  openSettings: (tab?: SettingsTab, memorySubTab?: MemorySubTab, searchHint?: string) => void;
  closeSettings: () => void;
  setSettingsTab: (tab: SettingsTab) => void;
  setMemorySubTab: (tab: MemorySubTab) => void;
  setMemorySearchHint: (hint: string) => void;

  initApp: () => Promise<void>;
  refreshGlobalBadges: () => Promise<void>;
  loadSessions: () => Promise<SessionInfo[]>;
  selectSession: (sessionId: string) => Promise<void>;
  createSession: (title?: string) => Promise<SessionInfo | null>;
  deleteSession: (sessionId: string) => Promise<void>;
  refreshSessionData: (sessionId?: string) => Promise<void>;

  sendMessage: (content: string, attachments?: UploadedFileDTO[]) => Promise<void>;
  abortStreaming: () => void;

  inspectRun: (runId: string, preferredTab?: InspectorTab) => void;
  inspectArtifact: (artifactId: string) => void;
  setSelectedDagRunId: (dagRunId: string | null) => void;
  setSelectedNodeFilter: (nodeId: string | null) => void;

  pushToast: (tone: ToastItem["tone"], message: string) => void;
  dismissToast: (id: string) => void;
}

const THEME_STORAGE_KEY = "lucid_theme_preference";

function readInitialTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "dark" || saved === "light") return saved;
  } catch {
    // ignore
  }
  return "light";
}

function applyThemeToDom(theme: ThemeMode): void {
  document.documentElement.dataset.theme = theme;
  if (theme === "dark") {
    document.documentElement.classList.add("dark");
  } else {
    document.documentElement.classList.remove("dark");
  }
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // ignore
  }
}

let dagRefreshTimer: number | null = null;

export const useLucidStore = create<LucidState>((set, get) => {
  const initialTheme = readInitialTheme();
  applyThemeToDom(initialTheme);

  return {
    theme: initialTheme,
    sidebarOpen: true,
    inspectorOpen: false, // Codex 极简理念：右侧透明详情默认完全收起，按需滑出
    inspectorTab: "timeline",
    settingsOpen: false,
    settingsTab: "memory",
    memorySubTab: "profile",
    memorySearchHint: "",

    health: null,
    pendingApprovals: [],
    pendingConflictsCount: 0,

    sessions: [],
    loadingSessions: false,
    currentSessionId: null,
    messages: [],
    events: [],
    dags: [],
    sessionApprovals: [],
    loadingSessionData: false,

    selectedRunId: null,
    selectedDagRunId: null,
    selectedArtifactId: null,
    selectedNodeFilter: null,

    isStreaming: false,
    streamingText: "",
    streamingRunId: null,
    streamingEvents: [],
    streamingStartedAt: null,
    abortStreamFn: null,

    toasts: [],

    setTheme: (theme) => {
      applyThemeToDom(theme);
      set({ theme });
    },

    toggleTheme: () => {
      const next: ThemeMode = get().theme === "light" ? "dark" : "light";
      applyThemeToDom(next);
      set({ theme: next });
    },

    toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),
    setInspectorOpen: (open) => set({ inspectorOpen: open }),
    toggleInspector: () => set((s) => ({ inspectorOpen: !s.inspectorOpen })),
    setInspectorTab: (tab) => set({ inspectorTab: tab }),

    openSettings: (tab = "memory", memorySubTab, searchHint) =>
      set((s) => ({
        settingsOpen: true,
        settingsTab: tab,
        memorySubTab: memorySubTab ?? s.memorySubTab,
        memorySearchHint: searchHint ?? s.memorySearchHint,
      })),

    closeSettings: () => set({ settingsOpen: false }),
    setSettingsTab: (tab) => set({ settingsTab: tab }),
    setMemorySubTab: (tab) => set({ memorySubTab: tab }),
    setMemorySearchHint: (hint) => set({ memorySearchHint: hint }),

    pushToast: (tone, message) => {
      const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
      set((s) => ({ toasts: [...s.toasts.slice(-3), { id, tone, message }] }));
      window.setTimeout(() => {
        get().dismissToast(id);
      }, 3800);
    },

    dismissToast: (id) =>
      set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),

    initApp: async () => {
      try {
        const [health, sessions, pendingApprovals, conflicts] = await Promise.all([
          lucidApi.getHealth().catch(() => null),
          lucidApi.listSessions().catch(() => []),
          lucidApi.listApprovals({ status: "pending" }).catch(() => []),
          lucidApi.listConflicts().catch(() => []),
        ]);

        set({
          health,
          sessions,
          pendingApprovals,
          pendingConflictsCount: conflicts.length,
        });

        if (sessions.length > 0) {
          await get().selectSession(sessions[0].session_id);
        } else {
          await get().createSession("新对话");
        }
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "初始化连接失败");
      }
    },

    refreshGlobalBadges: async () => {
      const [health, pendingApprovals, conflicts] = await Promise.all([
        lucidApi.getHealth().catch(() => get().health),
        lucidApi.listApprovals({ status: "pending" }).catch(() => get().pendingApprovals),
        lucidApi.listConflicts().catch(() => null),
      ]);
      set((s) => ({
        health,
        pendingApprovals,
        pendingConflictsCount: conflicts ? conflicts.length : s.pendingConflictsCount,
      }));
    },

    loadSessions: async () => {
      set({ loadingSessions: true });
      try {
        const sessions = await lucidApi.listSessions();
        set({ sessions, loadingSessions: false });
        return sessions;
      } catch (err) {
        set({ loadingSessions: false });
        get().pushToast("error", err instanceof Error ? err.message : "加载对话列表失败");
        return [];
      }
    },

    selectSession: async (sessionId) => {
      if (get().isStreaming) {
        get().abortStreaming();
      }
      set({
        currentSessionId: sessionId,
        settingsOpen: false,
        selectedNodeFilter: null,
        selectedArtifactId: null,
      });
      await get().refreshSessionData(sessionId);
    },

    createSession: async (title = "新对话") => {
      try {
        const created = await lucidApi.createSession(title);
        set((s) => ({
          settingsOpen: false,
          inspectorOpen: false,
          sessions: [created, ...s.sessions.filter((x) => x.session_id !== created.session_id)],
          currentSessionId: created.session_id,
          messages: [],
          events: [],
          dags: [],
          sessionApprovals: [],
          selectedRunId: null,
          selectedDagRunId: null,
          selectedArtifactId: null,
          selectedNodeFilter: null,
        }));
        return created;
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "新建对话失败");
        return null;
      }
    },

    deleteSession: async (sessionId) => {
      try {
        await lucidApi.deleteSession(sessionId);
        const remaining = get().sessions.filter((s) => s.session_id !== sessionId);
        set({ sessions: remaining });
        if (get().currentSessionId === sessionId) {
          if (remaining.length > 0) {
            await get().selectSession(remaining[0].session_id);
          } else {
            await get().createSession("新对话");
          }
        }
        get().pushToast("success", "对话已删除");
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "删除对话失败");
      }
    },

    refreshSessionData: async (sessionIdArg) => {
      const sessionId = sessionIdArg ?? get().currentSessionId;
      if (!sessionId) return;
      set({ loadingSessionData: true });
      try {
        const [messages, events, dags, sessionApprovals, pendingApprovals, conflicts] =
          await Promise.all([
            lucidApi.getMessages(sessionId),
            lucidApi.getSessionEvents(sessionId, 500),
            lucidApi.listDags(sessionId).catch(() => []),
            lucidApi.listApprovals({ session_id: sessionId }).catch(() => []),
            lucidApi.listApprovals({ status: "pending" }).catch(() => []),
            lucidApi.listConflicts().catch(() => []),
          ]);

        if (get().currentSessionId !== sessionId) return;

        let latestRunId = get().selectedRunId;
        const runIdsInEvents = new Set(events.map((e) => e.run_id));
        if (!latestRunId || !runIdsInEvents.has(latestRunId)) {
          latestRunId = events.length > 0 ? events[events.length - 1].run_id : null;
        }
        let latestDagId = get().selectedDagRunId;
        const dagIds = new Set(dags.map((d) => d.dag_run_id));
        if (!latestDagId || !dagIds.has(latestDagId)) {
          latestDagId = dags.length > 0 ? dags[0].dag_run_id : null;
        }

        set({
          messages,
          events,
          dags,
          sessionApprovals,
          pendingApprovals,
          pendingConflictsCount: conflicts.length,
          selectedRunId: latestRunId,
          selectedDagRunId: latestDagId,
          loadingSessionData: false,
        });
      } catch (err) {
        set({ loadingSessionData: false });
        get().pushToast("error", err instanceof Error ? err.message : "刷新会话失败");
      }
    },

    sendMessage: async (rawContent, attachments = []) => {
      const text = rawContent.trim();
      if ((!text && attachments.length === 0) || get().isStreaming) return;

      let sessionId = get().currentSessionId;
      if (!sessionId) {
        const title = text ? text.slice(0, 20) : attachments[0]?.filename || "新对话";
        const created = await get().createSession(title);
        if (!created) return;
        sessionId = created.session_id;
      }

      const payloadContent = composeMessageWithAttachments(text, attachments);
      const optimisticUserMsg: ChatMessageDTO = {
        role: "human",
        content: payloadContent,
      };

      set((s) => ({
        messages: [...s.messages, optimisticUserMsg],
        isStreaming: true,
        streamingText: "",
        streamingRunId: null,
        streamingEvents: [],
        streamingStartedAt: Date.now(),
        selectedNodeFilter: null,
      }));

      const scheduleLiveDagFetch = (sid: string, maybeDagId?: string | null) => {
        if (dagRefreshTimer) window.clearTimeout(dagRefreshTimer);
        dagRefreshTimer = window.setTimeout(() => {
          void lucidApi
            .listDags(sid)
            .then((dags) => {
              if (get().currentSessionId !== sid) return;
              const targetDagId = maybeDagId || dags[0]?.dag_run_id || get().selectedDagRunId;
              set({ dags, selectedDagRunId: targetDagId ?? null });
            })
            .catch(() => {});
        }, 180);
      };

      // 始终使用后端智能 `auto` 编排，让 AI 内部自动决定直连还是并发 DAG
      const abortFn = streamChatOverWebSocket(sessionId, payloadContent, "auto", {
        onEvent: (event) => {
          set((s) => {
            const exists = s.streamingEvents.some((e) => e.event_id === event.event_id);
            const nextStreamingEvents = exists ? s.streamingEvents : [...s.streamingEvents, event];
            const nextAllEvents = s.events.some((e) => e.event_id === event.event_id)
              ? s.events
              : [...s.events, event];
            return {
              streamingRunId: event.run_id || s.streamingRunId,
              selectedRunId: event.run_id || s.selectedRunId,
              streamingEvents: nextStreamingEvents,
              events: nextAllEvents,
            };
          });

          if (
            event.event_type === "dag_plan_created" ||
            event.event_type === "dag_node_started" ||
            event.event_type === "dag_node_completed" ||
            event.event_type === "dag_replanned"
          ) {
            const dagId = (event.payload?.dag_run_id as string | undefined) ?? null;
            scheduleLiveDagFetch(sessionId!, dagId);
          }

          if (event.event_type === "approval_required") {
            void get().refreshGlobalBadges();
          }
        },

        onToken: (delta, runId) => {
          set((s) => ({
            streamingText: s.streamingText + delta,
            streamingRunId: runId || s.streamingRunId,
            selectedRunId: runId || s.selectedRunId,
          }));
        },

        onDone: (payload) => {
          set({
            isStreaming: false,
            streamingText: "",
            streamingRunId: null,
            streamingEvents: [],
            streamingStartedAt: null,
            abortStreamFn: null,
            selectedRunId: payload.run_id || get().selectedRunId,
            selectedDagRunId: payload.dag_run_id || get().selectedDagRunId,
          });
          if (payload.pending_approvals && payload.pending_approvals.length > 0) {
            get().pushToast(
              "warning",
              `有 ${payload.pending_approvals.length} 项敏感操作等待你的确认`
            );
          }
          void get().refreshSessionData(sessionId!);
          void get().loadSessions();
        },

        onError: (message) => {
          set({
            isStreaming: false,
            streamingText: "",
            streamingRunId: null,
            streamingStartedAt: null,
            abortStreamFn: null,
          });
          get().pushToast("error", message);
          void get().refreshSessionData(sessionId!);
        },
      });

      set({ abortStreamFn: abortFn });
    },

    abortStreaming: () => {
      const fn = get().abortStreamFn;
      if (fn) fn();
      set({
        isStreaming: false,
        abortStreamFn: null,
        streamingStartedAt: null,
      });
    },

    inspectRun: (runId, preferredTab) => {
      const matchingDag = get().dags.find((d) => d.run_id === runId);
      set((s) => ({
        inspectorOpen: true,
        selectedRunId: runId,
        selectedNodeFilter: null,
        selectedArtifactId: preferredTab === "artifact" ? null : s.selectedArtifactId,
        selectedDagRunId: matchingDag ? matchingDag.dag_run_id : s.selectedDagRunId,
        inspectorTab: preferredTab ?? (matchingDag ? "dag" : "timeline"),
      }));
    },

    inspectArtifact: (artifactId) => {
      set({
        inspectorOpen: true,
        inspectorTab: "artifact",
        selectedArtifactId: artifactId,
      });
    },

    setSelectedDagRunId: (dagRunId) => set({ selectedDagRunId: dagRunId }),
    setSelectedNodeFilter: (nodeId) => set({ selectedNodeFilter: nodeId }),
  };
});
