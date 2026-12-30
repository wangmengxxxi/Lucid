/** Lucid 极简对话中心全局状态管理（Zustand · 支持多会话后台长任务并发、断线重连、插话与断点续跑） */

import { create } from "zustand";
import {
  attachRunOverWebSocket,
  lucidApi,
  streamChatOverWebSocket,
  type StreamChatCallbacks,
} from "../api/client";
import type {
  ApprovalItem,
  ChatMessageDTO,
  DAGRunRecord,
  HealthData,
  LLMConfigResponse,
  LucidEvent,
  RunRecord,
  SessionInfo,
  SteerNote,
  UploadedFileDTO,
} from "../types/lucid";
import { desktopBridge } from "../utils/desktop";

export type ThemeMode = "light" | "dark";
export type InspectorTab = "timeline" | "files" | "dag" | "memory" | "artifact";
export type SettingsTab = "models" | "memory" | "tasks" | "tools" | "approvals";
export type MemorySubTab = "profile" | "facts" | "conflicts" | "episodes" | "artifacts";

export function extractFolderBasename(folderPath?: string | null): string {
  if (!folderPath) return "";
  const cleaned = folderPath.trim().replace(/[\\/]+$/, "");
  if (!cleaned) return folderPath.trim();
  const parts = cleaned.split(/[\\/]/);
  return parts[parts.length - 1] || cleaned;
}

/** 将本地工作区路径规范化为分组键（消除 Windows 大小写和尾部斜杠差异） */
export function normalizeWorkspaceKey(folderPath?: string | null): string {
  if (!folderPath) return "";
  return folderPath.trim().replace(/[\\/]+$/, "").replace(/\//g, "\\").toLowerCase();
}

/** 将 `project:<slug>_<hash>` 格式化为可读项目名 */
export function formatMemoryScopeLabel(
  scope: string,
  sessions?: Array<{ workspace_path?: string | null; memory_scope?: string }>
): string {
  if (!scope || scope === "global") return "全局记忆";
  if (sessions) {
    const matched = sessions.find((s) => s.memory_scope === scope && s.workspace_path);
    if (matched?.workspace_path) {
      return extractFolderBasename(matched.workspace_path);
    }
  }
  if (scope.startsWith("project:")) {
    const body = scope.slice("project:".length);
    const trimmed = body.replace(/_[0-9a-f]{8}$/i, "");
    return trimmed || body;
  }
  return scope;
}

export interface ToastItem {
  id: string;
  tone: "info" | "success" | "warning" | "error";
  message: string;
}

/** 序列化带附件的用户消息（用户原话置前确保会话标题干净，完整上下文供 AI 解析） */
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

const SAFE_ATTACHMENT_URL_RE =
  /^\/api\/files\/[A-Za-z0-9._\-\u4e00-\u9fff]+\/[A-Za-z0-9._\-\u4e00-\u9fff]+$/;

/** F2: 严格校验附件 URL 必须为本站安全附件端点，阻断恶意协议或外部跟踪链接注入 */
export function isSafeAttachmentUrl(rawUrl: string): boolean {
  const trimmed = rawUrl.trim();
  if (!trimmed || trimmed.includes("..")) return false;
  return SAFE_ATTACHMENT_URL_RE.test(trimmed);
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
    const rawUrl = params.get("url") || "";
    attachments.push({
      filename,
      relativePath: params.get("path") || "",
      downloadUrl: isSafeAttachmentUrl(rawUrl) ? rawUrl.trim() : "",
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

/** F3: 仅依据每个会话最新一条记录判定挂起状态，避免旧 paused_interrupted 永久覆盖已完成的新对话 */
function indexRunsBySession(runs: RunRecord[]): Record<string, RunRecord> {
  const map: Record<string, RunRecord> = {};
  const latestSeen = new Set<string>();
  for (const r of runs) {
    if (r.status === "running" || r.status === "queued") {
      map[r.session_id] = r;
      latestSeen.add(r.session_id);
      continue;
    }
    if (!latestSeen.has(r.session_id)) {
      latestSeen.add(r.session_id);
      if (r.status === "paused_interrupted") {
        map[r.session_id] = r;
      }
    }
  }
  return map;
}

interface LucidState {
  // Theme & clean layout
  theme: ThemeMode;
  sidebarOpen: boolean;
  inspectorOpen: boolean;
  inspectorWidth: number;
  inspectorTab: InspectorTab;
  settingsOpen: boolean;
  settingsTab: SettingsTab;
  memorySubTab: MemorySubTab;
  memorySearchHint: string;
  memoryScopeFilter: string;

  // Health & badges & global background runs & LLM config
  health: HealthData | null;
  llmConfig: LLMConfigResponse | null;
  pendingApprovals: ApprovalItem[];
  pendingConflictsCount: number;
  activeRunsBySession: Record<string, RunRecord>;

  // Unified sessions & active chat
  sessions: SessionInfo[];
  loadingSessions: boolean;
  currentSessionId: string | null;
  messages: ChatMessageDTO[];
  events: LucidEvent[];
  dags: DAGRunRecord[];
  sessionApprovals: ApprovalItem[];
  interruptedRun: RunRecord | null;
  loadingSessionData: boolean;

  // On-demand inspector selections
  selectedRunId: string | null;
  selectedDagRunId: string | null;
  selectedArtifactId: string | null;
  selectedNodeFilter: string | null;
  pendingComposerInsert: string | null;

  // Live streaming / attached background run state (for currentSessionId)
  isStreaming: boolean;
  streamingText: string;
  streamingRunId: string | null;
  streamingEvents: LucidEvent[];
  streamingSteerNotes: SteerNote[];
  streamingStartedAt: number | null;
  detachStreamFn: (() => void) | null;

  // Notifications
  toasts: ToastItem[];

  // Actions
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  toggleSidebar: () => void;
  setInspectorOpen: (open: boolean) => void;
  toggleInspector: () => void;
  setInspectorWidth: (width: number) => void;
  setInspectorTab: (tab: InspectorTab) => void;
  openSettings: (
    tab?: SettingsTab,
    memorySubTab?: MemorySubTab,
    searchHint?: string,
    scopeFilter?: string
  ) => void;
  closeSettings: () => void;
  setSettingsTab: (tab: SettingsTab) => void;
  setMemorySubTab: (tab: MemorySubTab) => void;
  setMemorySearchHint: (hint: string) => void;
  setMemoryScopeFilter: (scope: string) => void;

  initApp: () => Promise<void>;
  loadLlmConfig: () => Promise<LLMConfigResponse | null>;
  setLlmConfig: (cfg: LLMConfigResponse) => void;
  switchActiveLlmProfile: (profileId: string) => Promise<void>;
  refreshGlobalBadges: () => Promise<void>;
  loadSessions: () => Promise<SessionInfo[]>;
  selectSession: (sessionId: string) => Promise<void>;
  createSession: (title?: string, workspacePath?: string | null) => Promise<SessionInfo | null>;
  pickAndCreateWorkspaceSession: () => Promise<SessionInfo | null>;
  bindSessionWorkspace: (sessionId: string, workspacePath: string | null) => Promise<SessionInfo | null>;
  pickAndBindCurrentWorkspace: () => Promise<SessionInfo | null>;
  openWorkspaceFiles: () => void;
  insertIntoComposer: (text: string) => void;
  consumeComposerInsert: () => void;
  deleteSession: (sessionId: string) => Promise<void>;
  refreshSessionData: (sessionId?: string) => Promise<void>;

  sendMessage: (content: string, attachments?: UploadedFileDTO[]) => Promise<void>;
  attachToRun: (sessionId: string, runId?: string, seedRun?: RunRecord) => void;
  detachStreaming: () => void;
  cancelCurrentRun: () => Promise<void>;
  steerCurrentRun: (instruction: string) => Promise<void>;
  resumeInterruptedRun: (runId: string, note?: string) => Promise<void>;

  inspectRun: (runId: string, preferredTab?: InspectorTab) => void;
  inspectArtifact: (artifactId: string) => void;
  setSelectedDagRunId: (dagRunId: string | null) => void;
  setSelectedNodeFilter: (nodeId: string | null) => void;

  pushToast: (tone: ToastItem["tone"], message: string) => void;
  dismissToast: (id: string) => void;
}

const THEME_STORAGE_KEY = "lucid_theme_preference";
const INSPECTOR_WIDTH_STORAGE_KEY = "lucid_inspector_width";
export const INSPECTOR_MIN_WIDTH = 360;
export const INSPECTOR_MAX_WIDTH = 820;
export const INSPECTOR_DEFAULT_WIDTH = 420;

function readInitialInspectorWidth(): number {
  try {
    const raw = window.localStorage.getItem(INSPECTOR_WIDTH_STORAGE_KEY);
    const parsed = raw ? Number(raw) : NaN;
    if (!Number.isNaN(parsed) && parsed >= INSPECTOR_MIN_WIDTH && parsed <= INSPECTOR_MAX_WIDTH) {
      return Math.round(parsed);
    }
  } catch {
    // ignore
  }
  return INSPECTOR_DEFAULT_WIDTH;
}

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
let wsReconnectTimer: number | null = null;
let wsReconnectAttempts = 0;
const MAX_WS_RECONNECT_ATTEMPTS = 3;

function clearWsReconnectTimer(): void {
  if (wsReconnectTimer !== null) {
    window.clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
}

export const useLucidStore = create<LucidState>((set, get) => {
  const initialTheme = readInitialTheme();
  applyThemeToDom(initialTheme);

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

  const buildStreamCallbacks = (sessionId: string): StreamChatCallbacks => ({
    onRunStarted: (run) => {
      wsReconnectAttempts = 0;
      clearWsReconnectTimer();
      set((s) => {
        const nextMap = { ...s.activeRunsBySession, [sessionId]: run };
        if (s.currentSessionId !== sessionId) return { activeRunsBySession: nextMap };
        return {
          activeRunsBySession: nextMap,
          streamingRunId: run.run_id,
          selectedRunId: run.run_id,
          streamingSteerNotes: run.steer_notes ?? [],
          interruptedRun: null,
        };
      });
    },

    onRunSnapshot: (run, pastEvents) => {
      wsReconnectAttempts = 0;
      clearWsReconnectTimer();
      set((s) => {
        const nextMap = { ...s.activeRunsBySession, [sessionId]: run };
        if (s.currentSessionId !== sessionId) return { activeRunsBySession: nextMap };

        // 合并历史与当前事件（去重）
        const evIds = new Set(s.events.map((e) => e.event_id));
        const mergedEvents = [...s.events];
        for (const ev of pastEvents) {
          if (!evIds.has(ev.event_id)) {
            mergedEvents.push(ev);
            evIds.add(ev.event_id);
          }
        }
        const startedMs = run.started_at ? new Date(run.started_at).getTime() : Date.now();

        // 若后台任务有用户提问尚未落库到 messages，则先补一条乐观展示
        const hasPromptInMessages = s.messages.some(
          (m) => m.role === "human" && m.content === run.prompt
        );
        const nextMessages =
          !hasPromptInMessages && run.prompt
            ? [...s.messages, { role: "human" as const, content: run.prompt, run_id: run.run_id }]
            : s.messages;

        return {
          activeRunsBySession: nextMap,
          messages: nextMessages,
          isStreaming: true,
          streamingRunId: run.run_id,
          selectedRunId: run.run_id,
          selectedDagRunId: run.dag_run_id || s.selectedDagRunId,
          streamingText: run.partial_reply || "",
          streamingEvents: pastEvents,
          streamingSteerNotes: run.steer_notes ?? [],
          streamingStartedAt: Number.isNaN(startedMs) ? Date.now() : startedMs,
          events: mergedEvents,
          interruptedRun: null,
        };
      });
      if (run.dag_run_id) {
        scheduleLiveDagFetch(sessionId, run.dag_run_id);
      }
    },

    onIdle: () => {
      if (get().currentSessionId !== sessionId) return;
      set({
        isStreaming: false,
        streamingRunId: null,
        streamingText: "",
        streamingEvents: [],
        streamingSteerNotes: [],
        streamingStartedAt: null,
        detachStreamFn: null,
      });
    },

    onEvent: (event) => {
      wsReconnectAttempts = 0;
      set((s) => {
        if (s.currentSessionId !== sessionId) return s;
        const exists = s.streamingEvents.some((e) => e.event_id === event.event_id);
        const nextStreamingEvents = exists ? s.streamingEvents : [...s.streamingEvents, event];
        const nextAllEvents = s.events.some((e) => e.event_id === event.event_id)
          ? s.events
          : [...s.events, event];
        // B5: 子 Agent 事件带有 parent_run_id，绝不能用 sub_* 覆盖主运行 streamingRunId
        const rootRunId = event.parent_run_id || event.run_id;
        return {
          streamingRunId: s.streamingRunId || rootRunId,
          selectedRunId: s.streamingRunId || rootRunId || s.selectedRunId,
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
        scheduleLiveDagFetch(sessionId, dagId);
      }

      if (event.event_type === "approval_required") {
        void get().refreshGlobalBadges();
      }
    },

    onToken: (delta, runId) => {
      set((s) => {
        if (s.currentSessionId !== sessionId) return s;
        return {
          streamingText: s.streamingText + delta,
          streamingRunId: runId || s.streamingRunId,
          selectedRunId: runId || s.selectedRunId,
        };
      });
    },

    onSteer: (note) => {
      set((s) => {
        if (s.currentSessionId !== sessionId) return s;
        if (s.streamingSteerNotes.some((n) => n.note_id === note.note_id)) return s;
        return { streamingSteerNotes: [...s.streamingSteerNotes, note] };
      });
    },

    onCancelled: () => {
      set((s) => {
        const nextMap = { ...s.activeRunsBySession };
        delete nextMap[sessionId];
        if (s.currentSessionId !== sessionId) return { activeRunsBySession: nextMap };
        return {
          activeRunsBySession: nextMap,
          isStreaming: false,
          streamingText: "",
          streamingRunId: null,
          streamingEvents: [],
          streamingSteerNotes: [],
          streamingStartedAt: null,
          detachStreamFn: null,
        };
      });
      get().pushToast("info", "已停止当前后台任务，可在下方随时从断点继续");
      void get().refreshSessionData(sessionId);
      void get().refreshGlobalBadges();
    },

    onDone: (payload) => {
      set((s) => {
        const nextMap = { ...s.activeRunsBySession };
        delete nextMap[sessionId];
        if (s.currentSessionId !== sessionId) return { activeRunsBySession: nextMap };
        return {
          activeRunsBySession: nextMap,
          isStreaming: false,
          streamingText: "",
          streamingRunId: null,
          streamingEvents: [],
          streamingSteerNotes: [],
          streamingStartedAt: null,
          detachStreamFn: null,
          selectedRunId: payload.run_id || s.selectedRunId,
          selectedDagRunId: payload.dag_run_id || s.selectedDagRunId,
          interruptedRun: null,
        };
      });
      if (payload.pending_approvals && payload.pending_approvals.length > 0) {
        get().pushToast(
          "warning",
          `有 ${payload.pending_approvals.length} 项敏感操作等待你的确认`
        );
      }
      void get().refreshSessionData(sessionId);
      void get().loadSessions();
      void get().refreshGlobalBadges();
    },

    onError: (message, meta) => {
      const isTransport = Boolean(meta?.isTransportError);
      set((s) => {
        if (s.currentSessionId !== sessionId) return s;
        return {
          isStreaming: false,
          streamingText: "",
          streamingRunId: null,
          streamingSteerNotes: [],
          streamingStartedAt: null,
          detachStreamFn: null,
        };
      });

      // F1: 传输层断连改用有界指数退避重连，防止后端不可达时死循环刷屏
      if (isTransport) {
        if (wsReconnectAttempts < MAX_WS_RECONNECT_ATTEMPTS) {
          wsReconnectAttempts += 1;
          const delayMs = 1500 * 2 ** (wsReconnectAttempts - 1);
          if (wsReconnectAttempts === 1) {
            get().pushToast("warning", message);
          }
          clearWsReconnectTimer();
          wsReconnectTimer = window.setTimeout(() => {
            wsReconnectTimer = null;
            if (get().currentSessionId === sessionId) {
              void get().refreshSessionData(sessionId);
            }
          }, delayMs);
        } else {
          get().pushToast("error", "实时连接多次重连失败，请检查本地后端服务后手动刷新页面");
        }
        return;
      }

      wsReconnectAttempts = 0;
      clearWsReconnectTimer();
      get().pushToast("error", message);
      void get().refreshSessionData(sessionId);
      void get().refreshGlobalBadges();
    },
  });

  return {
    theme: initialTheme,
    sidebarOpen: true,
    inspectorOpen: false,
    inspectorWidth: readInitialInspectorWidth(),
    inspectorTab: "timeline",
    settingsOpen: false,
    settingsTab: "memory",
    memorySubTab: "profile",
    memorySearchHint: "",
    memoryScopeFilter: "all",

    health: null,
    llmConfig: null,
    pendingApprovals: [],
    pendingConflictsCount: 0,
    activeRunsBySession: {},

    sessions: [],
    loadingSessions: false,
    currentSessionId: null,
    messages: [],
    events: [],
    dags: [],
    sessionApprovals: [],
    interruptedRun: null,
    loadingSessionData: false,

    selectedRunId: null,
    selectedDagRunId: null,
    selectedArtifactId: null,
    selectedNodeFilter: null,
    pendingComposerInsert: null,

    isStreaming: false,
    streamingText: "",
    streamingRunId: null,
    streamingEvents: [],
    streamingSteerNotes: [],
    streamingStartedAt: null,
    detachStreamFn: null,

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
    setInspectorWidth: (width) => {
      const clamped = Math.round(
        Math.max(INSPECTOR_MIN_WIDTH, Math.min(INSPECTOR_MAX_WIDTH, width))
      );
      try {
        window.localStorage.setItem(INSPECTOR_WIDTH_STORAGE_KEY, String(clamped));
      } catch {
        // ignore
      }
      set({ inspectorWidth: clamped });
    },
    setInspectorTab: (tab) => set({ inspectorTab: tab }),

    openSettings: (tab = "memory", memorySubTab, searchHint, scopeFilter) =>
      set((s) => ({
        settingsOpen: true,
        settingsTab: tab,
        memorySubTab: memorySubTab ?? s.memorySubTab,
        memorySearchHint: searchHint ?? s.memorySearchHint,
        memoryScopeFilter: scopeFilter ?? s.memoryScopeFilter,
      })),

    closeSettings: () => set({ settingsOpen: false }),
    setSettingsTab: (tab) => set({ settingsTab: tab }),
    setMemorySubTab: (tab) => set({ memorySubTab: tab }),
    setMemorySearchHint: (hint) => set({ memorySearchHint: hint }),
    setMemoryScopeFilter: (scope) => set({ memoryScopeFilter: scope || "all" }),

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
        const [health, llmConfig, sessions, pendingApprovals, conflicts, runs] = await Promise.all([
          lucidApi.getHealth().catch(() => null),
          lucidApi.getLlmConfig().catch(() => null),
          lucidApi.listSessions().catch(() => []),
          lucidApi.listApprovals({ status: "pending" }).catch(() => []),
          lucidApi.listConflicts().catch(() => []),
          lucidApi.listRuns({ limit: 50 }).catch(() => []),
        ]);

        set({
          health,
          llmConfig,
          sessions,
          pendingApprovals,
          pendingConflictsCount: conflicts.length,
          activeRunsBySession: indexRunsBySession(runs),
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

    loadLlmConfig: async () => {
      try {
        const cfg = await lucidApi.getLlmConfig();
        set({ llmConfig: cfg });
        return cfg;
      } catch {
        return null;
      }
    },

    setLlmConfig: (cfg) => set({ llmConfig: cfg }),

    switchActiveLlmProfile: async (profileId) => {
      try {
        const cfg = await lucidApi.activateLlmProfile(profileId);
        set({ llmConfig: cfg });
        get().pushToast("success", `已热切换主模型：${cfg.active_profile_name}（${cfg.active_model}）`);
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "切换模型方案失败");
      }
    },

    refreshGlobalBadges: async () => {
      const [health, pendingApprovals, conflicts, runs] = await Promise.all([
        lucidApi.getHealth().catch(() => get().health),
        lucidApi.listApprovals({ status: "pending" }).catch(() => get().pendingApprovals),
        lucidApi.listConflicts().catch(() => null),
        lucidApi.listRuns({ limit: 50 }).catch(() => null),
      ]);
      set((s) => ({
        health,
        pendingApprovals,
        pendingConflictsCount: conflicts ? conflicts.length : s.pendingConflictsCount,
        activeRunsBySession: runs ? indexRunsBySession(runs) : s.activeRunsBySession,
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
      // 切换会话时仅断开前端旧订阅并重置退避计数，绝不取消正在后台执行的长任务！
      wsReconnectAttempts = 0;
      clearWsReconnectTimer();
      get().detachStreaming();
      set({
        currentSessionId: sessionId,
        settingsOpen: false,
        selectedNodeFilter: null,
        selectedArtifactId: null,
        interruptedRun: null,
      });
      await get().refreshSessionData(sessionId);
    },

    createSession: async (title = "新对话", workspacePath?: string | null) => {
      get().detachStreaming();
      try {
        const cleanWs = workspacePath?.trim() || null;
        const created = await lucidApi.createSession(title, "default", cleanWs);
        set((s) => ({
          settingsOpen: false,
          inspectorOpen: Boolean(created.workspace_path),
          inspectorTab: created.workspace_path ? "files" : s.inspectorTab,
          sessions: [created, ...s.sessions.filter((x) => x.session_id !== created.session_id)],
          currentSessionId: created.session_id,
          messages: [],
          events: [],
          dags: [],
          sessionApprovals: [],
          interruptedRun: null,
          selectedRunId: null,
          selectedDagRunId: null,
          selectedArtifactId: null,
          selectedNodeFilter: null,
        }));
        if (created.workspace_path) {
          get().pushToast(
            "success",
            `已在项目「${extractFolderBasename(created.workspace_path)}」下新建对话`
          );
        }
        return created;
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "新建对话失败");
        return null;
      }
    },

    pickAndCreateWorkspaceSession: async () => {
      let chosen: string | null = null;
      if (desktopBridge.isDesktop()) {
        chosen = await desktopBridge.pickLocalFolder();
      } else {
        const input = window.prompt("请输入要打开的本地项目文件夹绝对路径（例如 F:\\agent_project\\Lucid）：");
        chosen = input ? input.trim() : null;
      }
      if (!chosen) return null;
      return get().createSession("新对话", chosen);
    },

    bindSessionWorkspace: async (sessionId, workspacePath) => {
      try {
        const updated = await lucidApi.updateSessionWorkspace(sessionId, workspacePath);
        set((s) => ({
          sessions: s.sessions.map((item) =>
            item.session_id === sessionId ? updated : item
          ),
          inspectorOpen: updated.workspace_path ? true : s.inspectorOpen,
          inspectorTab: updated.workspace_path ? "files" : s.inspectorTab,
        }));
        if (updated.workspace_path) {
          get().pushToast("success", `已挂载工作区：${extractFolderBasename(updated.workspace_path)}`);
        } else {
          get().pushToast("info", "已解除当前对话的本地工作区绑定");
        }
        return updated;
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "更新工作区失败");
        return null;
      }
    },

    pickAndBindCurrentWorkspace: async () => {
      let sid = get().currentSessionId;
      let chosen: string | null = null;
      if (desktopBridge.isDesktop()) {
        chosen = await desktopBridge.pickLocalFolder();
      } else {
        const cur = get().sessions.find((s) => s.session_id === sid)?.workspace_path ?? "";
        const input = window.prompt("请输入本地工作区文件夹绝对路径：", cur);
        chosen = input ? input.trim() : null;
      }
      if (!chosen) return null;
      if (!sid) {
        return get().createSession("新对话", chosen);
      }
      return get().bindSessionWorkspace(sid, chosen);
    },

    openWorkspaceFiles: () => {
      set({
        inspectorOpen: true,
        inspectorTab: "files",
      });
    },

    insertIntoComposer: (text) => set({ pendingComposerInsert: text }),
    consumeComposerInsert: () => set({ pendingComposerInsert: null }),

    deleteSession: async (sessionId) => {
      try {
        if (get().currentSessionId === sessionId) {
          get().detachStreaming();
        }
        await lucidApi.deleteSession(sessionId);
        const remaining = get().sessions.filter((s) => s.session_id !== sessionId);
        set((s) => {
          const nextMap = { ...s.activeRunsBySession };
          delete nextMap[sessionId];
          return { sessions: remaining, activeRunsBySession: nextMap };
        });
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
        const [messages, events, dags, sessionApprovals, sessionRuns, pendingApprovals, conflicts] =
          await Promise.all([
            lucidApi.getMessages(sessionId),
            lucidApi.getSessionEvents(sessionId, 500),
            lucidApi.listDags(sessionId).catch(() => []),
            lucidApi.listApprovals({ session_id: sessionId }).catch(() => []),
            lucidApi.listRuns({ session_id: sessionId, limit: 10 }).catch(() => []),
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

        const latestRun = sessionRuns[0] ?? null;
        const runningRun = sessionRuns.find(
          (r) => r.status === "running" || r.status === "queued"
        );
        const resumableRun =
          !runningRun &&
          latestRun &&
          (latestRun.status === "paused_interrupted" ||
            latestRun.status === "cancelled" ||
            latestRun.status === "failed")
            ? latestRun
            : null;

        set((s) => {
          const nextMap = { ...s.activeRunsBySession };
          if (runningRun) {
            nextMap[sessionId] = runningRun;
          } else if (resumableRun?.status === "paused_interrupted") {
            nextMap[sessionId] = resumableRun;
          } else {
            delete nextMap[sessionId];
          }
          return {
            messages,
            events,
            dags,
            sessionApprovals,
            pendingApprovals,
            pendingConflictsCount: conflicts.length,
            activeRunsBySession: nextMap,
            interruptedRun: resumableRun,
            selectedRunId: latestRunId,
            selectedDagRunId: latestDagId,
            loadingSessionData: false,
          };
        });

        // 若该会话当前有正在后台跑的任务，且前端尚未附着监听，自动无缝重连！
        if (runningRun && !get().detachStreamFn) {
          get().attachToRun(sessionId, runningRun.run_id, runningRun);
        }
      } catch (err) {
        set({ loadingSessionData: false });
        get().pushToast("error", err instanceof Error ? err.message : "刷新会话失败");
      }
    },

    attachToRun: (sessionId, runId, seedRun) => {
      get().detachStreaming();
      const startedMs = seedRun?.started_at ? new Date(seedRun.started_at).getTime() : Date.now();
      set({
        isStreaming: true,
        streamingRunId: runId ?? seedRun?.run_id ?? null,
        streamingText: seedRun?.partial_reply ?? "",
        streamingEvents: [],
        streamingSteerNotes: seedRun?.steer_notes ?? [],
        streamingStartedAt: Number.isNaN(startedMs) ? Date.now() : startedMs,
        interruptedRun: null,
      });
      const detach = attachRunOverWebSocket(sessionId, runId, buildStreamCallbacks(sessionId));
      set({ detachStreamFn: detach });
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
        streamingSteerNotes: [],
        streamingStartedAt: Date.now(),
        selectedNodeFilter: null,
        interruptedRun: null,
      }));

      const detach = streamChatOverWebSocket(
        sessionId,
        payloadContent,
        "auto",
        buildStreamCallbacks(sessionId)
      );
      set({ detachStreamFn: detach });
    },

    detachStreaming: () => {
      clearWsReconnectTimer();
      const fn = get().detachStreamFn;
      if (fn) fn();
      set({
        isStreaming: false,
        streamingText: "",
        streamingRunId: null,
        streamingEvents: [],
        streamingSteerNotes: [],
        streamingStartedAt: null,
        detachStreamFn: null,
      });
    },

    cancelCurrentRun: async () => {
      const runId = get().streamingRunId;
      const sessionId = get().currentSessionId;
      if (!runId) {
        get().detachStreaming();
        return;
      }
      try {
        await lucidApi.cancelRun(runId);
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "停止任务失败");
      } finally {
        if (get().currentSessionId === sessionId) {
          get().detachStreaming();
          void get().refreshSessionData(sessionId ?? undefined);
          void get().refreshGlobalBadges();
        }
      }
    },

    steerCurrentRun: async (instruction) => {
      const runId = get().streamingRunId;
      const text = instruction.trim();
      if (!runId || !text) return;
      try {
        const updated = await lucidApi.steerRun(runId, text);
        set({ streamingSteerNotes: updated.steer_notes });
        get().pushToast("success", "已追加引导指令，将自动融入后续步骤与汇总");
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "追加引导失败");
      }
    },

    resumeInterruptedRun: async (runId, note = "") => {
      const sessionId = get().currentSessionId;
      if (!sessionId) return;
      try {
        const resumed = await lucidApi.resumeRun(runId, note);
        get().pushToast(
          "info",
          resumed.dag_run_id
            ? "已从持久化协作断点续跑，已完成节点自动跳过"
            : "已重新启动并续跑任务"
        );
        get().attachToRun(sessionId, resumed.run_id, resumed);
        void get().refreshGlobalBadges();
      } catch (err) {
        get().pushToast("error", err instanceof Error ? err.message : "断点续跑失败");
      }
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
