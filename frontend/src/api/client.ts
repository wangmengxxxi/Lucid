/** Lucid REST API 与 WebSocket 客户端封装 */

import type {
  ApiResponse,
  ApprovalDecision,
  ApprovalItem,
  ApprovalResolveResult,
  ApprovalStatus,
  ArtifactMeta,
  ArtifactReadResult,
  ChatMessageDTO,
  ConflictItem,
  DAGRunRecord,
  EpisodeItem,
  ExecutionMode,
  FactCategory,
  FactItem,
  HealthData,
  LLMConfigResponse,
  LLMProfileUpsertRequest,
  LLMTestRequest,
  LLMTestResponse,
  LucidEvent,
  MCPServerConfigInput,
  MCPServerStatus,
  MemoryAuditReport,
  MemoryStatsDTO,
  ProfileDTO,
  RunRecord,
  RunStatus,
  ScheduledTaskItem,
  SessionInfo,
  SessionType,
  SkillDetail,
  SkillMeta,
  SteerNote,
  ToolMetricsReport,
  UploadedFileDTO,
  WorkspaceFilePreviewDTO,
  WorkspaceTreeResponse,
} from "../types/lucid";

import { getBackendHttpBase, getBackendWsOrigin } from "../utils/desktop";

const API_TOKEN =
  ((import.meta as unknown as { env?: Record<string, string | undefined> }).env
    ?.VITE_LUCID_API_TOKEN ?? "").trim();

function getApiBase(): string {
  return `${getBackendHttpBase()}/api`;
}

function buildAuthHeaders(): Record<string, string> {
  return API_TOKEN ? { Authorization: `Bearer ${API_TOKEN}` } : {};
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${getApiBase()}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...buildAuthHeaders(),
      ...(init?.headers ?? {}),
    },
  });
  let body: ApiResponse<T> | null = null;
  try {
    body = (await resp.json()) as ApiResponse<T>;
  } catch {
    throw new Error(`HTTP ${resp.status}: 后端响应解析失败`);
  }
  if (!resp.ok || body.code !== 0) {
    throw new Error(body.message || `请求失败 (HTTP ${resp.status})`);
  }
  return body.data;
}

export const lucidApi = {
  // Health
  getHealth: () => request<HealthData>("/health"),

  // LLM Multi-Profile Settings (Phase 6D)
  getLlmConfig: () => request<LLMConfigResponse>("/settings/llm"),
  createLlmProfile: (payload: LLMProfileUpsertRequest) =>
    request<LLMConfigResponse>("/settings/llm/profiles", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateLlmProfile: (profileId: string, payload: LLMProfileUpsertRequest) =>
    request<LLMConfigResponse>(`/settings/llm/profiles/${encodeURIComponent(profileId)}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),
  deleteLlmProfile: (profileId: string) =>
    request<LLMConfigResponse>(`/settings/llm/profiles/${encodeURIComponent(profileId)}`, {
      method: "DELETE",
    }),
  activateLlmProfile: (profileId: string) =>
    request<LLMConfigResponse>("/settings/llm/active", {
      method: "POST",
      body: JSON.stringify({ profile_id: profileId }),
    }),
  activateMemoryLlmProfile: (profileId: string | null) =>
    request<LLMConfigResponse>("/settings/llm/memory-active", {
      method: "POST",
      body: JSON.stringify({ profile_id: profileId }),
    }),
  testLlmConnection: (payload: LLMTestRequest) =>
    request<LLMTestResponse>("/settings/llm/test", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Sessions & Messages & Events
  listSessions: (sessionType?: SessionType) =>
    request<SessionInfo[]>(
      `/sessions${sessionType ? `?session_type=${encodeURIComponent(sessionType)}` : ""}`
    ),
  createSession: (title = "新对话", persona = "default", workspacePath?: string | null) =>
    request<SessionInfo>("/sessions", {
      method: "POST",
      body: JSON.stringify({
        title,
        persona,
        ...(workspacePath ? { workspace_path: workspacePath } : {}),
      }),
    }),
  updateSessionWorkspace: (sessionId: string, workspacePath: string | null) =>
    request<SessionInfo>(`/sessions/${encodeURIComponent(sessionId)}/workspace`, {
      method: "PATCH",
      body: JSON.stringify({ workspace_path: workspacePath }),
    }),
  listSessionWorkspaceFiles: (sessionId: string, subdir = "") =>
    request<WorkspaceTreeResponse>(
      `/sessions/${encodeURIComponent(sessionId)}/workspace/files${
        subdir ? `?subdir=${encodeURIComponent(subdir)}` : ""
      }`
    ),
  previewSessionWorkspaceFile: (
    sessionId: string,
    path: string,
    startLine = 1,
    endLine = 240
  ) =>
    request<WorkspaceFilePreviewDTO>(
      `/sessions/${encodeURIComponent(sessionId)}/workspace/file?path=${encodeURIComponent(
        path
      )}&start_line=${startLine}&end_line=${endLine}`
    ),
  deleteSession: (sessionId: string) =>
    request<{ deleted: boolean }>(`/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    }),
  getMessages: (sessionId: string) =>
    request<ChatMessageDTO[]>(`/sessions/${encodeURIComponent(sessionId)}/messages`),
  getSessionEvents: (sessionId: string, limit = 400) =>
    request<LucidEvent[]>(`/sessions/${encodeURIComponent(sessionId)}/events?limit=${limit}`),
  getRunEvents: (runId: string) =>
    request<LucidEvent[]>(`/runs/${encodeURIComponent(runId)}/events`),

  // DAG Orchestration
  listDags: (sessionId?: string) =>
    request<DAGRunRecord[]>(
      `/dags${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ""}`
    ),
  getDag: (dagRunId: string) =>
    request<DAGRunRecord>(`/dags/${encodeURIComponent(dagRunId)}`),

  // HITL Approvals
  listApprovals: (params?: { status?: ApprovalStatus; session_id?: string }) => {
    const qs = new URLSearchParams();
    if (params?.status) qs.set("status", params.status);
    if (params?.session_id) qs.set("session_id", params.session_id);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<ApprovalItem[]>(`/approvals${suffix}`);
  },
  getApproval: (approvalId: string) =>
    request<ApprovalItem>(`/approvals/${encodeURIComponent(approvalId)}`),
  resolveApproval: (
    approvalId: string,
    payload: {
      decision: ApprovalDecision;
      edited_args?: Record<string, unknown>;
      note?: string;
    }
  ) =>
    request<ApprovalResolveResult>(`/approvals/${encodeURIComponent(approvalId)}/resolve`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Memories (L2 / L3 / L4 / Conflicts / Artifacts)
  getMemoryStats: () => request<MemoryStatsDTO>("/memories/stats"),
  auditMemories: (scope?: string) =>
    request<MemoryAuditReport>(
      `/memories/audit${scope ? `?scope=${encodeURIComponent(scope)}` : ""}`
    ),
  getProfile: () => request<ProfileDTO>("/memories/profile"),
  updateProfile: (content: string) =>
    request<ProfileDTO>("/memories/profile", {
      method: "PUT",
      body: JSON.stringify({ content }),
    }),
  listFacts: (params?: { keyword?: string; scope?: string }) => {
    const qs = new URLSearchParams();
    if (params?.keyword) qs.set("keyword", params.keyword);
    if (params?.scope) qs.set("scope", params.scope);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<FactItem[]>(`/memories/facts${suffix}`);
  },
  createFact: (payload: {
    category: FactCategory;
    entity: string;
    key: string;
    value: string;
    scope?: string;
    note?: string;
  }) =>
    request<{ action: string; fact: FactItem; message: string }>("/memories/facts", {
      method: "POST",
      body: JSON.stringify({ ...payload, source: "user_manual" }),
    }),
  updateFact: (
    factId: string,
    payload: { value?: string; locked?: boolean; pinned?: boolean; note?: string }
  ) =>
    request<FactItem>(`/memories/facts/${encodeURIComponent(factId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteFact: (factId: string) =>
    request<{ deleted: boolean }>(`/memories/facts/${encodeURIComponent(factId)}`, {
      method: "DELETE",
    }),
  listConflicts: (scope?: string) =>
    request<ConflictItem[]>(
      `/memories/conflicts${scope ? `?scope=${encodeURIComponent(scope)}` : ""}`
    ),
  resolveConflict: (
    proposalFactId: string,
    action: "keep_old" | "accept_new" | "keep_both",
    reason = ""
  ) =>
    request<FactItem>(`/memories/conflicts/${encodeURIComponent(proposalFactId)}/resolve`, {
      method: "POST",
      body: JSON.stringify({ action, reason }),
    }),
  listEpisodes: (scope?: string) => {
    const qs = new URLSearchParams({ limit: "100" });
    if (scope) qs.set("scope", scope);
    return request<EpisodeItem[]>(`/memories/episodes?${qs.toString()}`);
  },
  updateEpisode: (
    episodeId: string,
    payload: { title?: string; summary?: string; status?: string; importance?: number }
  ) =>
    request<EpisodeItem>(`/memories/episodes/${encodeURIComponent(episodeId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteEpisode: (episodeId: string) =>
    request<{ deleted: boolean }>(`/memories/episodes/${encodeURIComponent(episodeId)}`, {
      method: "DELETE",
    }),
  listArtifacts: (sessionId?: string) =>
    request<ArtifactMeta[]>(
      `/memories/artifacts${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ""}`
    ),
  readArtifact: (artifactId: string, startLine = 1, endLine = 400, maxChars = 40000) =>
    request<ArtifactReadResult>(
      `/memories/artifacts/${encodeURIComponent(artifactId)}?start_line=${startLine}&end_line=${endLine}&max_chars=${maxChars}`
    ),
  pinArtifact: (artifactId: string, pinned: boolean) =>
    request<ArtifactMeta>(
      `/memories/artifacts/${encodeURIComponent(artifactId)}/pin?pinned=${pinned}`,
      { method: "POST" }
    ),

  // MCP / Skills / Metrics
  listMcpServers: () => request<MCPServerStatus[]>("/mcp/servers"),
  upsertMcpServer: (payload: MCPServerConfigInput) =>
    request<MCPServerStatus>("/mcp/servers", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteMcpServer: (name: string) =>
    request<{ deleted: boolean }>(`/mcp/servers/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),
  toggleMcpServer: (name: string, enabled: boolean) =>
    request<MCPServerStatus>(`/mcp/servers/${encodeURIComponent(name)}/toggle`, {
      method: "PATCH",
      body: JSON.stringify({ enabled }),
    }),
  reloadMcpServers: () => request<MCPServerStatus[]>("/mcp/reload", { method: "POST" }),
  listSkills: () => request<SkillMeta[]>("/skills"),
  getSkillDetail: (name: string) => request<SkillDetail>(`/skills/${encodeURIComponent(name)}`),
  updateSkill: (name: string, payload: { enabled?: boolean; content?: string }) =>
    request<SkillDetail>(`/skills/${encodeURIComponent(name)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  reloadSkills: () => request<SkillMeta[]>("/skills/reload", { method: "POST" }),
  getToolMetrics: () => request<ToolMetricsReport>("/metrics/tools"),

  // Scheduled Tasks
  listTasks: () => request<ScheduledTaskItem[]>("/tasks"),
  createTask: (payload: {
    name: string;
    prompt: string;
    trigger_type: "once" | "interval" | "cron";
    cron_expr?: string;
    interval_seconds?: number;
    run_at?: string;
    execution_mode: ExecutionMode;
    memory_scope: string;
    misfire_policy: "skip" | "run_once" | "notify_only";
  }) =>
    request<ScheduledTaskItem>("/tasks", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateTask: (taskId: string, payload: { enabled?: boolean; prompt?: string }) =>
    request<ScheduledTaskItem>(`/tasks/${encodeURIComponent(taskId)}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  deleteTask: (taskId: string) =>
    request<{ deleted: boolean }>(`/tasks/${encodeURIComponent(taskId)}`, {
      method: "DELETE",
    }),
  triggerTaskNow: (taskId: string) =>
    request<Record<string, unknown>>(`/tasks/${encodeURIComponent(taskId)}/trigger`, {
      method: "POST",
    }),

  // File Upload
  uploadFile: async (file: File, sessionId = "global"): Promise<UploadedFileDTO> => {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("session_id", sessionId);
    const resp = await fetch(`${getApiBase()}/files/upload`, {
      method: "POST",
      headers: buildAuthHeaders(),
      body: formData,
    });
    let body: ApiResponse<UploadedFileDTO> | null = null;
    try {
      body = (await resp.json()) as ApiResponse<UploadedFileDTO>;
    } catch {
      throw new Error(`文件上传失败 (HTTP ${resp.status})`);
    }
    if (!resp.ok || body.code !== 0) {
      throw new Error(body.message || `文件上传失败 (HTTP ${resp.status})`);
    }
    return body.data;
  },

  // Background Long-Running Tasks (Phase 5B)
  listRuns: (params?: { session_id?: string; status?: RunStatus; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.session_id) qs.set("session_id", params.session_id);
    if (params?.status) qs.set("status", params.status);
    if (params?.limit) qs.set("limit", String(params.limit));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<RunRecord[]>(`/runs${suffix}`);
  },
  getRun: (runId: string) => request<RunRecord>(`/runs/${encodeURIComponent(runId)}`),
  cancelRun: (runId: string) =>
    request<RunRecord>(`/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" }),
  steerRun: (runId: string, instruction: string) =>
    request<RunRecord>(`/runs/${encodeURIComponent(runId)}/steer`, {
      method: "POST",
      body: JSON.stringify({ instruction }),
    }),
  resumeRun: (runId: string, note = "") =>
    request<RunRecord>(`/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
      body: JSON.stringify({ note }),
    }),
};

export interface StreamChatCallbacks {
  onRunStarted?: (run: RunRecord) => void;
  onRunSnapshot?: (run: RunRecord, events: LucidEvent[]) => void;
  onEvent: (event: LucidEvent) => void;
  onToken: (delta: string, runId: string) => void;
  onSteer?: (note: SteerNote, runId: string) => void;
  onCancelled?: (payload: { run_id: string; partial_reply: string }) => void;
  onIdle?: () => void;
  onDone: (payload: {
    run_id: string;
    reply: string;
    dag_run_id?: string | null;
    pending_approvals?: string[];
  }) => void;
  onError: (message: string, meta?: { isTransportError?: boolean }) => void;
}

function openRunWebSocket(
  sessionId: string,
  initialFrame: Record<string, unknown>,
  callbacks: StreamChatCallbacks
): () => void {
  const tokenSuffix = API_TOKEN ? `?token=${encodeURIComponent(API_TOKEN)}` : "";
  const wsUrl = `${getBackendWsOrigin()}/api/ws/${encodeURIComponent(sessionId)}${tokenSuffix}`;
  const ws = new WebSocket(wsUrl);
  let detachedOrFinished = false;

  ws.onopen = () => {
    ws.send(JSON.stringify(initialFrame));
  };

  ws.onmessage = (ev) => {
    try {
      const frame = JSON.parse(ev.data as string) as Record<string, unknown>;
      const kind = frame.type;
      if (kind === "run_started" && frame.run) {
        callbacks.onRunStarted?.(frame.run as RunRecord);
      } else if (kind === "run_snapshot" && frame.run) {
        callbacks.onRunSnapshot?.(
          frame.run as RunRecord,
          (frame.events as LucidEvent[] | undefined) ?? []
        );
      } else if (kind === "idle") {
        detachedOrFinished = true;
        callbacks.onIdle?.();
        ws.close();
      } else if (kind === "event" && frame.data) {
        callbacks.onEvent(frame.data as LucidEvent);
      } else if (kind === "token") {
        callbacks.onToken(String(frame.delta ?? ""), String(frame.run_id ?? ""));
      } else if (kind === "steer" && frame.note) {
        callbacks.onSteer?.(frame.note as SteerNote, String(frame.run_id ?? ""));
      } else if (kind === "cancelled") {
        detachedOrFinished = true;
        callbacks.onCancelled?.({
          run_id: String(frame.run_id ?? ""),
          partial_reply: String(frame.partial_reply ?? ""),
        });
        ws.close();
      } else if (kind === "done") {
        detachedOrFinished = true;
        callbacks.onDone({
          run_id: String(frame.run_id ?? ""),
          reply: String(frame.reply ?? ""),
          dag_run_id: (frame.dag_run_id as string | null | undefined) ?? null,
          pending_approvals: (frame.pending_approvals as string[] | undefined) ?? [],
        });
        ws.close();
      } else if (kind === "error") {
        detachedOrFinished = true;
        callbacks.onError(String(frame.message ?? "WebSocket 对话失败"), {
          isTransportError: false,
        });
        ws.close();
      }
    } catch {
      // ignore malformed frame
    }
  };

  ws.onerror = () => {
    // F1: 置位防止随后触发的 onclose 二次回调 onError 造成双弹窗与双刷新
    if (!detachedOrFinished) {
      detachedOrFinished = true;
      callbacks.onError("无法连接本地 Lucid 后端 WebSocket，请确认 127.0.0.1:8765 已启动。", {
        isTransportError: true,
      });
    }
  };

  ws.onclose = () => {
    if (!detachedOrFinished) {
      detachedOrFinished = true;
      // 后端任务仍在运行，通知上层按指数退避重连
      callbacks.onError("实时订阅连接已断开（后台任务不受影响，正在尝试自动重连…）", {
        isTransportError: true,
      });
    }
  };

  return () => {
    detachedOrFinished = true;
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
      ws.close();
    }
  };
}

/** 提交对话至后台 RunManager 并实时订阅流式帧（返回仅断开前端订阅的 detach 函数，不杀死后台任务） */
export function streamChatOverWebSocket(
  sessionId: string,
  content: string,
  executionMode: ExecutionMode,
  callbacks: StreamChatCallbacks
): () => void {
  return openRunWebSocket(
    sessionId,
    { type: "chat", content, execution_mode: executionMode },
    callbacks
  );
}

/** 断线重连 / 切回会话 / 断点续跑后，无缝接管正在后台运行的长任务流 */
export function attachRunOverWebSocket(
  sessionId: string,
  runId: string | undefined,
  callbacks: StreamChatCallbacks
): () => void {
  return openRunWebSocket(
    sessionId,
    runId ? { type: "attach", run_id: runId } : { type: "attach" },
    callbacks
  );
}
