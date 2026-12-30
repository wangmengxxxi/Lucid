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
  LucidEvent,
  MCPServerConfigInput,
  MCPServerStatus,
  MemoryStatsDTO,
  ProfileDTO,
  ScheduledTaskItem,
  SessionInfo,
  SessionType,
  SkillDetail,
  SkillMeta,
  ToolMetricsReport,
  UploadedFileDTO,
} from "../types/lucid";

const API_BASE = "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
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

  // Sessions & Messages & Events
  listSessions: (sessionType?: SessionType) =>
    request<SessionInfo[]>(
      `/sessions${sessionType ? `?session_type=${encodeURIComponent(sessionType)}` : ""}`
    ),
  createSession: (title = "新对话", persona = "default") =>
    request<SessionInfo>("/sessions", {
      method: "POST",
      body: JSON.stringify({ title, persona }),
    }),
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
  getProfile: () => request<ProfileDTO>("/memories/profile"),
  updateProfile: (content: string) =>
    request<ProfileDTO>("/memories/profile", {
      method: "PUT",
      body: JSON.stringify({ content }),
    }),
  listFacts: (keyword?: string) =>
    request<FactItem[]>(
      `/memories/facts${keyword ? `?keyword=${encodeURIComponent(keyword)}` : ""}`
    ),
  createFact: (payload: {
    category: FactCategory;
    entity: string;
    key: string;
    value: string;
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
  listConflicts: () => request<ConflictItem[]>("/memories/conflicts"),
  resolveConflict: (
    proposalFactId: string,
    action: "keep_old" | "accept_new" | "keep_both",
    reason = ""
  ) =>
    request<FactItem>(`/memories/conflicts/${encodeURIComponent(proposalFactId)}/resolve`, {
      method: "POST",
      body: JSON.stringify({ action, reason }),
    }),
  listEpisodes: () => request<EpisodeItem[]>("/memories/episodes?limit=80"),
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
  readArtifact: (artifactId: string, startLine = 1, endLine = 260) =>
    request<ArtifactReadResult>(
      `/memories/artifacts/${encodeURIComponent(artifactId)}?start_line=${startLine}&end_line=${endLine}`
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
    const resp = await fetch(`${API_BASE}/files/upload`, {
      method: "POST",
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
};

export interface StreamChatCallbacks {
  onEvent: (event: LucidEvent) => void;
  onToken: (delta: string, runId: string) => void;
  onDone: (payload: {
    run_id: string;
    reply: string;
    dag_run_id?: string | null;
    pending_approvals?: string[];
  }) => void;
  onError: (message: string) => void;
}

/** 建立单轮或复用会话级 WebSocket 流式连接并发送对话请求 */
export function streamChatOverWebSocket(
  sessionId: string,
  content: string,
  executionMode: ExecutionMode,
  callbacks: StreamChatCallbacks
): () => void {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${window.location.host}/api/ws/${encodeURIComponent(sessionId)}`;
  const ws = new WebSocket(wsUrl);
  let closedByDone = false;

  ws.onopen = () => {
    ws.send(
      JSON.stringify({
        type: "chat",
        content,
        execution_mode: executionMode,
      })
    );
  };

  ws.onmessage = (ev) => {
    try {
      const frame = JSON.parse(ev.data as string) as Record<string, unknown>;
      const kind = frame.type;
      if (kind === "event" && frame.data) {
        callbacks.onEvent(frame.data as LucidEvent);
      } else if (kind === "token") {
        callbacks.onToken(String(frame.delta ?? ""), String(frame.run_id ?? ""));
      } else if (kind === "done") {
        closedByDone = true;
        callbacks.onDone({
          run_id: String(frame.run_id ?? ""),
          reply: String(frame.reply ?? ""),
          dag_run_id: (frame.dag_run_id as string | null | undefined) ?? null,
          pending_approvals: (frame.pending_approvals as string[] | undefined) ?? [],
        });
        ws.close();
      } else if (kind === "error") {
        closedByDone = true;
        callbacks.onError(String(frame.message ?? "WebSocket 对话失败"));
        ws.close();
      }
    } catch {
      // ignore malformed frame
    }
  };

  ws.onerror = () => {
    if (!closedByDone) {
      callbacks.onError("无法连接本地 Lucid 后端 WebSocket，请确认 127.0.0.1:8765 已启动。");
    }
  };

  ws.onclose = () => {
    if (!closedByDone) {
      callbacks.onError("WebSocket 连接意外断开。");
    }
  };

  return () => {
    closedByDone = true;
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
      ws.close();
    }
  };
}
