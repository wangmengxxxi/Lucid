/** 与 Lucid Python 后端 Pydantic DTO 严格对齐的前端强类型契约 */

export interface ApiResponse<T> {
  code: number;
  message: string;
  data: T;
}

export interface HealthData {
  status: string;
  app_name: string;
  version: string;
  env: string;
  database_target: string;
  database_connected: boolean;
  workspace_dir: string;
  workspace_ready: boolean;
  server_time: string;
}

/* ---------- Phase 6D 多方案大模型配置 ---------- */

export interface LLMProviderPresetDTO {
  provider: string;
  label: string;
  default_base_url: string;
  default_model: string;
  suggested_models: string[];
  requires_api_key: boolean;
  description: string;
}

export interface LLMProfileDTO {
  profile_id: string;
  name: string;
  provider: string;
  model: string;
  base_url: string;
  api_key_masked: string;
  has_api_key: boolean;
  is_active: boolean;
  is_memory_active: boolean;
  is_env_fallback: boolean;
  note: string;
  updated_at?: string | null;
}

export interface LLMConfigResponse {
  active_profile_id?: string | null;
  memory_profile_id?: string | null;
  active_profile_name: string;
  active_provider: string;
  active_model: string;
  active_base_url: string;
  active_has_api_key: boolean;
  profiles: LLMProfileDTO[];
  presets: LLMProviderPresetDTO[];
  config_path: string;
}

export interface LLMProfileUpsertRequest {
  name: string;
  provider: string;
  model: string;
  base_url: string;
  api_key?: string | null;
  clear_api_key?: boolean;
  note?: string;
  activate?: boolean;
}

export interface LLMTestRequest {
  profile_id?: string | null;
  provider?: string;
  model?: string;
  base_url?: string;
  api_key?: string;
}

export interface LLMTestResponse {
  ok: boolean;
  latency_ms: number;
  provider: string;
  model: string;
  base_url: string;
  reply_preview: string;
  error?: string | null;
}

export type ExecutionMode = "auto" | "direct" | "dag";
export type SessionType = "chat" | "task";

export interface SessionInfo {
  session_id: string;
  title: string;
  persona: string;
  session_type: SessionType;
  task_id: string | null;
  workspace_path?: string | null;
  memory_scope?: string;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceEntryDTO {
  name: string;
  relative_path: string;
  is_dir: boolean;
  size_bytes?: number | null;
}

export interface WorkspaceTreeResponse {
  workspace_path: string;
  subdir: string;
  entries: WorkspaceEntryDTO[];
  truncated: boolean;
}

export interface WorkspaceFilePreviewDTO {
  workspace_path: string;
  relative_path: string;
  start_line: number;
  end_line: number;
  total_lines: number;
  content: string;
  truncated: boolean;
}

export interface ChatMessageDTO {
  role: "human" | "ai" | "tool" | "system";
  content: string;
  name?: string | null;
  tool_calls?: Array<Record<string, unknown>>;
  run_id?: string | null;
  artifact_id?: string | null;
}

export type EventType =
  | "llm_input"
  | "memory_recall"
  | "skill_loaded"
  | "tool_routed"
  | "tool_call"
  | "approval_required"
  | "approval_resolved"
  | "tool_result"
  | "ai_message"
  | "system_action"
  | "dag_plan_created"
  | "dag_node_started"
  | "dag_node_completed"
  | "dag_replanned";

export interface LucidEvent {
  event_id: string;
  timestamp: string;
  event_type: EventType;
  session_id: string;
  run_id: string;
  step_index: number;
  parent_run_id?: string | null;
  node_id?: string | null;
  duration_ms?: number | null;
  summary: string;
  payload: Record<string, unknown>;
}

export interface MemoryRecallItem {
  memory_id: string;
  source: string;
  snippet: string;
  score?: number | null;
  entity?: string | null;
  has_conflict?: boolean;
  conflict_hint?: string | null;
}

export interface ChatResponse {
  session_id: string;
  run_id: string;
  reply: string;
  dag_run_id?: string | null;
  pending_approvals: string[];
  events: LucidEvent[];
}

/* ---------- Phase 3 四层记忆与大引用 ---------- */

export interface ProfileDTO {
  content: string;
  char_count: number;
  max_recommended_chars: number;
  sha256: string;
  updated_at?: string | null;
}

export type FactCategory = "contact" | "project" | "preference" | "rule" | "asset" | "other";
export type FactStatus = "active" | "superseded" | "pending_review" | "deleted";
export type FactSource = "user_manual" | "user_explicit" | "tool_verified" | "auto_extracted";

export interface FactItem {
  fact_id: string;
  scope: string;
  category: FactCategory;
  entity: string;
  key: string;
  value: string;
  cardinality: "single" | "multi";
  status: FactStatus;
  source: FactSource;
  locked: boolean;
  pinned: boolean;
  confidence: number;
  version: number;
  superseded_by?: string | null;
  conflict_with?: string | null;
  note: string;
  created_at: string;
  updated_at: string;
}

export interface ConflictItem {
  proposal: FactItem;
  existing?: FactItem | null;
}

export interface EpisodeItem {
  episode_id: string;
  scope: string;
  title: string;
  summary: string;
  entities: string[];
  tags: string[];
  importance: number;
  status: "active" | "resolved" | "outdated" | "deleted";
  source_type: "chat" | "scheduled_task" | "subagent" | "manual";
  event_time: string;
  access_count: number;
  has_embedding: boolean;
  created_at: string;
  updated_at: string;
}

export interface ArtifactMeta {
  artifact_id: string;
  session_id: string;
  run_id?: string | null;
  source_tool: string;
  title: string;
  char_count: number;
  line_count: number;
  preview: string;
  pinned: boolean;
  created_at: string;
}

export interface ArtifactReadResult {
  meta: ArtifactMeta;
  start_line: number;
  end_line: number;
  total_lines: number;
  content: string;
  truncated: boolean;
}

export interface MemoryStatsDTO {
  profile_chars: number;
  active_facts: number;
  locked_facts: number;
  pending_conflicts: number;
  active_episodes: number;
  artifacts_count: number;
  retrieval_mode: string;
  pg_trgm_enabled: boolean;
  pgvector_enabled: boolean;
  embedding_enabled: boolean;
}

export interface MemoryAuditFinding {
  finding_id: string;
  kind: "stale_snapshot" | "duplicate_key" | "cross_key_conflict" | "profile_conflict";
  severity: "high" | "medium" | "low";
  title: string;
  detail: string;
  fact_ids: string[];
  suggested_action: "delete_fact" | "review_conflict" | "merge_or_delete";
  recommended_delete_id?: string | null;
}

export interface MemoryAuditReport {
  checked_facts: number;
  profile_chars: number;
  findings: MemoryAuditFinding[];
  summary: string;
}

/* ---------- Phase 4A 动态 DAG ---------- */

export type NodeStatus =
  | "pending"
  | "ready"
  | "running"
  | "waiting_approval"
  | "succeeded"
  | "failed"
  | "skipped";

export type DAGRunStatus =
  | "planning"
  | "running"
  | "waiting_approval"
  | "succeeded"
  | "partial_succeeded"
  | "failed";

export interface PlanNode {
  node_id: string;
  title: string;
  goal: string;
  depends_on: string[];
  skills: string[];
  tool_scopes: string[];
  skip_if_upstream_flag?: string | null;
  on_failure: string;
}

export interface TaskPlan {
  plan_id: string;
  goal: string;
  rationale: string;
  nodes: PlanNode[];
  replan_count: number;
}

export interface DAGNodeRecord {
  node_id: string;
  title: string;
  goal: string;
  depends_on: string[];
  skills: string[];
  tool_scopes: string[];
  status: NodeStatus;
  summary: string;
  artifact_id?: string | null;
  flags: Record<string, unknown>;
  error?: string | null;
  pending_approval_id?: string | null;
  allowed_tools: string[];
  tools_used: string[];
  attempts: number;
  duration_ms?: number | null;
}

export interface DAGRunRecord {
  dag_run_id: string;
  session_id: string;
  run_id: string;
  goal: string;
  status: DAGRunStatus;
  plan: TaskPlan;
  nodes: Record<string, DAGNodeRecord>;
  blackboard: Record<string, Record<string, unknown>>;
  final_summary: string;
  replan_count: number;
  duration_ms?: number | null;
  created_at: string;
  updated_at: string;
}

/* ---------- Phase 4B HITL 审批与定时任务 ---------- */

export type ApprovalStatus =
  | "pending"
  | "approved"
  | "edited_and_approved"
  | "rejected"
  | "expired";

export type ApprovalDecision = "approve" | "edit_and_approve" | "reject";

export interface ApprovalItem {
  approval_id: string;
  session_id: string;
  run_id: string;
  dag_run_id?: string | null;
  node_id?: string | null;
  tool_name: string;
  source: string;
  server_name?: string | null;
  risk_level: "read_only" | "write" | "external_side_effect";
  risk_reason: string;
  original_args: Record<string, unknown>;
  edited_args?: Record<string, unknown> | null;
  conflict_warnings: string[];
  status: ApprovalStatus;
  decision_note: string;
  execution_status?: string | null;
  execution_result: string;
  expires_at: string;
  created_at: string;
  resolved_at?: string | null;
}

export interface ApprovalResolveResult {
  approval: ApprovalItem;
  executed: boolean;
  tool_output: string;
  followup_reply: string;
  dag_status?: string | null;
  dag_run_id?: string | null;
}

export interface ScheduledTaskItem {
  task_id: string;
  name: string;
  description: string;
  prompt: string;
  trigger_type: "once" | "interval" | "cron";
  cron_expr?: string | null;
  interval_seconds?: number | null;
  run_at?: string | null;
  execution_mode: ExecutionMode;
  memory_scope: string;
  session_id: string;
  persona: string;
  misfire_policy: "skip" | "run_once" | "notify_only";
  misfire_grace_seconds: number;
  enabled: boolean;
  next_run_at?: string | null;
  last_run_at?: string | null;
  last_status?: string | null;
  last_summary: string;
  run_count: number;
  created_at: string;
}

/* ---------- Phase 2 MCP / Skill / 指标 ---------- */

export interface MCPToolSummary {
  namespaced_name: string;
  raw_name: string;
  server_name: string;
  description: string;
  risk_level: string;
}

export interface MCPServerStatus {
  name: string;
  enabled: boolean;
  description: string;
  transport: string;
  status: "connected" | "disabled" | "failed" | "degraded";
  tool_count: number;
  tools: MCPToolSummary[];
  consecutive_failures: number;
  last_error?: string | null;
}

export interface MCPServerConfigInput {
  name: string;
  enabled?: boolean;
  description?: string;
  transport: "stdio" | "streamable_http";
  command?: string | null;
  args?: string[];
  cwd?: string | null;
  url?: string | null;
  headers?: Record<string, string>;
  env?: Record<string, string>;
  timeout_sec?: number;
  risk_default?: "read_only" | "write" | "external_side_effect";
}

export interface SkillMeta {
  name: string;
  description: string;
  triggers: string[];
  recommended_tools: string[];
  enabled: boolean;
  folder: string;
  size_bytes: number;
}

export interface SkillDetail extends SkillMeta {
  content: string;
}

export interface ToolMetricItem {
  tool_name: string;
  source: string;
  total_calls: number;
  success_calls: number;
  error_calls: number;
  success_rate: number;
  avg_duration_ms: number;
}

export interface ToolMetricsReport {
  total_tool_calls: number;
  overall_success_rate: number;
  tools: ToolMetricItem[];
}

/* ---------- Phase 5 会话文件上传 ---------- */

export interface UploadedFileDTO {
  file_id: string;
  session_id: string;
  filename: string;
  stored_name: string;
  relative_path: string;
  content_type: string;
  size_bytes: number;
  is_text: boolean;
  is_image: boolean;
  artifact_id?: string | null;
  line_count?: number | null;
  char_count?: number | null;
  preview: string;
  inline_excerpt: string;
  download_url: string;
}

/* ---------- Phase 5B 后台长任务运行态 ---------- */

export type RunStatus =
  | "queued"
  | "running"
  | "waiting_approval"
  | "paused_interrupted"
  | "completed"
  | "failed"
  | "cancelled";

export interface SteerNote {
  note_id: string;
  content: string;
  created_at: string;
}

export interface RunRecord {
  run_id: string;
  session_id: string;
  status: RunStatus;
  prompt: string;
  execution_mode: ExecutionMode;
  dag_run_id?: string | null;
  progress_summary: string;
  partial_reply: string;
  final_reply: string;
  error_message?: string | null;
  steer_notes: SteerNote[];
  pending_approvals: string[];
  duration_ms?: number | null;
  heartbeat_at: string;
  started_at?: string | null;
  completed_at?: string | null;
  created_at: string;
  updated_at: string;
}
