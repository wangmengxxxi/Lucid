/** 管家设置内嵌面板：MCP 工具服务热增删改（支持表单添加 & 粘贴 JSON 一键导入）与 Skill 技能管理 */

import React, { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  Code2,
  Edit3,
  Plus,
  Power,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import { lucidApi } from "../api/client";
import { useLucidStore } from "../store/useLucidStore";
import type {
  MCPServerConfigInput,
  MCPServerStatus,
  SkillDetail,
  SkillMeta,
  ToolMetricsReport,
} from "../types/lucid";

function parseKeyValueLines(raw: string): Record<string, string> {
  const result: Record<string, string> = {};
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eqIdx = trimmed.indexOf("=");
    const colonIdx = trimmed.indexOf(":");
    const sepIdx = eqIdx > 0 ? eqIdx : colonIdx;
    if (sepIdx <= 0) continue;
    const k = trimmed.slice(0, sepIdx).trim();
    const v = trimmed.slice(sepIdx + 1).trim();
    if (k) result[k] = v;
  }
  return result;
}

function parseCommandArgs(raw: string): string[] {
  const trimmed = raw.trim();
  if (!trimmed) return [];
  if (trimmed.startsWith("[")) {
    try {
      const arr = JSON.parse(trimmed);
      if (Array.isArray(arr)) return arr.map((x) => String(x));
    } catch {
      // fall through
    }
  }
  if (trimmed.includes("\n")) {
    return trimmed
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
  }
  // 支持带双引号/单引号的参数拆分
  const tokens: string[] = [];
  const regex = /"([^"]*)"|'([^']*)'|(\S+)/g;
  let m: RegExpExecArray | null;
  while ((m = regex.exec(trimmed)) !== null) {
    tokens.push(m[1] ?? m[2] ?? m[3]);
  }
  return tokens;
}

/** 解析 Claude Desktop / Cursor / Lucid 格式的 MCP JSON 配置为标准配置列表 */
function parseImportedMcpJson(raw: string): MCPServerConfigInput[] {
  const parsed = JSON.parse(raw) as Record<string, unknown>;
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("请输入合法的 JSON 对象");
  }

  const normalizeOne = (
    name: string,
    cfg: Record<string, unknown>
  ): MCPServerConfigInput => {
    const cleanName = name.trim().replace(/[^a-zA-Z0-9_-]+/g, "_");
    if (!cleanName) throw new Error("服务名称仅允许英文、数字、下划线或连字符");
    const hasUrl = typeof cfg.url === "string" && cfg.url.trim().length > 0;
    const rawTransport = String(cfg.transport || cfg.type || "").toLowerCase();
    const transport: "stdio" | "streamable_http" =
      rawTransport === "streamable_http" || rawTransport === "http" || rawTransport === "sse" || (hasUrl && !cfg.command)
        ? "streamable_http"
        : "stdio";

    const args = Array.isArray(cfg.args) ? cfg.args.map((x) => String(x)) : [];
    const envObj =
      cfg.env && typeof cfg.env === "object" && !Array.isArray(cfg.env)
        ? Object.fromEntries(
            Object.entries(cfg.env as Record<string, unknown>).map(([k, v]) => [k, String(v)])
          )
        : {};
    const headersObj =
      cfg.headers && typeof cfg.headers === "object" && !Array.isArray(cfg.headers)
        ? Object.fromEntries(
            Object.entries(cfg.headers as Record<string, unknown>).map(([k, v]) => [k, String(v)])
          )
        : {};

    const riskRaw = String(cfg.risk_default || "read_only");
    const risk_default: "read_only" | "write" | "external_side_effect" =
      riskRaw === "write" || riskRaw === "external_side_effect" ? riskRaw : "read_only";

    return {
      name: cleanName,
      enabled: cfg.enabled !== false,
      description: typeof cfg.description === "string" ? cfg.description : "",
      transport,
      command: typeof cfg.command === "string" ? cfg.command.trim() : null,
      args,
      cwd: typeof cfg.cwd === "string" && cfg.cwd.trim() ? cfg.cwd.trim() : null,
      url: hasUrl ? String(cfg.url).trim() : null,
      headers: headersObj,
      env: envObj,
      timeout_sec: typeof cfg.timeout_sec === "number" ? cfg.timeout_sec : 30,
      risk_default,
    };
  };

  // 格式 1 / 2：{ "mcpServers": { ... } } 或 { "servers": { ... } }
  const container =
    (parsed.mcpServers as Record<string, unknown> | undefined) ||
    (parsed.servers as Record<string, unknown> | undefined);
  if (container && typeof container === "object" && !Array.isArray(container)) {
    const entries = Object.entries(container);
    if (!entries.length) throw new Error("mcpServers 对象为空");
    return entries.map(([name, val]) => {
      if (!val || typeof val !== "object" || Array.isArray(val)) {
        throw new Error(`服务 ${name} 配置格式无效`);
      }
      return normalizeOne(name, val as Record<string, unknown>);
    });
  }

  // 格式 3：单服务对象 { "name": "...", "command": "..." }
  if (typeof parsed.name === "string" && (parsed.command || parsed.url)) {
    return [normalizeOne(parsed.name, parsed)];
  }

  // 格式 4：直接键值对映射 { "github": { "command": "npx", ... } }
  const topEntries = Object.entries(parsed).filter(
    ([, v]) => v && typeof v === "object" && !Array.isArray(v)
  );
  if (topEntries.length > 0) {
    return topEntries.map(([name, val]) =>
      normalizeOne(name, val as Record<string, unknown>)
    );
  }

  throw new Error("未识别到有效的 MCP 服务配置，请参考示例格式");
}

const JSON_IMPORT_PLACEHOLDER = `{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "F:/workspace"],
      "description": "本地目录读写服务"
    }
  }
}`;

export const McpSkillsView: React.FC = () => {
  const { pushToast } = useLucidStore();

  const [servers, setServers] = useState<MCPServerStatus[]>([]);
  const [skills, setSkills] = useState<SkillMeta[]>([]);
  const [metrics, setMetrics] = useState<ToolMetricsReport | null>(null);
  const [editingSkill, setEditingSkill] = useState<SkillDetail | null>(null);
  const [skillDraft, setSkillDraft] = useState("");
  const [loading, setLoading] = useState(true);
  const [reloadingMcp, setReloadingMcp] = useState(false);
  const [reloadingSkills, setReloadingSkills] = useState(false);
  const [savingSkill, setSavingSkill] = useState(false);

  // 添加 / 导入 MCP 状态
  const [showAddMcp, setShowAddMcp] = useState(false);
  const [addMode, setAddMode] = useState<"form" | "json">("form");
  const [submittingMcp, setSubmittingMcp] = useState(false);
  const [mcpError, setMcpError] = useState<string | null>(null);
  const [confirmDeleteName, setConfirmDeleteName] = useState<string | null>(null);
  const [jsonDraft, setJsonDraft] = useState("");

  const [mcpForm, setMcpForm] = useState({
    name: "",
    description: "",
    transport: "stdio" as "stdio" | "streamable_http",
    command: "npx",
    argsText: "",
    url: "",
    headersText: "",
    envText: "",
    risk_default: "read_only" as "read_only" | "write" | "external_side_effect",
  });

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [sv, sk, mt] = await Promise.all([
        lucidApi.listMcpServers(),
        lucidApi.listSkills(),
        lucidApi.getToolMetrics(),
      ]);
      setServers(sv);
      setSkills(sk);
      setMetrics(mt);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "加载工具与技能失败");
    } finally {
      setLoading(false);
    }
  }, [pushToast]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleFormAddMcp = async (e: React.FormEvent) => {
    e.preventDefault();
    setMcpError(null);
    const cleanName = mcpForm.name.trim();
    if (!/^[a-zA-Z0-9_-]+$/.test(cleanName)) {
      setMcpError("服务标识仅支持英文、数字、下划线或连字符（例如 github、my_mcp）");
      return;
    }
    if (mcpForm.transport === "stdio" && !mcpForm.command.trim()) {
      setMcpError("stdio 模式必须填写启动命令（例如 npx、uvx 或 python）");
      return;
    }
    if (mcpForm.transport === "streamable_http" && !mcpForm.url.trim()) {
      setMcpError("远程 HTTP 模式必须填写端点 URL");
      return;
    }

    const payload: MCPServerConfigInput = {
      name: cleanName,
      enabled: true,
      description: mcpForm.description.trim(),
      transport: mcpForm.transport,
      command: mcpForm.transport === "stdio" ? mcpForm.command.trim() : null,
      args: mcpForm.transport === "stdio" ? parseCommandArgs(mcpForm.argsText) : [],
      url: mcpForm.transport === "streamable_http" ? mcpForm.url.trim() : null,
      headers:
        mcpForm.transport === "streamable_http"
          ? parseKeyValueLines(mcpForm.headersText)
          : {},
      env: parseKeyValueLines(mcpForm.envText),
      risk_default: mcpForm.risk_default,
    };

    setSubmittingMcp(true);
    try {
      const status = await lucidApi.upsertMcpServer(payload);
      if (status.status === "connected") {
        pushToast("success", `MCP 服务「${status.name}」已热接入（聚合 ${status.tool_count} 个工具）`);
      } else {
        pushToast(
          "warning",
          `已保存「${status.name}」，当前状态：${status.status}${status.last_error ? `（${status.last_error}）` : ""}`
        );
      }
      setShowAddMcp(false);
      setMcpForm({
        name: "",
        description: "",
        transport: "stdio",
        command: "npx",
        argsText: "",
        url: "",
        headersText: "",
        envText: "",
        risk_default: "read_only",
      });
      await loadAll();
    } catch (err) {
      setMcpError(err instanceof Error ? err.message : "添加 MCP 服务失败");
    } finally {
      setSubmittingMcp(false);
    }
  };

  const handleJsonImportMcp = async () => {
    setMcpError(null);
    if (!jsonDraft.trim()) {
      setMcpError("请粘贴 JSON 配置后再导入");
      return;
    }
    let items: MCPServerConfigInput[];
    try {
      items = parseImportedMcpJson(jsonDraft);
    } catch (err) {
      setMcpError(err instanceof Error ? err.message : "JSON 解析失败");
      return;
    }

    setSubmittingMcp(true);
    try {
      let okCount = 0;
      for (const item of items) {
        const res = await lucidApi.upsertMcpServer(item);
        if (res.status === "connected") okCount += 1;
      }
      pushToast(
        "success",
        `已导入 ${items.length} 个 MCP 服务（${okCount} 个已热连接就绪）`
      );
      setJsonDraft("");
      setShowAddMcp(false);
      await loadAll();
    } catch (err) {
      setMcpError(err instanceof Error ? err.message : "导入 MCP 失败");
    } finally {
      setSubmittingMcp(false);
    }
  };

  const handleDeleteMcp = async (name: string) => {
    try {
      await lucidApi.deleteMcpServer(name);
      setConfirmDeleteName(null);
      pushToast("success", `已移除 MCP 服务「${name}」`);
      await loadAll();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "删除 MCP 失败");
    }
  };

  return (
    <div className="space-y-5 pr-8">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="m-0 text-[17px] font-bold tracking-tight">工具服务与专长技能</h2>
          <p className="m-0 text-[12px] text-[var(--text-tertiary)] mt-0.5">
            支持随时手动添加或粘贴 JSON 导入任意标准 MCP 服务，热插拔即刻生效。
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadAll()}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full liquid-pill text-[12px] font-medium text-[var(--text-secondary)] cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          <span>刷新</span>
        </button>
      </div>

      {/* MCP Servers */}
      <section className="space-y-3">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <h3 className="m-0 text-[13.5px] font-bold flex items-center gap-1.5">
            <Wrench className="w-4 h-4 text-[var(--text-primary)]" />
            <span>MCP 服务（{servers.length}）</span>
          </h3>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setMcpError(null);
                setShowAddMcp((v) => !v);
              }}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[11.5px] font-semibold hover:opacity-85 cursor-pointer shadow-sm"
            >
              {showAddMcp ? <X className="w-3 h-3" /> : <Plus className="w-3 h-3" />}
              <span>{showAddMcp ? "收起" : "添加 MCP"}</span>
            </button>
            <button
              type="button"
              disabled={reloadingMcp}
              onClick={async () => {
                setReloadingMcp(true);
                try {
                  const updated = await lucidApi.reloadMcpServers();
                  setServers(updated);
                  pushToast("success", "MCP 服务已热重载");
                } finally {
                  setReloadingMcp(false);
                }
              }}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-full liquid-pill text-[11.5px] font-semibold text-[var(--text-primary)] cursor-pointer"
            >
              <RefreshCw className={`w-3 h-3 ${reloadingMcp ? "animate-spin" : ""}`} />
              <span>热重载</span>
            </button>
          </div>
        </div>

        {/* 新增 / JSON 一键导入 MCP 面板 */}
        <AnimatePresence initial={false}>
          {showAddMcp && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.22 }}
              className="overflow-hidden"
            >
              <div className="rounded-2xl liquid-glass-strong p-4 space-y-3 border border-[var(--divider)]">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <div className="inline-flex p-0.5 rounded-full bg-[var(--accent-soft)] border border-[var(--divider)]">
                    <button
                      type="button"
                      onClick={() => {
                        setAddMode("form");
                        setMcpError(null);
                      }}
                      className={`px-3 py-1 rounded-full text-[11.5px] font-semibold transition-colors cursor-pointer ${
                        addMode === "form"
                          ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                          : "text-[var(--text-secondary)]"
                      }`}
                    >
                      表单配置
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setAddMode("json");
                        setMcpError(null);
                      }}
                      className={`inline-flex items-center gap-1 px-3 py-1 rounded-full text-[11.5px] font-semibold transition-colors cursor-pointer ${
                        addMode === "json"
                          ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                          : "text-[var(--text-secondary)]"
                      }`}
                    >
                      <Code2 className="w-3 h-3" />
                      <span>粘贴 JSON 导入</span>
                    </button>
                  </div>
                  <span className="text-[11px] text-[var(--text-tertiary)]">
                    保存后写入 workspace/mcp_servers.json 并立即热连接
                  </span>
                </div>

                {addMode === "form" ? (
                  <form onSubmit={(e) => void handleFormAddMcp(e)} className="space-y-3">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      <input
                        type="text"
                        value={mcpForm.name}
                        onChange={(e) => setMcpForm((s) => ({ ...s, name: e.target.value }))}
                        placeholder="服务标识（英文，如 github / notion）"
                        className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                      />
                      <select
                        value={mcpForm.transport}
                        onChange={(e) =>
                          setMcpForm((s) => ({
                            ...s,
                            transport: e.target.value as "stdio" | "streamable_http",
                          }))
                        }
                        className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                      >
                        <option value="stdio">本地进程（stdio · npx / uvx / python）</option>
                        <option value="streamable_http">远程服务（Streamable HTTP URL）</option>
                      </select>

                      <input
                        type="text"
                        value={mcpForm.description}
                        onChange={(e) =>
                          setMcpForm((s) => ({ ...s, description: e.target.value }))
                        }
                        placeholder="功能描述（供 AI 路由匹配，如：查询 GitHub PR 与 Issue）"
                        className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                      />
                      <select
                        value={mcpForm.risk_default}
                        onChange={(e) =>
                          setMcpForm((s) => ({
                            ...s,
                            risk_default: e.target.value as
                              | "read_only"
                              | "write"
                              | "external_side_effect",
                          }))
                        }
                        className="rounded-xl px-3 py-1.5 text-[12.5px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                      >
                        <option value="read_only">默认安全等级：只读（自动放行）</option>
                        <option value="write">默认安全等级：本地写入（需人工确认）</option>
                        <option value="external_side_effect">
                          默认安全等级：外部副作用（强制人工拦截）
                        </option>
                      </select>

                      {mcpForm.transport === "stdio" ? (
                        <>
                          <input
                            type="text"
                            value={mcpForm.command}
                            onChange={(e) =>
                              setMcpForm((s) => ({ ...s, command: e.target.value }))
                            }
                            placeholder="启动命令（如 npx / uvx / ${PYTHON}）"
                            className="rounded-xl px-3 py-1.5 font-mono text-[12px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                          />
                          <input
                            type="text"
                            value={mcpForm.argsText}
                            onChange={(e) =>
                              setMcpForm((s) => ({ ...s, argsText: e.target.value }))
                            }
                            placeholder="参数（空格分隔或 JSON 数组，如 -y @modelcontextprotocol/server-github）"
                            className="rounded-xl px-3 py-1.5 font-mono text-[12px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                          />
                        </>
                      ) : (
                        <>
                          <input
                            type="url"
                            value={mcpForm.url}
                            onChange={(e) => setMcpForm((s) => ({ ...s, url: e.target.value }))}
                            placeholder="远程 MCP 端点 URL（https://...）"
                            className="sm:col-span-2 rounded-xl px-3 py-1.5 font-mono text-[12px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                          />
                          <textarea
                            rows={2}
                            value={mcpForm.headersText}
                            onChange={(e) =>
                              setMcpForm((s) => ({ ...s, headersText: e.target.value }))
                            }
                            placeholder="可选 HTTP 请求头（每行一条，如 Authorization=Bearer ${MY_TOKEN}）"
                            className="sm:col-span-2 rounded-xl px-3 py-1.5 font-mono text-[12px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                          />
                        </>
                      )}

                      <textarea
                        rows={2}
                        value={mcpForm.envText}
                        onChange={(e) => setMcpForm((s) => ({ ...s, envText: e.target.value }))}
                        placeholder="可选环境变量白名单（每行 KEY=VALUE，推荐写 GITHUB_TOKEN=${GITHUB_TOKEN} 引用 .env）"
                        className="sm:col-span-2 rounded-xl px-3 py-1.5 font-mono text-[12px] bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)]"
                      />
                    </div>

                    {mcpError && (
                      <div className="rounded-xl bg-rose-500/12 border border-rose-500/25 px-3 py-2 text-[12px] text-rose-600 dark:text-rose-300">
                        {mcpError}
                      </div>
                    )}

                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        onClick={() => setShowAddMcp(false)}
                        className="px-3.5 py-1.5 rounded-full liquid-pill text-[12px] cursor-pointer"
                      >
                        取消
                      </button>
                      <button
                        type="submit"
                        disabled={submittingMcp}
                        className="px-4 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 disabled:opacity-50 cursor-pointer"
                      >
                        {submittingMcp ? "热连接中…" : "保存并热接入"}
                      </button>
                    </div>
                  </form>
                ) : (
                  <div className="space-y-3">
                    <div className="text-[11.5px] text-[var(--text-secondary)]">
                      兼容 Claude Desktop / Cursor / Windsurf 的{" "}
                      <code className="font-mono">mcpServers</code> JSON，直接粘贴即可批量导入并热加载：
                    </div>
                    <textarea
                      rows={7}
                      value={jsonDraft}
                      onChange={(e) => setJsonDraft(e.target.value)}
                      placeholder={JSON_IMPORT_PLACEHOLDER}
                      spellCheck={false}
                      className="w-full rounded-xl p-3 font-mono text-[12px] leading-relaxed bg-[var(--code-bg)] border border-[var(--code-border)] text-[var(--text-primary)] resize-y"
                    />

                    {mcpError && (
                      <div className="rounded-xl bg-rose-500/12 border border-rose-500/25 px-3 py-2 text-[12px] text-rose-600 dark:text-rose-300">
                        {mcpError}
                      </div>
                    )}

                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        onClick={() => setShowAddMcp(false)}
                        className="px-3.5 py-1.5 rounded-full liquid-pill text-[12px] cursor-pointer"
                      >
                        取消
                      </button>
                      <button
                        type="button"
                        disabled={submittingMcp}
                        onClick={() => void handleJsonImportMcp()}
                        className="px-4 py-1.5 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[12px] font-semibold hover:opacity-85 disabled:opacity-50 cursor-pointer"
                      >
                        {submittingMcp ? "导入并连接中…" : "一键导入并热加载"}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* 已配置 MCP 列表 */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          {servers.map((srv) => {
            const confirming = confirmDeleteName === srv.name;
            return (
              <div
                key={srv.name}
                className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${
                        srv.status === "connected"
                          ? "bg-emerald-500"
                          : srv.status === "disabled"
                          ? "bg-zinc-400"
                          : "bg-rose-500"
                      }`}
                    />
                    <span className="font-semibold text-[13.5px] truncate">{srv.name}</span>
                    <span className="text-[11px] font-mono text-[var(--text-tertiary)] shrink-0">
                      {srv.tool_count} 工具
                    </span>
                  </div>

                  <div className="flex items-center gap-1 shrink-0">
                    {confirming ? (
                      <>
                        <button
                          type="button"
                          onClick={() => void handleDeleteMcp(srv.name)}
                          className="px-2 py-1 rounded-full bg-rose-500 text-white text-[10.5px] font-semibold cursor-pointer"
                        >
                          确认移除
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteName(null)}
                          className="px-2 py-1 rounded-full liquid-pill text-[10.5px] cursor-pointer"
                        >
                          取消
                        </button>
                      </>
                    ) : (
                      <>
                        <button
                          type="button"
                          onClick={async () => {
                            await lucidApi.toggleMcpServer(srv.name, !srv.enabled);
                            pushToast("success", `${srv.name} 已${srv.enabled ? "停用" : "启用"}`);
                            void loadAll();
                          }}
                          className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-[11px] font-semibold cursor-pointer ${
                            srv.enabled
                              ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                              : "bg-black/5 dark:bg-white/10 text-[var(--text-tertiary)]"
                          }`}
                        >
                          <Power className="w-3 h-3" />
                          <span>{srv.enabled ? "已启用" : "已停用"}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteName(srv.name)}
                          className="p-1.5 rounded-full text-[var(--text-tertiary)] hover:text-rose-500 hover:bg-rose-500/10 transition-colors cursor-pointer"
                          title="移除此 MCP 服务"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </>
                    )}
                  </div>
                </div>
                <p className="m-0 text-[12px] text-[var(--text-secondary)]">
                  {srv.description || "外部 MCP 工具服务"}
                </p>
                {srv.last_error && (
                  <div className="text-[11px] font-mono text-rose-500 truncate" title={srv.last_error}>
                    {srv.last_error}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* Skills */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="m-0 text-[13.5px] font-bold flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-[var(--text-primary)]" />
            <span>专长技能（{skills.length}）</span>
          </h3>
          <button
            type="button"
            disabled={reloadingSkills}
            onClick={async () => {
              setReloadingSkills(true);
              try {
                const updated = await lucidApi.reloadSkills();
                setSkills(updated);
                pushToast("success", "已重新扫描技能目录");
              } finally {
                setReloadingSkills(false);
              }
            }}
            className="inline-flex items-center gap-1 px-3 py-1 rounded-full liquid-pill text-[11.5px] font-semibold text-[var(--text-primary)] cursor-pointer"
          >
            <RefreshCw className={`w-3 h-3 ${reloadingSkills ? "animate-spin" : ""}`} />
            <span>热扫描</span>
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="space-y-2">
            {skills.map((sk) => (
              <div
                key={sk.name}
                className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[13.5px]">{sk.name}</span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={async () => {
                        await lucidApi.updateSkill(sk.name, { enabled: !sk.enabled });
                        void loadAll();
                      }}
                      className={`px-2 py-0.5 rounded-full text-[11px] font-semibold cursor-pointer ${
                        sk.enabled
                          ? "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300"
                          : "bg-black/5 dark:bg-white/10 text-[var(--text-tertiary)]"
                      }`}
                    >
                      {sk.enabled ? "启用" : "禁用"}
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        const detail = await lucidApi.getSkillDetail(sk.name);
                        setEditingSkill(detail);
                        setSkillDraft(detail.content);
                      }}
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[var(--accent-soft)] text-[var(--text-primary)] text-[11px] font-semibold cursor-pointer"
                    >
                      <Edit3 className="w-3 h-3" />
                      <span>编辑</span>
                    </button>
                  </div>
                </div>
                <p className="m-0 text-[12px] text-[var(--text-secondary)]">{sk.description}</p>
              </div>
            ))}
          </div>

          <div className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 flex flex-col gap-2 min-h-[240px]">
            {editingSkill ? (
              <>
                <div className="flex items-center justify-between">
                  <span className="text-[12.5px] font-semibold">{editingSkill.name} / SKILL.md</span>
                  <button
                    type="button"
                    disabled={savingSkill}
                    onClick={async () => {
                      setSavingSkill(true);
                      try {
                        const updated = await lucidApi.updateSkill(editingSkill.name, {
                          content: skillDraft,
                        });
                        setEditingSkill(updated);
                        pushToast("success", "技能已保存");
                        void loadAll();
                      } finally {
                        setSavingSkill(false);
                      }
                    }}
                    className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-[var(--accent)] text-[var(--accent-fg)] text-[11.5px] font-semibold cursor-pointer"
                  >
                    <Save className="w-3 h-3" />
                    <span>{savingSkill ? "保存中…" : "保存"}</span>
                  </button>
                </div>
                <textarea
                  value={skillDraft}
                  onChange={(e) => setSkillDraft(e.target.value)}
                  rows={10}
                  className="flex-1 w-full rounded-xl p-2.5 font-mono text-[11.5px] bg-[var(--code-bg)] border border-[var(--code-border)] resize-y"
                />
              </>
            ) : (
              <div className="flex-1 flex items-center justify-center text-[12px] text-[var(--text-tertiary)]">
                点左侧技能「编辑」即可在线修改 SKILL.md
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Metrics */}
      {metrics && metrics.tools.length > 0 && (
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="m-0 text-[13.5px] font-bold flex items-center gap-1.5">
              <Activity className="w-4 h-4 text-[var(--text-primary)]" />
              <span>调用可靠性统计</span>
            </h3>
            <span className="text-[11.5px] text-[var(--text-tertiary)]">
              总计 {metrics.total_tool_calls} 次 · 成功率{" "}
              {(metrics.overall_success_rate * 100).toFixed(1)}%
            </span>
          </div>
          <div className="rounded-2xl bg-[var(--glass-surface-subtle)] border border-[var(--divider)] p-3.5 space-y-2">
            {metrics.tools.map((t) => (
              <div key={t.tool_name} className="flex items-center justify-between text-[12px]">
                <span className="font-mono">{t.tool_name}</span>
                <span className="text-[var(--text-tertiary)] font-mono">
                  {t.success_calls}/{t.total_calls} · {Math.round(t.avg_duration_ms)}ms
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
};
