# Lucid

> **明晰、透明、常驻本地的个人主动式 AI 管家**

**Lucid** 是一个完全运行在你本地设备上的个人 AI 助手项目。它以 **Python 后台常驻服务** 为核心大脑，通过 **MCP（Model Context Protocol）** 接入邮件、网络搜索、本地 Codex 代码审查等真实工具，并配合 **Web → Tauri 2（Rust 桌面外壳）** 提供常驻客户端体验。

## 核心设计理念：三层透明可控

区别于“黑盒全自动执行”或“关掉终端就失联”的传统 Agent，Lucid 将**透明可观测**作为第一设计原则：

1. **行动透明（Observable Execution）**：每一轮思考、记忆召回、MCP 工具调用参数与返回结果，均以结构化事件流实时可见、可回溯。
2. **记忆透明（Inspectable Memory）**：长期画像、联系人/项目事实、历史情景记忆全部存储在本地（Markdown + SQLite），人类随时可查看、编辑、删除。
3. **控制透明（Controllable Autonomy）**：只读任务（如定时搜资料、下午三点让 Codex 做只读代码审查）静默执行并主动推送结果；外部副作用动作（如发邮件、修改代码、删除任务）触发人工确认后再放行。

## 技术选型总览

| 层次 | 技术栈 | 职责 |
| :--- | :--- | :--- |
| **后端引擎** | Python 3.11+ / FastAPI / WebSocket / LangGraph | 本地常驻守护进程、对话编排、状态持久化、接口推送 |
| **外部扩展** | MCP (`langchain-mcp-adapters` / `mcp`) | 即插即用接入搜索、邮箱、Codex CLI 等本地与外部服务 |
| **记忆与持久化** | PostgreSQL (`psycopg` + `pgvector`) + 本地 Markdown | 对话 Checkpoint、四层记忆（精确事实 + 混合检索）、定时任务与透明审计事件 |
| **定时主动** | 后台异步心跳协程 + `winotify` | 定时/循环/Cron 唤醒 Agent 执行任务 + Windows 桌面通知 |
| **前端与客户端** | React + Tailwind（先本地 Web，后套 **Tauri 2 / Rust** 外壳） | 聊天、实时透明监控时间轴、记忆笔记本、系统托盘与全局快捷键 |

## 当前进度

- [x] 项目定名（Lucid）与总体规划定稿
- [x] Phase 0：Python 后端基础骨架搭建（强类型配置、PostgreSQL 配置、透明事件契约、FastAPI 启动与单元测试）
- [x] Phase 1：核心对话大脑 + 透明事件流（PG 16 自动建库/连接池、`AsyncPostgresSaver`、WebSocket 流式对话与审计回放）
- [x] Phase 2：原生 MCP 接入（搜索 / 邮件 / Codex / Claude Code / Antigravity 本地 MCP + 可选 Playwright 浏览器模板）+ 渐进式 Skill 机制 + 工具路由与并发执行 + 成功率指标与评测集
- [ ] Phase 3：四层长短期记忆系统（PostgreSQL + pgvector 混合检索）
- [ ] Phase 4：多 Agent DAG 编排 + 主动心跳调度 + 审批门控（HITL）+ 桌面通知
- [ ] Phase 5：本地 Web 控制台
- [ ] Phase 6：Tauri 2（Rust）桌面客户端封装

## 后端快速启动（Phase 2）

```powershell
cd backend
# 1. 复制 .env.example 为 .env，填入 PostgreSQL 连接串与模型 API Key
# 2. 运行全部单元测试（含真实 stdio FastMCP 故障隔离与并发验证）
.\.venv\Scripts\python.exe -m pytest -v
# 3. 运行多 MCP + 多 Skill 路由准确率评测（直连配置的模型）
.\.venv\Scripts\python.exe tests\eval\eval_tool_routing.py
# 4. 启动本地常驻服务（首次启动自动初始化数据库、默认 4 组本地 MCP 与 2 个示例 Skill）
.\.venv\Scripts\python.exe -m lucid.main
```

启动后可访问 Swagger 文档 `http://127.0.0.1:8765/docs`，当前已开放核心接口：
- `GET /api/health` — 健康检查与 PG 实时连通状态
- `POST / GET / DELETE /api/sessions` & `GET /api/sessions/{session_id}/messages` — 多会话管理与历史消息
- `POST /api/sessions/{session_id}/chat` & `WS /api/ws/{session_id}` — 同步调试与双向实时流式对话
- `GET /api/sessions/{session_id}/events` & `GET /api/runs/{run_id}/events` — 全链路透明审计回放
- `GET / POST / PATCH / DELETE /api/mcp/servers` & `POST /api/mcp/reload` — MCP 声明式热管理与状态监控
- `GET / PATCH /api/skills` & `POST /api/skills/reload` — 渐进式 Skill（`SKILL.md`）查看、在线编辑与热扫描
- `GET /api/metrics/tools` — 基于 PG 审计表的工具调用次数、成功率与平均耗时实时报表
