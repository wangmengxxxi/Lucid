# Lucid

> **明晰、透明、常驻本地的个人主动式 AI 管家**

**Lucid** 是一个完全运行在你本地设备上的个人 AI 助手项目。它以 **Python 后台常驻服务** 为核心大脑，通过 **MCP（Model Context Protocol）** 接入邮件、网络搜索、本地 Codex 代码审查等真实工具，并配合 **Web → Tauri 2（Rust 桌面外壳）** 提供常驻客户端体验。

## 核心设计理念：三层透明可控

区别于“黑盒全自动执行”或“关掉终端就失联”的传统 Agent，Lucid 将**透明可观测**作为第一设计原则：

1. **行动透明（Observable Execution）**：每一轮思考、记忆召回、MCP 工具调用参数与返回结果，均以结构化事件流实时可见、可回溯。
2. **记忆透明（Inspectable Memory）**：长期画像、联系人/项目事实、历史情景记忆与大内容引用全部存储在本地（Markdown + PostgreSQL），人类随时可查看、编辑、锁定、裁决冲突与删除。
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
- [x] Phase 3：四层长短期记忆系统（`profile.md` + PG `facts`/`episodes` 权威分级与冲突裁决 + `pg_trgm`/`pgvector` 混合检索降级 + 全量消息解耦 + L0-L3 渐进压缩 + Artifact 大引用）
- [x] Phase 4A：动态 DAG 多 Agent 编排 + 多 Skill 显式预装 + 多 MCP 最小权限沙盒（主管家自升维 + 显式 `execution_mode`、Kahn 无环校验、`asyncio` 并发调度、条件跳过与有界局部 Replan、`lucid_dag_runs` 回放）
- [x] Phase 4B：HITL 风险审批门控（PG 显式状态机 + `approve / edit_and_approve / reject` + Schema 二次校验 + 记忆冲突警示 + DAG 节点级恢复）+ 主动心跳定时调度器（零依赖 5 段 Cron + `misfire_policy` + 任务专属会话与独立执行链路）+ Windows 原生桌面通知（`winotify`）
- [x] Phase 5：本地 Web 控制台（Codex 黑白极简对话工作台 + 高质感瓷白/曜石黑液态玻璃 + 蔚来 NOMI 动态眨眼头像 + 透明审计条与 Lucid Trace 审计台 + 全链路文件上传 + 热插拔添加/JSON导入 MCP + 悬浮「管家设置」弹窗）
- [x] Phase 5B：后台长任务引擎（PG `lucid_runs` 持久化 + `RunManager` 解耦后台执行与 WebSocket + 刷新/切会话无缝重连 + 多会话并发后台执行 + 运行中「追加引导」与安全取消 + 重启自愈与 DAG 节点级断点续跑 + 长任务完成桌面弹窗）
- [x] Phase 5C：安全加固 + 记忆冲突深度治理 + 量化评测基准（Host/Origin/Bearer Token 边界 + MCP 环境变量/Shell/SSRF 隔离 + 跨键/跨 L2 画像冲突检测与一键记忆体检 + 四大维度可复现量化 Eval 套件与基准报表）
- [ ] Phase 6：Tauri 2（Rust）桌面客户端封装（原生文件夹挂载安全读写 + 系统托盘常驻 + 全局快捷键 + 后端托管）

## 量化评测基准摘要（详见 [BENCHMARKS.md](./BENCHMARKS.md)）

| 核心维度 | 实测量化指标 |
| :--- | :--- |
| **四层记忆与冲突治理** | L3 精确事实 & 置顶常驻规则召回 **100% (10/10)** · L4 演进链 Top-1 **100% (4/4)** · 闲聊误召回 **0.0% (0/10)** · 噪音拦截 4/4 & 跨键/L2 冲突检出 2/2 |
| **16 轮对话 L0→L1→L2 压缩** | 工作上下文 Token 从 `14,710` 逐级降至 L0 `4,428 (-69.9%)` → L0+L1 `1,980 (-86.5%)` → 全管线 `820`（**总计节省 94.4%**），前端历史 100% 完整 |
| **Artifact 大信息归档** | 80,365 字原始大输出归档为 3,889 字引用卡片（**减容 95.2%**），深处缺陷行精准定位 **100% (3/3)** |
| **动态 DAG 并发 & 断点续跑** | Kahn 非法拓扑拦截 **7/7** · 最小权限零越权 **5/5** · 3 路扇出 **2.57×** / 5 节点菱形 **2.16×** 并发加速 · 崩溃续跑已完成节点重跑 **0/3**（**9.62×** 恢复提速） |
| **高负载工具路由 & 真模型决策** | 31→15 工具池剪枝 **-51.6%** 下 Recall@15 **100% (20/20)**（均值 `0.392ms`）；`deepseek-chat` 20 用例首轮准确率 **95.0% (19/20)**，闲聊零误调 **4/4**，高危 `send_email` 零误触 **2/2**（P50 `827ms`） |

## 后端快速启动（完整闭环）

```powershell
cd backend
# 1. 复制 .env.example 为 .env，填入 PostgreSQL 连接串与模型 API Key
# 2. 运行全部单元测试与 PostgreSQL 16 集成测试（57 项）
.\.venv\Scripts\python.exe -m pytest -v
# 3. 一键运行统一量化评测套件（离线零费用 / --live 含真实大模型端到端基准）
.\.venv\Scripts\python.exe tests\eval\run_all_evals.py --offline
.\.venv\Scripts\python.exe tests\eval\run_all_evals.py --live
# 4. 启动本地常驻服务（首次启动自动初始化数据库、pg_trgm/pgvector 扩展、默认 MCP/Skill、核心画像与主动心跳协程）
.\.venv\Scripts\python.exe -m lucid.main
```

启动后可访问 Swagger 文档 `http://127.0.0.1:8765/docs`，当前已开放核心接口：
- `GET /api/health` — 健康检查与 PG 实时连通状态
- `POST / GET / DELETE /api/sessions`（支持 `session_type=chat|task` 分区）& `GET /api/sessions/{session_id}/messages` — 多会话管理与独立全量历史消息
- `POST /api/sessions/{session_id}/chat` & `WS /api/ws/{session_id}` — 同步/流式对话（支持 `execution_mode=auto|direct|dag`）
- `GET /api/dags` & `GET /api/dags/{dag_run_id}` & `POST /api/dags/plan-preview` — 动态 DAG 执行轨迹回放与 Planner 预览
- `GET /api/runs` & `GET /api/runs/{run_id}` & `POST /api/runs/{run_id}/steer|cancel|resume` — 后台长任务状态快照、运行中插话纠偏、安全停止与断点续跑
- `GET /api/approvals` & `GET /api/approvals/{approval_id}` & `POST /api/approvals/{approval_id}/resolve` — 全局 HITL 审批收件箱与三态裁决（含 `edit_and_approve`）
- `GET / POST / PATCH / DELETE /api/tasks` & `POST /api/tasks/{task_id}/trigger` & `POST /api/tasks/tick` — 主动定时任务（`once/interval/cron` + `misfire_policy`）管理与调试触发
- `GET /api/sessions/{session_id}/events` & `GET /api/runs/{run_id}/events` — 全链路透明审计回放
- `GET / POST / PATCH / DELETE /api/mcp/servers` & `POST /api/mcp/reload` — MCP 声明式热管理与状态监控
- `GET / PATCH /api/skills` & `POST /api/skills/reload` — 渐进式 Skill（`SKILL.md`）查看、在线编辑与热扫描
- `GET / PUT /api/memories/profile` — 核心常驻画像（`profile.md`）查看与在线编辑
- `GET / POST / PATCH / DELETE /api/memories/facts` — L3 精确事实增删改与防覆写锁定
- `GET /api/memories/conflicts` & `POST /api/memories/conflicts/{fact_id}/resolve` — 记忆冲突提案审核与三选一裁决
- `GET / POST / PATCH / DELETE /api/memories/episodes` & `GET /api/memories/search` — L4 情景记忆管理与混合检索调试
- `GET /api/memories/artifacts` & `GET /api/memories/artifacts/{artifact_id}` & `POST /api/memories/artifacts/{artifact_id}/pin` — 大输出引用透明查阅与置顶保护
- `GET /api/memories/revisions` & `GET /api/memories/stats` & `GET /api/memories/audit` & `POST /api/memories/consolidate/{session_id}` — 修订审计、记忆统计、一键记忆体检与手动提炼
- `GET /api/metrics/tools` — 基于 PG 审计表的工具调用次数、成功率与平均耗时实时报表

## 前端 Web 控制台快速启动（Phase 5）

```powershell
# 终端 1：启动后端服务（监听 http://127.0.0.1:8765）
cd backend
.\.venv\Scripts\python.exe -m lucid.main

# 终端 2：启动本地 Web 控制台（监听 http://127.0.0.1:5173，自动代理 /api 与 WebSocket 至 8765）
cd frontend
npm install
npm run dev
```

浏览器打开 `http://127.0.0.1:5173/` 即可体验：
- **Codex 黑白极简质感（默认瓷白宣纸浅色 + 一键曜石纯黑深色）**：高反差墨黑/月白液态玻璃交互，保留细腻毛玻璃质感与液态水银思考光球、银霜扫光、呼吸流光边框与黑白流光 DAG 动效；
- **「透明审计 · Lucid Trace」核心体验**：顶栏常驻「透明审计」计数胶囊；每条 AI 回复上方内联展示单行透明审计摘要（步数/耗时/工具/记忆/协作/拦截），点击原地展开明细，点击「完整审计 ›」滑出右侧透明审计台（含 4 宫格指标卡、分类快筛与脱敏审计 JSON 导出）；
- **全链路文件上传**：支持点击回形针、全窗口拖拽与 `Ctrl+V` 粘贴上传代码/文档/日志/图片，文本自动归档为可审计证据，点击附件药丸即可侧滑查阅原文；
- **对话直控一切 + 悬浮「管家设置」弹窗**：内部自动决策编排，自然语言直接安排定时提醒与记忆更新，敏感操作内嵌表单式确认卡片，低频管理统一收纳于左下角「管家设置」弹窗。
