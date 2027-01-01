<div align="center">

<img src="./assets/logo.svg" alt="Lucid Logo" width="84" height="84" />

# Lucid

**可观测多 Agent 任务编排系统（Agent Harness）· 默认嵌入式 SQLite，可选 PostgreSQL 双后端**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./backend)
[![FastAPI + LangGraph](https://img.shields.io/badge/Engine-FastAPI%20%2B%20LangGraph-009688?style=flat-square)](./backend/lucid/core)
[![SQLite WAL + FTS5 + sqlite-vec](https://img.shields.io/badge/Storage-SQLite%20(WAL%2FFTS5%2Fvec)%20%7C%20PG16-003B57?style=flat-square&logo=sqlite&logoColor=white)](./backend/lucid/memory)
[![React 19 + TypeScript](https://img.shields.io/badge/Web-React%2019%20%2B%20TypeScript-0F172A?style=flat-square&logo=react&logoColor=61DAFB)](./frontend)
[![Tauri 2 + Rust](https://img.shields.io/badge/Desktop-Tauri%202%20%2B%20Rust-FFC131?style=flat-square&logo=tauri&logoColor=black)](./desktop)
[![Tests & Eval](https://img.shields.io/badge/Tests-73%20pytest%20(%2B4%20PG)%20%7C%20344%20Eval-16A34A?style=flat-square)](./BENCHMARKS.md)

[项目概述](#项目概述) · [系统架构](#系统架构) · [核心能力与当前实现](#核心能力与当前实现) · [关键机制说明](#关键机制说明) · [执行与可靠性边界](#执行与可靠性边界) · [评测与测试口径](#评测与测试口径) · [快速开始](#快速开始)

</div>

---

## 项目概述

**Lucid** 是一个运行在本地设备上的 Multi-Agent 编排系统与个人 AI 助手。后端基于 **Python 3.11 + FastAPI + LangGraph** 实现常驻运行内核，**默认使用零依赖嵌入式 SQLite（`WAL` + `FTS5` + `sqlite-vec`）单文件落盘 `workspace/lucid.db`**，同时通过 `Protocol` 仓储抽象保留 **PostgreSQL 16（`pg_trgm` / `pgvector`）** 服务端模式按配置无缝切换；工具层接入内置 DeepSeek 检索/OCR、Word/PDF/Markdown 编撰、原生 **MCP（Model Context Protocol）** 与渐进式 **Skill（`SKILL.md`）**；前端采用 **React 19 + TypeScript** 提供 Web 控制台，并通过 **Tauri 2（Rust）** 封装为 Windows 桌面应用。

项目围绕 **可观测的执行链路、有界防失控护栏、受控的工具边界、可治理的长期记忆与可恢复的多 Agent 协作** 展开工程落地：每一次记忆召回、工具路由、上下文压缩、护栏熔断、子 Agent 并发调度、真实 Token/成本计量与高危审批拦截均以强类型事件持久化落库，支持实时回放、脱敏导出与节点级断点续跑，并配套 **344 样本**自动化量化评测套件持续回归。

<p align="center">
  <img src="./assets/screenshots/01-workspace-overview.png" alt="Lucid 主工作台与执行追踪面板" width="100%" />
  <br />
  <sub>▲ 主工作台与执行追踪面板：左侧按本地项目文件夹分组管理会话，中间展示结构化回复与执行摘要条，右侧展示本次运行的统计指标与结构化事件时间轴</sub>
</p>

---

## 系统架构

<p align="center">
  <img src="./assets/architecture.png" alt="Lucid 系统架构总览" width="100%" />
  <br />
  <sub>▲ 五层架构总览（矢量源文件见 <a href="./assets/architecture.svg">assets/architecture.svg</a>）</sub>
</p>

---

## 核心能力与当前实现

| 能力模块 | 当前实现 |
| :--- | :--- |
| **状态图对话引擎** | LangGraph `START → agent_node → tools_node → agent_node` 循环；默认 `AsyncSqliteSaver`（可选 `AsyncPostgresSaver`）持久化 Checkpoint，独立表 `lucid_messages` 保留 100% 原始历史 |
| **Agent Harness 护栏与计量** | `AgentLoopGuard` 内置 4 道有界护栏（步数上限剥离工具优雅收敛、同参 Doom-Loop 纠偏/熔断、连续报错停止、真实 Token 预算控制）；`RunUsageTracker` 采集上游真实 `usage_metadata` / 缓存命中 / 估算成本，异常中断自动补齐悬空 `tool_calls` |
| **双后端持久化底座** | 9 大仓储统一基于 `Protocol` 抽象：默认嵌入式 **SQLite**（`WAL`、`busy_timeout=10000`、写锁 + `BEGIN IMMEDIATE` 原子事务、Checkpointer 独立连接防嵌套冲突）零依赖落盘 `workspace/lucid.db`；设置 `LUCID_DATABASE_URL=postgresql://...` 即可零业务改动切至 PostgreSQL 16 |
| **内置检索与文档工具** | 接入 DeepSeek 原生 Tool APIs（`web_search` / `web_fetch` / `ocr_document`，对应 `/v1/tools/*`）与 Word / PDF / Markdown 读写编撰工具（PDF 内存渲染 + 中文字体子集嵌入），生成文件经 `/api/files/` 下载胶囊一键导出 |
| **后台长任务解耦** | `RunManager` 将 Agent 后台协程与 WebSocket 连接解耦，状态落盘 `lucid_runs`；支持断线重连、多会话并发、运行中插话纠偏（`steer`）、安全取消与重启自愈 |
| **动态 DAG 编排** | 复杂任务由 `DAGPlanner` 生成 `TaskPlan`，经 Kahn 算法静态校验后由 `asyncio` 并发调度隔离上下文的 `SubagentRunner`，结果写入共享黑板并持久化 `lucid_dag_runs` |
| **工具路由剪枝** | `ToolRouter` 根据当前查询语义与核心固定工具将多 MCP 候选池动态裁剪至 Top-K（离线 `36 → 15` 剪枝 `-58.3%`，Recall@15 `100%`，`0.54ms`；`deepseek-chat` 实测 `58/60`，闲聊与高危 `send_email` 零误触） |
| **HITL 审批门控** | `ApprovalGuard` 按 `READ_ONLY / WRITE / EXTERNAL_SIDE_EFFECT` 分级拦截；高危操作落库 `lucid_approvals`，支持批准、改参二次校验后批准与拒绝，且并发 DAG 中同层只读分支零阻塞 |
| **四层分层记忆** | L1 工作记忆（四级压缩 `-94%` Token）+ L2 本地 `profile.md`（全局准则）+ L3 `lucid_facts`（精确事实、版本修订与冲突裁决）+ L4 `lucid_episodes`（SQLite `FTS5` 2-gram BM25 + `sqlite-vec` cosine / PG `pg_trgm` + `pgvector` 混合检索）+ `Artifact` 大输出归档 |
| **项目级记忆隔离** | 绑定本地文件夹后按规范化路径派生 `memory_scope`（`project:<name>_<hash>`）；对话融合 `[当前项目, global]` 并隔离其他项目，联系人自动归全局，全局 `locked=True` 事实受权威保护 |
| **原生 MCP 与技能** | 独立连接池管理多 MCP Server（stdio / Streamable HTTP），内置 6 层沙盒防护、连续失败熔断与热重载；支持 `SKILL.md` 渐进式按需加载与 DAG 子节点显式预装 |
| **本地工作区沙盒** | 会话级挂载本地目录，提供 `list / read / search / write` 四个工具与右侧目录树预览；基于 `Path.resolve().relative_to` 防穿越并禁读 `.env`，写入操作强制走 HITL 审批 |
| **结构化行为审计** | 强类型 `LucidEvent`（14 类事件，按 `run_id`/`parent_run_id`/`node_id` 串联）经异步 `EventBus`（慢消费背压丢旧帧）与递归脱敏落盘 SQLite / PG `lucid_audit_events`，提供实时回放、JSON 导出与 `/api/metrics/tools`、`/api/metrics/harness` 聚合统计 |
| **在线模型切换 & 调度** | `LLMConfigService` 支持多组 OpenAI 兼容模型配置持久化、脱敏展示、连通测试与零重启热切换；`HeartbeatScheduler` 提供零依赖 5 段 Cron 定时唤醒与 `winotify` 系统通知 |
| **桌面客户端封装** | Tauri 2（Rust）Windows 桌面壳：单实例唤醒、关窗最小化系统托盘、全局快捷键（`Alt+Space` / `Ctrl+Shift+L`），启动自动探活并无窗口托管本地 Python 后端（零 PostgreSQL 依赖） |

---

## 关键机制说明

### 1. 动态 DAG 多 Agent 并发编排与断点续跑

单轮 ReAct 在处理多源调研、并行代码审计等任务时容易串行耗时过长或上下文互相污染。Lucid 支持主管家按复杂度自动升维（或显式指定 `execution_mode=dag`）进入动态 DAG 调度器（`lucid/core/planner.py`、`dag_executor.py`、`subagent.py`）：

1. **静态拓扑校验**：Planner 输出强类型 `TaskPlan` 后，先经 **Kahn 算法**验证无环性，拦截自环、多节点环、超出节点/深度上限以及不存在的 `depends_on` / `input_refs` 幻觉引用。
2. **最小权限与上下文隔离**：`asyncio` 调度器并发拉起入度为 0 的节点。每个 `SubagentRunner` 拥有独立消息栈，仅获得节点 `tool_scopes` 白名单内工具（永久禁止 `upsert_fact`、`delete_fact`、`delegate_dag_plan` 与修改定时任务），并按需预装多份 `SKILL.md` 规范。
3. **黑板通信与动态控制**：子节点完成后将精炼摘要与完整输出 `artifact_id` 写入共享黑板；支持基于上游标志位的无 `eval` 条件跳过（如 `n1.high_risk_count==0`）和带 `max_replans` 上限的局部重规划。
4. **节点级断点续跑**：完整 DAG 计划、节点状态与黑板实时落盘至 `lucid_dag_runs`。中断恢复或审批恢复时，直接复用所有 `SUCCEEDED` 节点产物，仅调度未完成分支，并全链路保持所属会话的 `memory_scope` 与 `workspace_path`。

<p align="center">
  <img src="./assets/screenshots/02-dag-collaboration.png" alt="4 节点并发 DAG 执行拓扑与单节点审计详情" width="100%" />
  <br />
  <sub>▲ 4 节点并发 DAG 执行视图：3 路只读子 Agent 并行完成专项核查后汇聚至第 4 节点输出报告；右侧抽屉展示单节点目标、中文结论摘要与实际调用的工具列表</sub>
</p>

---

### 2. 风险分级 HITL 审批与工作区写入拦截

为避免副作用操作失控，同时防止整图冻结拖慢并行任务，`ApprovalGuard`（`lucid/core/guard.py`）与 `ApprovalService`（`lucid/service/approval_service.py`）实现了独立的数据库持久化审批状态机：

- **执行前拦截**：命中 `WRITE` 或 `EXTERNAL_SIDE_EFFECT` 风险等级的工具时，拦截器将原始入参、风险说明和过期时间写入 `lucid_approvals`，并向模型返回占位 `ToolMessage` 阻止重复重试；同层只读工具与并行 DAG 分支不受阻塞。
- **改参二次校验与原子防重放**：前端内嵌表单支持 `approve`、`edit_and_approve`（修改后的参数必须通过目标工具原装 Pydantic `args_schema` 校验）与 `reject`；真正放行前先在数据库中执行 `claim_pending` 原子抢占（SQLite `BEGIN IMMEDIATE` + `UPDATE ... RETURNING *` / PG 行锁），确保并发双击仅执行一次。
- **作用域联动冲突预警**：拦截高危调用时，自动检索 `[memory_scope, "global"]` 下的待裁决记忆冲突；若工具入参命中冲突实体或旧/新值，立即在审批卡片中挂载冲突提示，避免按过时或矛盾参数落盘。

<p align="center">
  <img src="./assets/screenshots/03-hitl-approval-workspace.png" alt="HITL 表单式审批拦截与本地工作区目录预览" width="100%" />
  <br />
  <sub>▲ 中间：`write_workspace_file` 被拦截为待确认卡片，自动挂载关联记忆冲突警示并提供三态裁决；右侧：会话绑定的本地项目目录树与源码只读预览</sub>
</p>

---

### 3. 四层记忆、上下文压缩与项目级隔离

Lucid 将「会话历史展示」「模型送模窗口」和「长期结构化记忆」解耦管理（`lucid/memory/`）：

- **L1 短期工作记忆与四级压缩**：`lucid_messages` 持久化全量原始消息；每次调用模型前，送模视图按 **L0 大输出归档为 `Artifact`（>3,000 字零 LLM 落盘）→ L1 折叠旧轮工具返回 → L2 滑动窗口 + 固定槽位结构化摘要 → L3 紧急硬截断** 逐级瘦身，16/24 轮长对话 Token 实测压缩 `-94%`。
- **L2 / L3 / L4 长期记忆治理**：
  - `L2`（`profile.md`）：人类可直接编辑的全局常驻规则；
  - `L3`（`lucid_facts`）：精确事实与规则库，具备版本修订留痕（`lucid_memory_revisions`）、占位符与瞬时快照拦截、语义等价去重、同主体跨键冲突检测、跨 L2 画像冲突检测及一键「记忆体检」；
  - `L4`（`lucid_episodes` + `artifacts/`）：情景摘要默认基于 SQLite **`FTS5` 2-gram BM25 + `sqlite-vec`（`distance_metric=cosine`）** 混合检索（PG 模式使用 `pg_trgm` + `pgvector`），并沿 `supersedes_id` 多跳衰减继承（`0.92^hop`）确保多阶段演进链最新结论排在 Top-1；向量维度变更或扩展缺失时自动保留 `embedding_blob` 并平滑降级至余弦/词法检索，全局 Top-40 过滤后若结果不足自动触发兜底补扫，避免小众项目召回饿死。
- **项目级 `memory_scope` 隔离与融合**：
  - 会话挂载本地文件夹后自动派生 `project:<folder>_<hash>`，同目录多会话共享项目私库；
  - 联系人（`contact`）在显式工具与后台提炼两条链路均自动写回 `global`，其余项目事实留在当前 `memory_scope`；
  - 召回时项目事实优先于全局，但**项目内未锁定的后台自动提炼记录不会静默覆盖同键已锁定（`locked=True`）的全局事实**，而是挂起为待裁决冲突提案；
  - 记忆体检按 `(scope, entity)` 分组，避免不同项目同名实体跨作用域误报冲突。

<p align="center">
  <img src="./assets/screenshots/04-memory-project-isolation.png" alt="项目级记忆作用域筛选与事实卡片" width="49%" />
  <img src="./assets/screenshots/05-memory-conflict-resolution.png" alt="记忆冲突裁决卡片" width="49%" />
  <br />
  <sub>▲ 左：顶部作用域胶囊支持按「全部范围 / 全局记忆 / 各项目文件夹」筛选事实、历史摘要与文件引用 · 右：冲突提案与已锁定现有记录并排对比，支持「采纳新值 / 保留旧值 / 二者并存」</sub>
</p>

---

### 4. 结构化行为审计与长任务恢复

所有执行步骤由 `RunEventRecorder` 统一采集并写入 `lucid_audit_events`，覆盖 `memory_recall`、`tool_routed`、`context_compressed`、`llm_input`、`tool_call`、`tool_result`、`dag_plan_created`、`dag_node_started/completed`、`approval_required/resolved` 等强类型事件。

- 单条消息上方展示紧凑摘要条（总步数、耗时、召回条数、工具次数、协作节点数、证据数），右侧审计台提供时间轴筛选、耗时分布、记忆溯源引用、Artifact 行号/Markdown 预览与脱敏 JSON 导出；
- `RunManager` 独立托管后台协程与运行快照，用户刷新页面、切换会话或并发发起多个长任务互不干扰；后端意外重启后，滞留的 `running` 记录自动标记为可恢复状态，支持从最后完成的 DAG 节点续跑。

---

### 5. Agent Harness 有界护栏、文档下载胶囊与真实计量

为避免多步任务陷入死循环或静默烧光 Token，`AgentLoopGuard`（`lucid/core/harness_guard.py`）与 `RunUsageTracker` 在主循环与子 Agent 两侧落地了四道有界护栏与真实计量：

- **四道护栏**：到达 `max_steps` 剥离工具优雅收敛、同参重复调用 `doom_loop` 首次纠偏/再次熔断、连续工具报错自动停止、累计真实 `usage_metadata` Token 触发预算熔断；
- **真实计量与文档交付**：上游真实 Token、缓存命中与估算成本写入 `ai_message` 审计事件并在对话顶部摘要胶囊实时显示，同时经 `/api/metrics/harness` 聚合统计；内置 Word / PDF / Markdown 生成工具的产物自动渲染为 `/api/files/` 可点击下载胶囊。

<p align="center">
  <img src="./assets/screenshots/06-harness-usage-and-download.png" alt="SQLite FTS5 审计时间轴、Token 计量胶囊与三格式文档下载胶囊" width="100%" />
  <br />
  <sub>▲ Web 端实机界面（隔离 SQLite 演示数据）：顶部胶囊实时汇总真实 Token（<code>18.4k tok</code>）、步骤与耗时，回复区内置 PDF / Word / Markdown 下载胶囊，右侧透明审计台展示 SQLite FTS5 召回与 <code>ToolRouter</code> 剪枝轨迹</sub>
</p>

<p align="center">
  <img src="./assets/screenshots/07-harness-guard-convergence.png" alt="AgentLoopGuard 死循环熔断与优雅收敛展开轨迹" width="100%" />
  <br />
  <sub>▲ <code>AgentLoopGuard</code> 熔断演示（隔离 SQLite 演示数据）：命中 <code>doom_loop</code> 护栏后高亮标记「护栏熔断 1」，展开即可核验系统治理与收敛总结步骤</sub>
</p>

---

## 执行与可靠性边界

项目在应用层落实了 6 道安全防线，同时明确记录当前实现的工程边界（不将其夸大为操作系统级隔离）：

**已落地的 6 道应用层安全防线**
1. **HTTP / WebSocket 边界**：校验 `Host`（防 DNS Rebinding）、`Origin`（防跨站 CSWSH）与可选 `LUCID_API_TOKEN` Bearer 鉴权；
2. **MCP 启动与环境变量隔离**：阻断 `cmd.exe` / `powershell` / `bash` / `mshta` / `rundll32` 等 Shell 直启与非法协议；禁止 `${LUCID_LLM_API_KEY}` / `${LUCID_DATABASE_URL}` 等宿主凭据插值，子进程仅继承白名单安全环境变量；
3. **Web MCP SSRF 防护**：拦截回环地址（`127.0.0.1` / `localhost` / `[::1]`）、RFC1918 内网段、云元数据地址（`169.254.169.254`）、内嵌凭据 URL 与 `file://`；
4. **工作区与代码 MCP 路径防越界**：基于 `Path.resolve().relative_to(root)` 拒绝 `../` 目录穿越、同前缀兄弟目录绕过（如 `repo_evil`）、`.env` 读取与 CLI `-flag` / `.cmd` 元字符注入；
5. **凭据防落库与审计脱敏**：L2/L3 记忆写入路径硬拒绝 API Key、私钥块、Bearer Token 与带密码 DSN；审计事件入库与导出前递归掩码脱敏；
6. **审批并发防重放**：通过数据库 `claim_pending` 原子抢占防止高危审批并发重放（实测 5 并发双击严格仅执行 1 次）。

**当前已知边界与取舍**
- **非 OS 级容器沙盒**：路径校验、环境变量清洗与命令白名单用于防范误操作与常见注入，但本地 MCP 子进程仍运行在当前宿主用户权限下，不能替代容器、低权限账号或虚拟机隔离。
- **嵌入式向量检索边界**：`sqlite-vec`（当前锁定 `>=0.1.9,<0.2.0`）采用纯 C + SIMD 暴力精确扫描（100% 召回），本机实测 `1024` 维 × `2,000` 条 `Top-40` 查询约 `4.32ms`，非常适合个人桌面记忆库（`<5 万` 条）；若扩展至百万级文档库或高并发多写，可切换至 `PostgreSQL + pgvector` 或专用向量库（如 LanceDB）。
- **外部副作用无跨系统分布式事务**：Checkpoint 与 `lucid_dag_runs` 保障本地状态机与节点产物可恢复，但对已发往外部服务（如真实 SMTP 发信）的网络调用不保证跨系统 Exactly-Once。
- **L2 画像为全局共享**：`profile.md` 定位为跨对话与项目的全局最高准则，不按项目隔离；项目差异化约定需记录在 L3 精确事实中。
- **异步协作式取消**：运行中途取消或单节点超时依赖 `asyncio` 取消与子进程回收，无法保证已卡在底层同步阻塞 I/O 中的外部请求毫秒级立刻中断。
- **评测口径区分**：269 条离线样本使用确定性替身验证逻辑、压缩率、并发加速、护栏与安全拦截，不依赖外部模型；75 条真实模型样本（60 路由 + 15 多轮端到端）基于 `deepseek-chat` 实测，切换其他模型提供商时准确率与耗时需按相同脚本重新测量。

---

## 评测与测试口径

- **工程回归测试**：`pytest` 共 **77 项**测试（含 **73 项**零外依单元与 SQLite/FTS5/`sqlite-vec` 真实集成测试 + **4 项**可选 PostgreSQL 16 集成测试），覆盖单 Agent/WS 流式、四层记忆与项目隔离、动态 DAG 编排、HITL 状态机与定时调度、后台长任务、Harness 有界护栏、DeepSeek/文档工具、安全红线及双后端存储。
- **四维 + 端到端量化评测套件**：[`backend/tests/eval/`](./backend/tests/eval) 共 **344 条样本**（269 离线确定性 + 60 真模型路由 + 15 真模型多轮端到端任务），完整报表与逐项数据见 **[BENCHMARKS.md](./BENCHMARKS.md)**。

| 评测维度 | 样本规模 | 实测结果 | 评测性质 |
| :--- | :---: | :--- | :--- |
| **四层记忆与冲突治理** | 118 样本 | L3 事实 & 置顶召回 **40/40 (100%)** · L4 多阶段演进 Top-1 **12/12 (100%)** · 闲聊误召回 **0/25 (0%)** · 对抗噪音拦截 **20/20** · 跨键/L2 冲突检出 **5/5** | 离线确定性 |
| **长对话 L0→L1→L2 压缩** | 16 轮 & 24 轮 | 16 轮 `16,658 → 960 tok` (**`-94.2%`**) · 24 轮 `23,749 → 1,396 tok` (**`-94.1%`**) · 6 份 Artifact 卡片减容 **`-95.8%`** & 定位 **6/6** | 离线确定性 |
| **动态 DAG 并发 & 断点续跑** | 35 场景 | Kahn 非法拓扑拦截 **12/12** · 10 类角色最小权限 **10/10** · 并发加速 **2.53×**（扇出）/ **2.24×**（菱形）/ **1.80×**（6 节点）· 续跑重跑 **0/3**（**8.20×**）· HITL 只读 **0 阻塞** | 离线确定性 |
| **MCP 沙盒与安全红队** | 46 攻击向量 | **46/46 (100%) 拦截**（Shell 直启 10 · 密钥插值/Env 清洗 9 · SSRF 10 · 路径/CLI 注入 5 · 记忆凭据 6 · 边界与 5 并发双击重放 6） | 离线确定性 |
| **高负载 ToolRouter 剪枝** | 60 样本 | `36 → 15` 工具池剪枝 **`-58.3%`** · Recall@15 **60/60 (100%)** · 延迟 `Avg 0.54ms / P95 0.59ms` | 离线确定性 |
| **真实 LLM 单步路由基准** | 60 样本 | `deepseek-chat`（6 并发）总准确率 **58/60 (96.7%)** · 闲聊零误调 **10/10** · 高危 `send_email` 零误触 **10/10** | 真实 API 实测 |
| **Harness 护栏 & 多轮闭环** | 10 场景 | **10/10 (100%)**（步数上限优雅收敛 · Doom-Loop 拦截升级 · 连续错熔断 · Token 预算 · 悬空修复） | 离线确定性 |
| **真实 LLM 多轮端到端任务** | 15 任务 | 严格轨迹+答案 Pass@1 **14/15 (93.3%)** · 纯答案正确 **15/15** · 均 `4.27` 步 / `25.3k` tok / `$0.0044`/题 | 真实 API 实测 |

**评测驱动修复的典型问题（Before → After）**
1. **L4 多阶段演进链断链（`11/12 → 12/12`）**：修复 3 阶段演进链单跳回溯丢主题相关性问题，升级为沿 `supersedes_id` 多跳衰减继承（`0.92^hop`，上限 10 跳防环）；
2. **工具描述诱导多余往返（`safety_draft` `4/10 → 9/10`，总准确率 `88.3% → 96.7%`）**：明确本地草稿箱无需依赖 SMTP 后，消除起草邮件前多余调用 `check_email_config` 的往返，同时保持 `send_email` `0/10` 误触；
3. **静态校验与作用域闭环**：补齐 `input_refs` 幻觉校验、DAG 子 Agent 与断点/审批恢复全链路 `memory_scope` 透传、后台提炼联系人/项目分流及跨项目零误报体检。

---

## 项目结构

```text
Lucid/
├── backend/                     # Python 3.11 后端服务、LangGraph 内核、DAG 编排与四层记忆
│   ├── lucid/
│   │   ├── api/                 # FastAPI REST 与 WebSocket 路由（chat / session / memory / dag / approval / mcp / llm / task / file / metrics）
│   │   ├── config/              # 强类型配置、SQLite (WAL/FTS5/sqlite-vec) 与 PG16 双后端连接管理、安全边界校验
│   │   ├── core/                # LangGraph 主脑、AgentLoopGuard、ToolRouter、Dynamic DAG、SubagentRunner、ApprovalGuard、DeepSeek/文档/工作区工具、LLM 工厂
│   │   ├── mcp/                 # 原生 MCP 管理器、6 层沙盒校验、熔断器与热重载
│   │   ├── memory/              # L1-L4 记忆存储（SQLite/PG/内存）、混合召回、后台提炼、冲突治理、体检与 Artifact 归档
│   │   ├── observability/       # 事件总线、SQLite/PG 审计表、指标聚合与递归脱敏
│   │   ├── scheduler/           # 5 段 Cron 异步心跳调度器与 winotify 通知
│   │   ├── service/             # ChatService / RunManager / ApprovalService / MemoryService / LLMConfigService / SessionStore
│   │   └── skills/              # 渐进式 Skill 注册中心与在线编辑
│   ├── mcp_servers/             # 内置本地 MCP 服务（Web 搜索 / 邮件草稿 / 代码审查沙盒）
│   └── tests/                   # 77 项单元与 SQLite/PG 集成测试 + eval/（344 样本量化评测套件）
├── frontend/                    # React 19 + Vite + TypeScript Web 控制台
├── desktop/                     # Tauri 2 (Rust) Windows 桌面客户端封装
├── assets/                      # Logo、系统架构图（SVG/PNG）与实机截图（01~07）
└── BENCHMARKS.md                # 344 样本量化评测完整报表
```

---

## 快速开始

### 1. 后端服务、测试与评测

仅需 **Python 3.11+** 与 OpenAI 兼容模型 API Key（也可启动后在前端「模型设置」页在线配置与热切换）。**默认使用嵌入式 SQLite（`LUCID_DATABASE_URL=sqlite://`），无需安装 PostgreSQL**；如需切至服务端模式，在 `.env` 中填入 `postgresql://...` 即可。

```powershell
cd backend

# 1. 复制环境变量模板并填写模型 API Key（数据库默认 sqlite:// 开箱即用）
copy .env.example .env

# 2. 运行全部 73 项非 PG 测试（含 SQLite/FTS5/sqlite-vec 真实集成测试）
.\.venv\Scripts\python.exe -m pytest -k "not postgres" -v

# 3. 运行量化评测套件（--offline 离线 269 样本约 3.6 秒；--live 含 75 条真模型基准）
.\.venv\Scripts\python.exe tests\eval\run_all_evals.py --offline
.\.venv\Scripts\python.exe tests\eval\run_all_evals.py --live --concurrency 6

# 4. 启动本地后端服务（默认监听 http://127.0.0.1:8765，自动创建 workspace/lucid.db）
.\.venv\Scripts\python.exe -m lucid.main
```

### 2. Web 控制台（开发联调）

```powershell
cd frontend
npm install
npm run dev
```

访问 `http://127.0.0.1:5173/`（Vite 开发服务器已代理 `/api` 与 WebSocket 至 `127.0.0.1:8765`）。

### 3. Tauri 2 桌面客户端（Windows）

需要 **Node.js 20+**、**Rust 工具链**（`stable-x86_64-pc-windows-msvc`）、Visual Studio Build Tools 2022（C++ 桌面生成工具）与 WebView2 Runtime。

```powershell
cd desktop
npm install

# 开发联调
npm run dev

# 正式构建独立 exe 与 Windows NSIS 安装包
npm run build
```

构建产物位于 `desktop/src-tauri/target/release/lucid-desktop.exe` 与 `desktop/src-tauri/target/release/bundle/nsis/Lucid_0.1.0_x64-setup.exe`。
