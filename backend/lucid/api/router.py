"""统一 API 路由注册入口。"""

from fastapi import APIRouter

from .approval_api import router as approval_router
from .chat_api import router as chat_router
from .dag_api import router as dag_router
from .event_api import router as event_router
from .file_api import router as file_router
from .health_api import router as health_router
from .llm_api import router as llm_router
from .mcp_api import router as mcp_router
from .memory_api import router as memory_router
from .metrics_api import router as metrics_router
from .run_api import router as run_router
from .session_api import router as session_router
from .skill_api import router as skill_router
from .task_api import router as task_router

api_router = APIRouter(prefix="/api")

# Phase 0: 系统健康与基础状态
api_router.include_router(health_router)

# Phase 1: 会话管理、核心对话（HTTP + WebSocket）与透明事件历史回放
api_router.include_router(session_router)
api_router.include_router(chat_router)
api_router.include_router(event_router)

# Phase 2: 原生 MCP 管理、渐进式 Skill 管理与工具调用成功率指标
api_router.include_router(mcp_router)
api_router.include_router(skill_router)
api_router.include_router(metrics_router)

# Phase 3: 四层长短期记忆、冲突裁决与大信息引用管理
api_router.include_router(memory_router)

# Phase 4A: 动态 DAG 多 Agent 编排轨迹与规划预览
api_router.include_router(dag_router)

# Phase 4B: HITL 风险分级审批门控与主动心跳定时调度
api_router.include_router(approval_router)
api_router.include_router(task_router)

# Phase 5: 会话文件上传与本地附件访问
api_router.include_router(file_router)

# Phase 5B: 后台长任务运行态查询、取消、插话纠偏与断点续跑
api_router.include_router(run_router)

# Phase 6D: 多方案大模型配置（API Key / Base URL / Model）与连通性探测
api_router.include_router(llm_router)
