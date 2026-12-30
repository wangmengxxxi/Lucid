"""统一 API 路由注册入口。"""

from fastapi import APIRouter

from .chat_api import router as chat_router
from .event_api import router as event_router
from .health_api import router as health_router
from .mcp_api import router as mcp_router
from .metrics_api import router as metrics_router
from .session_api import router as session_router
from .skill_api import router as skill_router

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

# 后续阶段按讨论结果逐模块接入：
# Phase 3: memory_api (四层记忆透明查看与编辑)
# Phase 4: task_api (定时心跳管理), approval_api (高风险操作审批)
