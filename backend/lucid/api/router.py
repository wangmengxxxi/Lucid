"""统一 API 路由注册入口。"""

from fastapi import APIRouter

from .health_api import router as health_router

api_router = APIRouter(prefix="/api")

# Phase 0: 系统健康与基础状态
api_router.include_router(health_router)

# 后续阶段按讨论结果逐模块接入：
# Phase 1: chat_api (对话 HTTP/WS), event_api (历史透明事件回放)
# Phase 2: mcp_api (MCP 状态与热重载)
# Phase 3: memory_api (四层记忆透明查看与编辑)
# Phase 4: task_api (定时心跳管理), approval_api (高风险操作审批)
