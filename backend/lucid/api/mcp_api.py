"""MCP 服务管理、热重载与实时状态接口。"""

from fastapi import APIRouter, HTTPException, Request

from lucid.mcp import MCPManager
from lucid.schemas import ApiResponse, MCPServerConfig, MCPServerStatus, MCPServerToggleRequest

router = APIRouter(prefix="/mcp", tags=["MCP"])


def _get_manager(request: Request) -> MCPManager:
    return request.app.state.mcp_manager


@router.get("/servers", response_model=ApiResponse[list[MCPServerStatus]], summary="列出所有 MCP 服务与已聚合工具")
async def list_mcp_servers(request: Request) -> ApiResponse[list[MCPServerStatus]]:
    manager = _get_manager(request)
    return ApiResponse.ok(manager.list_statuses())


@router.post("/servers", response_model=ApiResponse[MCPServerStatus], summary="新增或更新 MCP 服务配置并热加载")
async def upsert_mcp_server(
    body: MCPServerConfig,
    request: Request,
) -> ApiResponse[MCPServerStatus]:
    manager = _get_manager(request)
    try:
        status = await manager.upsert_server(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ApiResponse.ok(status)


@router.patch(
    "/servers/{name}/toggle",
    response_model=ApiResponse[MCPServerStatus],
    summary="热启停单个 MCP 服务",
)
async def toggle_mcp_server(
    name: str,
    body: MCPServerToggleRequest,
    request: Request,
) -> ApiResponse[MCPServerStatus]:
    manager = _get_manager(request)
    status = await manager.toggle_server(name, body.enabled)
    if status is None:
        raise HTTPException(status_code=404, detail=f"未找到名为 `{name}` 的 MCP 服务配置")
    return ApiResponse.ok(status)


@router.delete(
    "/servers/{name}",
    response_model=ApiResponse[dict[str, bool]],
    summary="移除 MCP 服务配置并断开连接",
)
async def delete_mcp_server(name: str, request: Request) -> ApiResponse[dict[str, bool]]:
    manager = _get_manager(request)
    removed = await manager.delete_server(name)
    if not removed:
        raise HTTPException(status_code=404, detail=f"未找到名为 `{name}` 的 MCP 服务配置")
    return ApiResponse.ok({"deleted": True})


@router.post("/reload", response_model=ApiResponse[list[MCPServerStatus]], summary="重新加载全部 MCP 服务")
async def reload_mcp_servers(request: Request) -> ApiResponse[list[MCPServerStatus]]:
    manager = _get_manager(request)
    statuses = await manager.reload()
    return ApiResponse.ok(statuses)
