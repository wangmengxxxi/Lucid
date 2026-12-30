"""大模型多方案配置（API Key / Base URL / Model）与连通性探测 REST 接口。"""

from fastapi import APIRouter, HTTPException, Request

from lucid.schemas import (
    ApiResponse,
    LLMActivateRequest,
    LLMConfigResponse,
    LLMProfileUpsertRequest,
    LLMTestRequest,
    LLMTestResponse,
)
from lucid.service import LLMConfigService

router = APIRouter(prefix="/settings/llm", tags=["LLM Settings"])


def _get_llm_config_service(request: Request) -> LLMConfigService:
    return request.app.state.llm_config_service


@router.get("", response_model=ApiResponse[LLMConfigResponse], summary="获取多方案模型配置总览（API Key 已脱敏）")
async def get_llm_config(request: Request) -> ApiResponse[LLMConfigResponse]:
    svc = _get_llm_config_service(request)
    return ApiResponse.ok(svc.get_config())


@router.post("/profiles", response_model=ApiResponse[LLMConfigResponse], summary="新增模型方案（支持保存并立即启用）")
async def create_llm_profile(
    body: LLMProfileUpsertRequest, request: Request
) -> ApiResponse[LLMConfigResponse]:
    svc = _get_llm_config_service(request)
    try:
        return ApiResponse.ok(svc.create_profile(body))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put(
    "/profiles/{profile_id}",
    response_model=ApiResponse[LLMConfigResponse],
    summary="编辑已有模型方案（留空 API Key 保留原密钥）",
)
async def update_llm_profile(
    profile_id: str, body: LLMProfileUpsertRequest, request: Request
) -> ApiResponse[LLMConfigResponse]:
    svc = _get_llm_config_service(request)
    try:
        return ApiResponse.ok(svc.update_profile(profile_id, body))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete(
    "/profiles/{profile_id}",
    response_model=ApiResponse[LLMConfigResponse],
    summary="删除模型方案",
)
async def delete_llm_profile(profile_id: str, request: Request) -> ApiResponse[LLMConfigResponse]:
    svc = _get_llm_config_service(request)
    try:
        return ApiResponse.ok(svc.delete_profile(profile_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/active",
    response_model=ApiResponse[LLMConfigResponse],
    summary="热切换当前生效主模型方案（无需重启）",
)
async def activate_llm_profile(
    body: LLMActivateRequest, request: Request
) -> ApiResponse[LLMConfigResponse]:
    svc = _get_llm_config_service(request)
    if not body.profile_id:
        raise HTTPException(status_code=400, detail="必须指定要启用的方案 profile_id")
    try:
        return ApiResponse.ok(svc.set_active_profile(body.profile_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/memory-active",
    response_model=ApiResponse[LLMConfigResponse],
    summary="设置后台记忆提炼专用模型方案（传 null 恢复跟随主模型）",
)
async def activate_memory_llm_profile(
    body: LLMActivateRequest, request: Request
) -> ApiResponse[LLMConfigResponse]:
    svc = _get_llm_config_service(request)
    try:
        return ApiResponse.ok(svc.set_memory_profile(body.profile_id))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/test",
    response_model=ApiResponse[LLMTestResponse],
    summary="测试指定模型方案或草稿端点的连通性与响应延迟",
)
async def test_llm_connection(
    body: LLMTestRequest, request: Request
) -> ApiResponse[LLMTestResponse]:
    svc = _get_llm_config_service(request)
    try:
        result = await svc.test_connection(body)
        return ApiResponse.ok(result)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
