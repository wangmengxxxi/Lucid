"""渐进式 Skill（SKILL.md）查看、在线编辑、启停与热扫描接口。"""

from fastapi import APIRouter, HTTPException, Request

from lucid.schemas import ApiResponse, SkillDetail, SkillMeta, SkillUpdateRequest
from lucid.skills import SkillRegistry

router = APIRouter(prefix="/skills", tags=["Skills"])


def _get_registry(request: Request) -> SkillRegistry:
    return request.app.state.skill_registry


@router.get("", response_model=ApiResponse[list[SkillMeta]], summary="列出所有已发现的 Skill")
async def list_skills(request: Request) -> ApiResponse[list[SkillMeta]]:
    registry = _get_registry(request)
    return ApiResponse.ok(registry.list_skills())


@router.get("/{name}", response_model=ApiResponse[SkillDetail], summary="查看单个 Skill 的完整 Markdown 正文")
async def get_skill(name: str, request: Request) -> ApiResponse[SkillDetail]:
    registry = _get_registry(request)
    detail = registry.get_skill_detail(name)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"未找到名为 `{name}` 的 Skill")
    return ApiResponse.ok(detail)


@router.patch("/{name}", response_model=ApiResponse[SkillDetail], summary="在线启停或修改 Skill 正文")
async def update_skill(
    name: str,
    body: SkillUpdateRequest,
    request: Request,
) -> ApiResponse[SkillDetail]:
    registry = _get_registry(request)
    try:
        updated = registry.update_skill(name, enabled=body.enabled, content=body.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail=f"未找到名为 `{name}` 的 Skill")
    return ApiResponse.ok(updated)


@router.post("/reload", response_model=ApiResponse[list[SkillMeta]], summary="重新扫描 workspace/skills/ 目录")
async def reload_skills(request: Request) -> ApiResponse[list[SkillMeta]]:
    registry = _get_registry(request)
    return ApiResponse.ok(registry.reload())
