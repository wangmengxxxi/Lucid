"""渐进式 Skill（SKILL.md）元数据与管理接口 DTO 模型。"""

from typing import Optional

from pydantic import BaseModel, Field


class SkillMeta(BaseModel):
    """轻量 Skill 元数据（常驻 System Prompt 索引，避免全文塞入导致 Prompt 膨胀）。"""

    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=600)
    triggers: list[str] = Field(default_factory=list, description="推荐触发关键词")
    recommended_tools: list[str] = Field(
        default_factory=list,
        description="该 SOP 推荐配合使用的工具或 MCP 服务名（路由时自动保底置顶）",
    )
    enabled: bool = Field(default=True, description="是否启用")
    folder: str = Field(..., description="位于 workspace/skills/ 下的目录名")
    sha256: str = Field(..., description="当前 SKILL.md 内容摘要，用于检测热更新")
    size_bytes: int = Field(..., ge=0)


class SkillDetail(SkillMeta):
    """包含完整 Markdown 正文的 Skill 详情。"""

    content: str


class SkillUpdateRequest(BaseModel):
    """在线启停或更新 Skill 正文请求。"""

    enabled: Optional[bool] = None
    content: Optional[str] = Field(default=None, min_length=1, max_length=65536)
