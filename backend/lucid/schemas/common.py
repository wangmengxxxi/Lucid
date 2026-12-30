"""通用 API 响应包装模型（类比 Java 中的 Result<T>）。"""

from datetime import datetime, timezone
from typing import Generic, Optional, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    """统一接口返回结构，便于前端与客户端一致处理成功与错误。"""

    code: int = Field(default=0, description="业务状态码，0 表示成功")
    message: str = Field(default="ok", description="人类可读状态提示")
    data: Optional[T] = Field(default=None, description="业务数据载荷")

    @classmethod
    def ok(cls, data: Optional[T] = None, message: str = "ok") -> "ApiResponse[T]":
        return cls(code=0, message=message, data=data)

    @classmethod
    def fail(cls, message: str, code: int = 500) -> "ApiResponse[None]":
        return ApiResponse(code=code, message=message, data=None)


class HealthData(BaseModel):
    """健康检查返回载荷。"""

    status: str = Field(default="ok", description="服务运行状态")
    app_name: str = Field(description="应用名称")
    version: str = Field(description="当前版本号")
    env: str = Field(description="运行环境")
    database_target: str = Field(description="脱敏后的 PostgreSQL 目标地址")
    database_connected: bool = Field(default=False, description="PostgreSQL 数据库实时连通状态")
    workspace_dir: str = Field(description="本地工作区路径")
    workspace_ready: bool = Field(description="工作区目录是否已初始化就绪")
    server_time: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="服务端当前 UTC 时间",
    )
