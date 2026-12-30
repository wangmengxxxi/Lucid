"""供主 Agent 调用的定时任务管理内置工具（创建、查看、删除定时任务，其中删除标记为 LOCAL_WRITE 受 HITL 门控保护）。"""

from datetime import datetime
from typing import Literal, Optional

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from lucid.mcp import ToolDescriptor
from lucid.schemas import MisfirePolicy, RiskLevel, TaskCreateRequest, TaskTriggerType

from .engine import HeartbeatScheduler


class _CreateTaskArgs(BaseModel):
    name: str = Field(..., min_length=1, max_length=120, description="定时任务名称，如 '每日代码审查'")
    prompt: str = Field(..., min_length=1, description="到点唤醒 Lucid 执行的完整指令")
    trigger_type: Literal["once", "interval", "cron"] = Field(..., description="once 一次性 / interval 周期 / cron 表达式")
    cron_expr: Optional[str] = Field(default=None, description="trigger_type=cron 时必填，如 '0 15 * * 1-5'")
    interval_seconds: Optional[int] = Field(default=None, ge=10, description="trigger_type=interval 时必填（秒）")
    run_at_iso: Optional[str] = Field(default=None, description="trigger_type=once 时必填，ISO-8601 时间字符串")
    execution_mode: Literal["auto", "direct", "dag"] = Field(default="auto")
    memory_scope: str = Field(default="global", description="关联长期记忆作用域，如 'project:lucid' 或 'global'")
    misfire_policy: Literal["skip", "run_once", "notify_only"] = Field(default="skip")


class _DeleteTaskArgs(BaseModel):
    task_id: str = Field(..., min_length=1, description="要删除的定时任务 ID（如 task_xxxx）")


def create_scheduler_tool_descriptors(scheduler: HeartbeatScheduler) -> list[ToolDescriptor]:
    """构建定时任务管理工具描述列表（删除任务显式标为 LOCAL_WRITE 走 HITL 人工审批）。"""

    async def _create_scheduled_task(
        name: str,
        prompt: str,
        trigger_type: Literal["once", "interval", "cron"],
        cron_expr: Optional[str] = None,
        interval_seconds: Optional[int] = None,
        run_at_iso: Optional[str] = None,
        execution_mode: Literal["auto", "direct", "dag"] = "auto",
        memory_scope: str = "global",
        misfire_policy: Literal["skip", "run_once", "notify_only"] = "skip",
    ) -> str:
        run_at_dt: Optional[datetime] = None
        if run_at_iso:
            try:
                run_at_dt = datetime.fromisoformat(run_at_iso.strip())
            except ValueError as exc:
                return f"创建失败：run_at_iso 时间格式不合法（{exc}），请使用 ISO-8601 格式如 '2026-05-12T09:00:00+08:00'。"
        try:
            req = TaskCreateRequest(
                name=name,
                prompt=prompt,
                trigger_type=TaskTriggerType(trigger_type),
                cron_expr=cron_expr,
                interval_seconds=interval_seconds,
                run_at=run_at_dt,
                execution_mode=execution_mode,
                memory_scope=memory_scope,
                misfire_policy=MisfirePolicy(misfire_policy),
            )
            created = await scheduler.create_task(req)
        except Exception as exc:
            return f"创建定时任务失败：{exc}"
        nxt = created.next_run_at.isoformat() if created.next_run_at else "无"
        return (
            f"已创建定时任务 `{created.name}`（task_id={created.task_id}）：\n"
            f"- 触发模式：{created.trigger_type.value} | 下次执行(UTC)：{nxt}\n"
            f"- 离线策略：{created.misfire_policy.value} | 专属会话：{created.session_id}"
        )

    async def _list_scheduled_tasks() -> str:
        tasks = await scheduler.list_tasks(limit=50)
        if not tasks:
            return "当前没有配置任何定时任务。"
        lines = [f"当前共有 {len(tasks)} 个定时任务："]
        for t in tasks:
            state = "启用" if t.enabled else "已停用"
            nxt = t.next_run_at.strftime("%Y-%m-%d %H:%M UTC") if t.next_run_at else "无"
            lines.append(
                f"- ({t.task_id}) [{state}] {t.name} | {t.trigger_type.value} "
                f"| 下次={nxt} | 离线策略={t.misfire_policy.value} | 上次状态={t.last_status or '未运行'}"
            )
        return "\n".join(lines)

    async def _delete_scheduled_task(task_id: str) -> str:
        ok = await scheduler.delete_task(task_id.strip())
        if not ok:
            return f"未找到名为 `{task_id}` 的定时任务。"
        return f"已删除定时任务 `{task_id}`。"

    t_create: BaseTool = StructuredTool.from_function(
        coroutine=_create_scheduled_task,
        name="create_scheduled_task",
        description="创建一次性、固定周期或 Cron 主动定时任务（如工作日 15:00 自动审查代码或指定日期提醒）。",
        args_schema=_CreateTaskArgs,
    )
    t_list: BaseTool = StructuredTool.from_function(
        coroutine=_list_scheduled_tasks,
        name="list_scheduled_tasks",
        description="列出当前所有已配置的定时任务及其下次触发时间与状态。",
    )
    t_delete: BaseTool = StructuredTool.from_function(
        coroutine=_delete_scheduled_task,
        name="delete_scheduled_task",
        description="永久删除指定的定时任务（属于本地写入副作用，触发人工确认）。",
        args_schema=_DeleteTaskArgs,
    )

    return [
        ToolDescriptor(tool=t_create, source="builtin", raw_name=t_create.name, risk_level=RiskLevel.READ_ONLY),
        ToolDescriptor(tool=t_list, source="builtin", raw_name=t_list.name, risk_level=RiskLevel.READ_ONLY),
        ToolDescriptor(tool=t_delete, source="builtin", raw_name=t_delete.name, risk_level=RiskLevel.WRITE),
    ]
