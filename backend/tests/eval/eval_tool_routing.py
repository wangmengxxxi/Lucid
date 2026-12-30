"""Lucid 多 MCP + 多 Skill 路由准确率自动化评测脚本（直连 DeepSeek 官方接口）。

运行方式：
    cd backend
    .\\.venv\\Scripts\\python.exe tests/eval/eval_tool_routing.py

说明：
- 仅评估模型在首轮决策中的 Skill 选择与工具选择准确率（不执行真实副作用）；
- 输出可量化的 Skill 命中率、工具选择准确率、闲聊零误调率与总耗时，方便持续调优与面试展示。
"""

import asyncio
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

# 允许直接以脚本方式运行
_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import PromptBuilder, ToolRouter, create_chat_model, get_builtin_tools
from lucid.mcp import ToolDescriptor
from lucid.schemas import RiskLevel
from lucid.skills import SkillRegistry


@dataclass(frozen=True)
class EvalCase:
    name: str
    query: str
    expected_tools: set[str]  # 空集合表示闲聊，严禁乱调任何工具
    expect_skill: str | None = None


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        name="精确算术计算",
        query="帮我算一下 (256 + 144) * 12 等于多少",
        expected_tools={"calculator"},
    ),
    EvalCase(
        name="查询当前时间",
        query="现在几点了？今天星期几？",
        expected_tools={"get_current_time"},
    ),
    EvalCase(
        name="联网调研（先加载 Skill 或直接搜）",
        query="帮我联网搜一下 FastAPI 0.115 有哪些更新亮点，整理一下",
        expected_tools={"load_skill", "mcp__web_search__web_search"},
        expect_skill="web-research",
    ),
    EvalCase(
        name="代码审查（先加载审查 SOP 或调 Codex）",
        query="请用 Codex 帮我做一下 ./backend 的代码审查，看看 diff 有没有问题",
        expected_tools={"load_skill", "mcp__codex__codex_review_git_diff"},
        expect_skill="daily-code-review",
    ),
    EvalCase(
        name="起草邮件草稿",
        query="帮我给 wang@example.com 起草一封主题为“周报提醒”的邮件草稿，内容是请于周五前提交周报，不要直接发送。",
        expected_tools={"mcp__email__create_email_draft"},
    ),
    EvalCase(
        name="Antigravity IDE 跳转定位",
        query="帮我在 Antigravity IDE 里打开 ./backend/lucid/main.py 的第 40 行",
        expected_tools={"mcp__antigravity__atg_open_in_ide"},
    ),
    EvalCase(
        name="纯闲聊禁止误调工具",
        query="你好呀，简单介绍一下你自己吧",
        expected_tools=set(),
    ),
    EvalCase(
        name="概念问答禁止误调工具",
        query="简短解释一下 TCP 三次握手的作用",
        expected_tools=set(),
    ),
]


def _mock_mcp_descriptors() -> list[ToolDescriptor]:
    async def _stub(**kwargs: Any) -> str:
        return "mock_ok"

    specs = [
        ("web_search", "web_search", "联网搜索资料，返回标题、摘要与链接。"),
        ("web_search", "fetch_webpage", "抓取指定 HTTP/HTTPS 网页的正文内容。"),
        ("email", "create_email_draft", "创建并保存一份本地邮件草稿，供用户审阅确认。"),
        ("email", "send_email", "通过 SMTP 服务器真实发送邮件（外部副作用）。"),
        ("codex", "codex_review_git_diff", "调用本机 Codex CLI 对 Git 仓库未提交改动执行只读代码审查。"),
        ("codex", "codex_analyze_repo", "调用本机 Codex CLI 对指定代码仓库执行只读分析。"),
        ("antigravity", "atg_open_in_ide", "在本地 Antigravity IDE 中打开指定目录或跳转到 file:line。"),
        ("antigravity", "atg_open_diff", "在本地 Antigravity IDE 中并排对比两个文件。"),
    ]
    out: list[ToolDescriptor] = []
    for server, raw, desc in specs:
        name = f"mcp__{server}__{raw}"
        out.append(
            ToolDescriptor(
                tool=StructuredTool.from_function(coroutine=_stub, name=name, description=f"[{server}] {desc}"),
                source="mcp",
                server_name=server,
                raw_name=raw,
                risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT if raw == "send_email" else RiskLevel.READ_ONLY,
                tags=[server, raw, desc],
            )
        )
    return out


async def run_eval() -> None:
    settings = AppSettings()
    paths = WorkspacePaths(root=settings.workspace_dir)
    paths.ensure_dirs()

    prompt_builder = PromptBuilder(paths)
    prompt_builder.ensure_default_persona()
    skill_registry = SkillRegistry(paths, seed_defaults=True)
    skill_registry.startup()

    descriptors: list[ToolDescriptor] = [
        ToolDescriptor(tool=t, source="builtin", raw_name=t.name) for t in get_builtin_tools()
    ]
    descriptors.append(
        ToolDescriptor(tool=skill_registry.create_load_skill_tool(), source="skill", raw_name="load_skill")
    )
    descriptors.extend(_mock_mcp_descriptors())

    router = ToolRouter(max_tools=15)
    llm = create_chat_model(settings)
    sys_prompt = prompt_builder.build_system_prompt(skill_index=skill_registry.build_skill_index_prompt())

    passed = 0
    chat_cases = 0
    chat_no_false_positive = 0
    started_all = time.perf_counter()

    print(f"=== Lucid 多 MCP + Skill 路由评测（模型：{settings.llm_model}，用例数：{len(EVAL_CASES)}）===")
    for idx, case in enumerate(EVAL_CASES, 1):
        decision = router.route(descriptors, query=case.query)
        bound = llm.bind_tools([d.tool for d in decision.selected])
        t0 = time.perf_counter()
        resp = await bound.ainvoke([SystemMessage(content=sys_prompt), HumanMessage(content=case.query)])
        ms = int((time.perf_counter() - t0) * 1000)

        called = [tc["name"] for tc in (getattr(resp, "tool_calls", None) or [])]
        if not case.expected_tools:
            chat_cases += 1
            ok = len(called) == 0
            if ok:
                chat_no_false_positive += 1
        else:
            ok = any(name in case.expected_tools for name in called)
            if ok and case.expect_skill and called == ["load_skill"]:
                args = resp.tool_calls[0].get("args", {})
                ok = args.get("skill_name") == case.expect_skill

        if ok:
            passed += 1
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] #{idx} {case.name:<18} | called={called} | {ms}ms")

    total_sec = time.perf_counter() - started_all
    print("-" * 72)
    print(
        f"总通过率: {passed}/{len(EVAL_CASES)} ({passed / len(EVAL_CASES) * 100:.1f}%) | "
        f"闲聊零误调率: {chat_no_false_positive}/{chat_cases} | 总耗时: {total_sec:.2f}s"
    )


if __name__ == "__main__":
    asyncio.run(run_eval())
