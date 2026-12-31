"""DeepSeek 原生 Tool APIs（search / fetch / ocr）与 Word/PDF/Markdown 内置文档工具测试套件。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient
import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
import pytest

from lucid.config import AppSettings, WorkspacePaths
from lucid.core import (
    InMemoryApprovalStore,
    create_deepseek_tool_descriptors,
    create_document_tool_descriptors,
)
from lucid.core.tools import normalize_deepseek_origin, resolve_deepseek_credentials
from lucid.main import RuntimeDependencies, create_app
from lucid.memory import InMemoryMessageStore
from lucid.observability import EventBus, InMemoryAuditStore
from lucid.scheduler import InMemoryNotifier
from lucid.schemas import LLMProfileUpsertRequest, RiskLevel
from lucid.service import InMemorySessionStore, LLMConfigService


def test_deepseek_credential_resolution_and_origin_normalization(tmp_path: Path) -> None:
    assert normalize_deepseek_origin("https://api.deepseek.com/v1/") == "https://api.deepseek.com"
    assert normalize_deepseek_origin("https://api.deepseek.com/") == "https://api.deepseek.com"
    assert normalize_deepseek_origin("") == "https://api.deepseek.com"

    # 1. 自动复用主模型 DeepSeek Key
    s1 = AppSettings(
        _env_file=None,
        workspace_dir=tmp_path / "ws1",
        llm_provider="deepseek",
        llm_api_key="sk-ds-primary-key",
        llm_base_url="https://api.deepseek.com/v1",
    )
    k1, b1 = resolve_deepseek_credentials(s1)
    assert k1 == "sk-ds-primary-key"
    assert b1 == "https://api.deepseek.com"

    # 2. 专用 Key 优先级最高
    s2 = AppSettings(
        _env_file=None,
        workspace_dir=tmp_path / "ws2",
        llm_provider="deepseek",
        llm_api_key="sk-ds-primary-key",
        deepseek_tools_api_key="sk-ds-tools-dedicated",
        deepseek_tools_base_url="https://proxy.example.com/v1/",
    )
    k2, b2 = resolve_deepseek_credentials(s2)
    assert k2 == "sk-ds-tools-dedicated"
    assert b2 == "https://proxy.example.com"

    # 3. 切换主模型为 OpenAI 后，仍可从已保存的 DeepSeek 方案自动解析 Key
    ws3 = WorkspacePaths(root=tmp_path / "ws3")
    s3 = AppSettings(
        _env_file=None,
        workspace_dir=ws3.root,
        llm_provider="deepseek",
        llm_model="deepseek-chat",
        llm_api_key="sk-ds-saved-profile",
        llm_base_url="https://api.deepseek.com",
    )
    llm_svc = LLMConfigService(settings=s3, paths=ws3)
    llm_svc.create_profile(
        LLMProfileUpsertRequest(
            name="OpenAI 方案",
            provider="openai",
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            api_key="sk-openai-other",
            activate=True,
        )
    )
    assert s3.llm_provider == "openai"
    k3, b3 = resolve_deepseek_credentials(s3, llm_svc)
    assert k3 == "sk-ds-saved-profile"
    assert b3 == "https://api.deepseek.com"


@pytest.mark.asyncio
async def test_deepseek_search_fetch_ocr_tools_and_sandbox_security(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    repo = tmp_path / "project_repo"
    repo.mkdir()
    (repo / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-png-bytes")
    (repo / ".env").write_text("SECRET=123\n", encoding="utf-8")

    # 模拟当前会话与另一会话的上传附件
    sess_dir = paths.uploads_dir / "sess_a"
    sess_dir.mkdir(parents=True)
    (sess_dir / "file_abc123_invoice.pdf").write_bytes(b"%PDF-1.4 fake-pdf")
    other_dir = paths.uploads_dir / "sess_other"
    other_dir.mkdir(parents=True)
    (other_dir / "file_xyz_private.pdf").write_bytes(b"%PDF-1.4 private")
    outside_file = tmp_path / "outside.png"
    outside_file.write_bytes(b"\x89PNG\r\n\x1a\noutside")

    captured_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "content_type": request.headers.get("content-type", ""),
                "body": request.content,
            }
        )
        if request.url.path == "/v1/tools/search":
            body = json.loads(request.content.decode("utf-8"))
            assert body["query"] == "Lucid Agent 架构"
            assert body["count"] == 3
            assert body["need_content"] is True
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Lucid 架构解析",
                            "url": "https://example.com/lucid",
                            "summary": "短摘要",
                            "long_summary": "这是面向模型的高质量长摘要，介绍动态 DAG 与透明审计。",
                            "content": "完整正文第一段内容",
                            "site_name": "TechBlog",
                            "published_at": "2026-12-01T10:00:00+08:00",
                        }
                    ]
                },
            )
        if request.url.path == "/v1/tools/fetch":
            body = json.loads(request.content.decode("utf-8"))
            assert body["url"] == "https://example.com/article"
            return httpx.Response(
                200,
                json={
                    "title": "示例技术文章",
                    "content": "# 章节一\n\n这是 DeepSeek Fetch 返回的 Markdown 正文。",
                },
            )
        if request.url.path == "/v1/tools/ocr":
            raw_body = request.content.decode("latin1", errors="ignore")
            assert "rich_layout_recognition" in raw_body
            return httpx.Response(
                200,
                json={
                    "id": "ocr-test-001",
                    "object": "ocr.result",
                    "created": 1700000000,
                    "purpose": "rich_layout_recognition",
                    "page_count": 2,
                    "pages": [
                        {"index": 0, "text": "第一页：项目合同金额 50 万元", "finish_reason": "stop"},
                        {"index": 1, "text": "第二页：签署日期 2026-12-30", "finish_reason": "length"},
                    ],
                    "usage": {"input_tokens": 120, "output_tokens": 60},
                },
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    transport = httpx.MockTransport(_handler)
    settings = AppSettings(
        _env_file=None,
        workspace_dir=paths.root,
        llm_provider="deepseek",
        llm_api_key="sk-test-deepseek-key",
        llm_base_url="https://api.deepseek.com",
    )
    descs = create_deepseek_tool_descriptors(
        settings=settings,
        paths=paths,
        http_client_factory=lambda timeout: httpx.AsyncClient(transport=transport, timeout=timeout),
    )
    by_name = {d.name: d for d in descs}
    assert set(by_name.keys()) == {"web_search", "web_fetch", "ocr_document"}
    assert all(d.risk_level == RiskLevel.READ_ONLY for d in descs)

    cfg = {"configurable": {"thread_id": "sess_a", "workspace_path": str(repo)}}

    # 1. /v1/tools/search
    search_out = await by_name["web_search"].tool.ainvoke(
        {"query": "Lucid Agent 架构", "count": 3, "need_content": True}, config=cfg
    )
    assert "Lucid 架构解析" in search_out
    assert "高质量长摘要" in search_out
    assert "完整正文第一段内容" in search_out
    assert captured_requests[-1]["auth"] == "Bearer sk-test-deepseek-key"

    # 2. /v1/tools/fetch（正常 + SSRF 拦截）
    fetch_out = await by_name["web_fetch"].tool.ainvoke({"url": "https://example.com/article"}, config=cfg)
    assert "示例技术文章" in fetch_out
    assert "Markdown 正文" in fetch_out

    ssrf_out = await by_name["web_fetch"].tool.ainvoke({"url": "http://127.0.0.1:8765/api/health"}, config=cfg)
    assert "安全拦截" in ssrf_out

    # 3. /v1/tools/ocr（上传文件名模糊匹配 + 分页 + 越权拦截）
    ocr_out = await by_name["ocr_document"].tool.ainvoke(
        {"path": "invoice.pdf", "purpose": "rich_layout_recognition", "start_page": 1, "end_page": 2},
        config=cfg,
    )
    assert "项目合同金额 50 万元" in ocr_out
    assert "第二页：签署日期 2026-12-30" in ocr_out
    assert "单页上限" in ocr_out

    # 跨会话上传目录、越出工作区与敏感 .env 均必须拦截
    cross_sess = await by_name["ocr_document"].tool.ainvoke(
        {"path": "uploads/sess_other/file_xyz_private.pdf"}, config=cfg
    )
    assert "越权拦截" in cross_sess

    outside_res = await by_name["ocr_document"].tool.ainvoke({"path": str(outside_file)}, config=cfg)
    assert "越权拦截" in outside_res

    env_res = await by_name["ocr_document"].tool.ainvoke({"path": ".env"}, config=cfg)
    assert "安全拦截" in env_res


@pytest.mark.asyncio
async def test_docx_pdf_markdown_generate_edit_read_and_ocr_fallback(tmp_path: Path) -> None:
    paths = WorkspacePaths(root=tmp_path / "ws")
    paths.ensure_dirs()
    repo = tmp_path / "docs_repo"
    repo.mkdir()

    # 构造一个模拟扫描版空白文字 PDF + 老版 .doc，校验 read_document 自动回退 DeepSeek OCR
    import pymupdf

    scanned_pdf = repo / "scanned.pdf"
    with pymupdf.open() as empty_pdf:
        empty_pdf.new_page()
        empty_pdf.save(str(scanned_pdf))
    (repo / "legacy.doc").write_bytes(b"\xd0\xcf\x11\xe0legacy-word-bytes")

    ocr_calls: list[str] = []

    def _ocr_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/tools/ocr"
        ocr_calls.append(request.content.decode("latin1", errors="ignore"))
        return httpx.Response(
            200,
            json={
                "id": "ocr-fallback-1",
                "object": "ocr.result",
                "created": 1700000001,
                "purpose": "rich_layout_recognition",
                "page_count": 1,
                "pages": [{"index": 0, "text": "OCR回退识别成功：核心验收条款第1条", "finish_reason": "stop"}],
                "usage": {"input_tokens": 50, "output_tokens": 20},
            },
        )

    settings = AppSettings(
        _env_file=None,
        workspace_dir=paths.root,
        llm_provider="deepseek",
        llm_api_key="sk-test-ocr-fallback",
        llm_base_url="https://api.deepseek.com",
    )
    descs = create_document_tool_descriptors(
        settings=settings,
        paths=paths,
        http_client_factory=lambda timeout: httpx.AsyncClient(
            transport=httpx.MockTransport(_ocr_handler), timeout=timeout
        ),
    )
    by_name = {d.name: d for d in descs}
    assert set(by_name.keys()) == {
        "read_document",
        "generate_docx_document",
        "edit_docx_document",
        "generate_pdf_document",
        "generate_markdown_document",
    }
    assert by_name["read_document"].risk_level == RiskLevel.READ_ONLY
    for wname in (
        "generate_docx_document",
        "edit_docx_document",
        "generate_pdf_document",
        "generate_markdown_document",
    ):
        assert by_name[wname].risk_level == RiskLevel.WRITE

    cfg = {"configurable": {"thread_id": "sess_doc", "workspace_path": str(repo)}}
    sample_md = """## 一、项目背景

本项目用于验证 **Lucid** 的 *中文文档编撰* 与 `表格渲染` 能力。

> 重要提示：所有本地写入均经过透明审计与审批保护。

| 模块 | 负责人 | 状态 |
| --- | --- | --- |
| 检索层 | {{OWNER_A}} | 已完成 |
| 文档层 | 李工 | 进行中 |

### 核心清单
- 支持 Word 读写与修订
- 支持中文 PDF 排版导出
1. 第一步：需求确认
2. 第二步：自动验证

```python
print("hello lucid")
```
"""

    # 1. 生成 Word (.docx) 并用 read_document 完整回读
    docx_res = await by_name["generate_docx_document"].tool.ainvoke(
        {
            "filename": "reports/项目方案",
            "title": "Lucid 智能文档方案",
            "subtitle": "版本 v1.0 · 2026-12-30",
            "header_text": "Lucid 内部技术文档",
            "markdown_content": sample_md,
        },
        config=cfg,
    )
    assert "reports/项目方案.docx" in docx_res
    assert "/api/files/sess_doc/" in docx_res
    assert (repo / "reports" / "项目方案.docx").is_file()

    read_docx = await by_name["read_document"].tool.ainvoke({"path": "reports/项目方案.docx"}, config=cfg)
    assert "Lucid 智能文档方案" in read_docx
    assert "{{OWNER_A}}" in read_docx
    assert "| 模块 | 负责人 | 状态 |" in read_docx
    assert "支持中文 PDF 排版导出" in read_docx

    # 2. 修订已有 Word（替换表格占位符 + 追加新章节）并回读校验
    edit_res = await by_name["edit_docx_document"].tool.ainvoke(
        {
            "source_path": "reports/项目方案.docx",
            "replacements": {"{{OWNER_A}}": "张架构师"},
            "append_markdown": "## 二、补充验收结论\n\n所有中文表格与占位符均已核验通过。",
            "output_path": "reports/项目方案_终版.docx",
        },
        config=cfg,
    )
    assert "完成 1 处文本替换" in edit_res
    assert (repo / "reports" / "项目方案_终版.docx").is_file()

    read_edited = await by_name["read_document"].tool.ainvoke(
        {"path": "reports/项目方案_终版.docx"}, config=cfg
    )
    assert "张架构师" in read_edited
    assert "{{OWNER_A}}" not in read_edited
    assert "补充验收结论" in read_edited

    # 3. 生成中文 PDF (.pdf) 并用 read_document (PyMuPDF) 回读校验中文无乱码与页码
    pdf_res = await by_name["generate_pdf_document"].tool.ainvoke(
        {
            "filename": "reports/中文汇报.pdf",
            "title": "年度技术总结报告",
            "subtitle": "作者：Lucid 管家",
            "footer_text": "机密文档",
            "markdown_content": sample_md,
        },
        config=cfg,
    )
    assert "reports/中文汇报.pdf" in pdf_res
    assert "/api/files/sess_doc/" in pdf_res
    assert (repo / "reports" / "中文汇报.pdf").is_file()

    read_pdf = await by_name["read_document"].tool.ainvoke({"path": "reports/中文汇报.pdf"}, config=cfg)
    assert "年度技术总结报告" in read_pdf
    assert "中文文档编撰" in read_pdf
    assert "第 1 页" in read_pdf

    # 4. 生成 Markdown (.md)（含 Frontmatter 与自动目录 TOC）
    md_res = await by_name["generate_markdown_document"].tool.ainvoke(
        {
            "filename": "notes/架构说明",
            "title": "Lucid 工具架构说明",
            "subtitle": "内置工具体系设计",
            "tags": ["lucid", "tools"],
            "include_frontmatter": True,
            "include_toc": True,
            "content": sample_md,
        },
        config=cfg,
    )
    assert "notes/架构说明.md" in md_res
    md_text = (repo / "notes" / "架构说明.md").read_text(encoding="utf-8")
    assert "tags: [lucid, tools]" in md_text
    assert "## 目录" in md_text
    assert "- [一、项目背景]" in md_text

    # 5. 扫描版 PDF 与老式 .doc 自动触发 DeepSeek OCR 回退
    scanned_res = await by_name["read_document"].tool.ainvoke({"path": "scanned.pdf"}, config=cfg)
    assert "OCR回退识别成功" in scanned_res

    doc_res = await by_name["read_document"].tool.ainvoke({"path": "legacy.doc"}, config=cfg)
    assert "OCR回退识别成功" in doc_res
    assert len(ocr_calls) == 2


def test_app_registers_new_builtin_tools_and_hitl_generates_downloadable_doc(tmp_path: Path) -> None:
    """端到端验证 create_app 自动注册全部新内置工具，并在无工作区对话下通过 HITL 批准生成可下载文档。"""
    observed_tools: list[list[str]] = []

    class _DocGenFakeLLM(BaseChatModel):
        bound_names: list[str] = []

        @property
        def _llm_type(self) -> str:
            return "doc-gen-fake"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "_DocGenFakeLLM":
            return _DocGenFakeLLM(bound_names=[getattr(t, "name", "") for t in (tools or [])])

        def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
            raise NotImplementedError

        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: Optional[list[str]] = None,
            run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            observed_tools.append(list(self.bound_names))
            last = messages[-1]
            if not isinstance(last, ToolMessage):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": "tc_md_1",
                                        "name": "generate_markdown_document",
                                        "args": {
                                            "filename": "周报总结.md",
                                            "title": "本周进展总结",
                                            "content": "## 完成事项\n- 接入 DeepSeek 搜索/抓取/OCR\n- 接入 Word/PDF/MD 文档工具",
                                        },
                                    }
                                ],
                            )
                        )
                    ]
                )
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="生成周报的请求已提交审批确认。"))]
            )

    app = create_app(
        settings=AppSettings(
            _env_file=None,
            env="test",
            workspace_dir=tmp_path / "lucid_ws",
            memory_auto_consolidate=False,
        ),
        deps=RuntimeDependencies(
            checkpointer=MemorySaver(),
            session_store=InMemorySessionStore(),
            audit_store=InMemoryAuditStore(),
            message_store=InMemoryMessageStore(),
            approval_store=InMemoryApprovalStore(),
            notifier=InMemoryNotifier(),
            event_bus=EventBus(),
            llm_resolver=lambda: _DocGenFakeLLM(),
            enable_mcp=False,
            enable_skills=False,
            enable_dag=False,
            enable_scheduler_loop=False,
        ),
    )

    with TestClient(app) as client:
        sid = client.post("/api/sessions", json={"title": "文档生成测试"}).json()["data"]["session_id"]
        chat = client.post(f"/api/sessions/{sid}/chat", json={"content": "帮我生成一份周报 Markdown"}).json()["data"]

        # 确认全部 8 个新增内置工具均已自动绑定到 Agent
        bound = set(observed_tools[-1])
        for expected in (
            "web_search",
            "web_fetch",
            "ocr_document",
            "read_document",
            "generate_docx_document",
            "edit_docx_document",
            "generate_pdf_document",
            "generate_markdown_document",
        ):
            assert expected in bound

        # 写入类工具触发人工审批
        assert len(chat["pending_approvals"]) == 1
        apr_id = chat["pending_approvals"][0]

        resolved = client.post(f"/api/approvals/{apr_id}/resolve", json={"decision": "approve"}).json()["data"]
        assert resolved["executed"] is True
        assert f"/api/files/{sid}/" in resolved["tool_output"]

        # 提取下载链接并校验通过 /api/files 接口可直接下载回读
        import re

        m = re.search(r"(/api/files/[^\s)]+)", resolved["tool_output"])
        assert m is not None
        dl = client.get(m.group(1))
        assert dl.status_code == 200
        assert "本周进展总结" in dl.content.decode("utf-8")
