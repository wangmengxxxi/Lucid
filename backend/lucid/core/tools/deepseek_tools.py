"""DeepSeek 原生 Tool APIs 内置工具：/v1/tools/search、/v1/tools/fetch、/v1/tools/ocr。

特点：
1. 自动复用当前激活的 DeepSeek API Key（或已保存的 DeepSeek 方案 / LUCID_DEEPSEEK_TOOLS_API_KEY），零额外配置；
2. 严守安全边界：网页抓取内置公网 URL 校验防 SSRF，OCR 严格限定在会话上传附件与绑定本地工作区沙盒内；
3. 完整适配 DeepSeek 官方 Tool APIs 请求/响应格式，同时支持外部注入 AsyncClient 以便离线单元测试。
"""

from __future__ import annotations

import asyncio
import ipaddress
import mimetypes
import os
from pathlib import Path
from typing import Any, Callable, Literal, Optional
from urllib.parse import urlparse

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from lucid.config import AppSettings, WorkspacePaths
from lucid.mcp import ToolDescriptor
from lucid.schemas import RiskLevel

from .file_access import extract_tool_context, resolve_readable_file

_DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_MAX_OCR_FILE_BYTES = 100 * 1024 * 1024  # DeepSeek OCR 官方上限 100 MiB
_OCR_SUPPORTED_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
        ".pdf",
        ".doc",
        ".docx",
        ".ppt",
        ".pptx",
    }
)
_BLOCKED_FETCH_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
    }
)


def normalize_deepseek_origin(raw_base_url: str) -> str:
    """将 DeepSeek Base URL 规范化为不带末尾 `/v1` 与 `/` 的根地址，避免拼出 `/v1/v1/tools/...`。"""
    cleaned = (raw_base_url or "").strip().rstrip("/")
    if not cleaned:
        return _DEFAULT_DEEPSEEK_BASE_URL
    if cleaned.lower().endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned or _DEFAULT_DEEPSEEK_BASE_URL


def resolve_deepseek_credentials(
    settings: AppSettings,
    llm_config_service: Optional[Any] = None,
) -> tuple[str, str]:
    """解析可用的 DeepSeek (api_key, origin_base_url)。

    优先级：
    1. 显式配置的 LUCID_DEEPSEEK_TOOLS_API_KEY
    2. 当前主模型若为 DeepSeek，则直接复用 settings.llm_api_key
    3. LLMConfigService 中已保存的 DeepSeek 方案（切换主模型后依然可用）
    4. 环境变量 DEEPSEEK_API_KEY
    """
    explicit_base = (settings.deepseek_tools_base_url or "").strip()

    explicit_key = (settings.deepseek_tools_api_key or "").strip()
    if explicit_key:
        base = explicit_base or (
            settings.llm_base_url
            if "deepseek" in (settings.llm_base_url or "").lower()
            else _DEFAULT_DEEPSEEK_BASE_URL
        )
        return explicit_key, normalize_deepseek_origin(base)

    is_active_deepseek = (
        (settings.llm_provider or "").strip().lower() == "deepseek"
        or "deepseek" in (settings.llm_base_url or "").lower()
    )
    if is_active_deepseek and (settings.llm_api_key or "").strip():
        return (
            settings.llm_api_key.strip(),
            normalize_deepseek_origin(explicit_base or settings.llm_base_url),
        )

    if llm_config_service is not None and hasattr(llm_config_service, "resolve_provider_credentials"):
        prof_key, prof_base = llm_config_service.resolve_provider_credentials("deepseek")
        if prof_key:
            return prof_key, normalize_deepseek_origin(explicit_base or prof_base)

    env_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key, normalize_deepseek_origin(explicit_base or _DEFAULT_DEEPSEEK_BASE_URL)

    return "", normalize_deepseek_origin(explicit_base or _DEFAULT_DEEPSEEK_BASE_URL)


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    return ip.is_global


async def _validate_public_http_url(url: str) -> str:
    """校验公网 HTTP/HTTPS URL：拦截内嵌凭据、非法协议与本机/私网字面地址。

    注：由于实际抓取由 DeepSeek 远端服务端执行，且本机常运行 Clash/TUN 等 Fake-IP (198.18.0.0/15)
    代理，此处仅对域名规则与字面 IP 做校验，不做本机 DNS 解析拦截以免误杀正常公网域名。
    """
    target = (url or "").strip()
    if not target:
        raise ValueError("URL 不能为空。")
    if len(target) > 8192:
        raise ValueError("URL 长度超过 DeepSeek /v1/tools/fetch 允许的 8192 字符上限。")
    parsed = urlparse(target)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"仅支持合法的 http:// 或 https:// 网页链接，收到：{url!r}")
    if parsed.username or parsed.password:
        raise ValueError("安全拦截：URL 不可包含内嵌用户名或密码。")

    hostname = parsed.hostname.strip().lower().rstrip(".")
    if (
        hostname in _BLOCKED_FETCH_HOSTS
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise PermissionError(f"安全拦截：禁止抓取本地或内网域名 `{hostname}`。")

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return target

    if not _is_public_ip(hostname):
        raise PermissionError(f"安全拦截：禁止抓取非公网 IP 地址 `{hostname}`。")
    return target


def _extract_api_error(resp: httpx.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or "").strip()
                code = str(err.get("code") or err.get("type") or "").strip()
                if msg and code and code != msg:
                    return f"HTTP {resp.status_code} ({code}): {msg}"
                if msg:
                    return f"HTTP {resp.status_code}: {msg}"
            if "message" in payload:
                return f"HTTP {resp.status_code}: {payload['message']}"
    except Exception:
        pass
    snippet = (resp.text or "").strip()[:300]
    return f"HTTP {resp.status_code}: {snippet or '上游服务返回错误'}"


async def call_deepseek_ocr(
    file_path: Path,
    *,
    settings: AppSettings,
    llm_config_service: Optional[Any] = None,
    purpose: Literal["text_recognition", "rich_layout_recognition"] = "text_recognition",
    start_page: int = 1,
    end_page: Optional[int] = None,
    display_name: Optional[str] = None,
    http_client_factory: Optional[Callable[[float], httpx.AsyncClient]] = None,
) -> str:
    """调用 DeepSeek `POST /v1/tools/ocr` 识别本地图片 / PDF / Office 文件并返回结构化按页文本。"""
    api_key, origin = resolve_deepseek_credentials(settings, llm_config_service)
    if not api_key:
        raise ValueError(
            "未检测到可用的 DeepSeek API Key。请在「管家设置 → 模型与端点」或 backend/.env 中配置 DeepSeek API Key。"
        )

    suffix = file_path.suffix.lower()
    if suffix not in _OCR_SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(_OCR_SUPPORTED_EXTENSIONS))
        raise ValueError(f"不支持 OCR 识别的文件格式 `{suffix or '(无后缀)'}`，支持格式：{supported}")

    size = file_path.stat().st_size
    if size <= 0:
        raise ValueError(f"文件 `{file_path.name}` 为空文件，无法进行 OCR 识别。")
    if size > _MAX_OCR_FILE_BYTES:
        raise ValueError(
            f"文件 `{file_path.name}` 大小为 {size / (1024 * 1024):.1f} MB，超出 DeepSeek OCR 的 100 MB 上限。"
        )

    file_bytes = await asyncio.to_thread(file_path.read_bytes)
    mime_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    timeout_sec = float(max(120, settings.deepseek_tools_timeout_sec * 2))
    endpoint = f"{origin}/v1/tools/ocr"

    client_ctx = (
        http_client_factory(timeout_sec)
        if http_client_factory is not None
        else httpx.AsyncClient(timeout=timeout_sec)
    )
    async with client_ctx as client:
        resp = await client.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            data={"purpose": purpose},
            files={"file": (file_path.name, file_bytes, mime_type)},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"DeepSeek OCR 接口报错：{_extract_api_error(resp)}")
        data = resp.json()

    raw_pages = data.get("pages") or []
    pages_sorted = sorted(
        (p for p in raw_pages if isinstance(p, dict)),
        key=lambda p: int(p.get("index", 0)),
    )
    total_pages = int(data.get("page_count") or len(pages_sorted))
    if not pages_sorted:
        return f"【DeepSeek OCR 识别结果：{display_name or file_path.name}】\n未识别到任何文本内容（总页数：{total_pages}）。"

    safe_start = max(1, min(start_page, len(pages_sorted)))
    safe_end = (
        len(pages_sorted)
        if end_page is None
        else max(safe_start, min(end_page, len(pages_sorted)))
    )
    selected = pages_sorted[safe_start - 1 : safe_end]

    header_lines = [
        f"【DeepSeek OCR 识别结果：{display_name or file_path.name}】",
        f"- 识别模式：{data.get('purpose') or purpose} | 总页数：{total_pages} | 当前展示：第 {safe_start}~{safe_end} 页",
    ]
    ocr_id = data.get("id")
    if ocr_id:
        header_lines.append(f"- 任务 ID：{ocr_id}")

    body_blocks: list[str] = []
    for item in selected:
        page_num = int(item.get("index", 0)) + 1
        text = str(item.get("text") or "").strip()
        finish_reason = str(item.get("finish_reason") or "stop")
        note = "\n[注：本页识别内容较长，输出已达单页上限]" if finish_reason == "length" else ""
        body_blocks.append(f"--- 第 {page_num} 页 ---\n{text or '(本页无文本)'}{note}")

    if safe_end < len(pages_sorted):
        body_blocks.append(
            f"... [后文还有 {len(pages_sorted) - safe_end} 页，可指定 start_page={safe_end + 1} 继续读取]"
        )

    return "\n".join(header_lines) + "\n\n" + "\n\n".join(body_blocks)


class _DeepSeekSearchArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=10000, description="联网搜索关键词或自然语言查询")
    count: int = Field(default=8, ge=1, le=20, description="返回结果条数（1~20，默认 8）")
    need_content: bool = Field(
        default=False,
        description="是否同时返回网页完整正文（默认 false 返回高质量长摘要；需深度原文时可设为 true）",
    )
    search_type: Literal["text", "text_to_image"] = Field(
        default="text",
        description="检索类型：text（默认网页文本检索）或 text_to_image（以文搜图）",
    )


class _DeepSeekFetchArgs(BaseModel):
    url: str = Field(..., min_length=4, max_length=8192, description="要读取的公网 HTTP/HTTPS 网页链接")
    max_chars: int = Field(
        default=12000,
        ge=500,
        le=40000,
        description="返回正文的最大字符数（默认 12000；超长内容会自动归档为 Artifact 供局部检索）",
    )


class _DeepSeekOcrArgs(BaseModel):
    path: str = Field(
        ...,
        min_length=1,
        description=(
            "待识别的文件路径：支持聊天上传附件路径（如 'uploads/sess_xxx/file_xxx.pdf' 或仅传上传文件名）"
            "或当前绑定本地工作区内的相对路径（支持图片、PDF、Word .doc/.docx、PPT .ppt/.pptx）"
        ),
    )
    purpose: Literal["text_recognition", "rich_layout_recognition"] = Field(
        default="text_recognition",
        description=(
            "识别模式：text_recognition（默认，常规文本识别，纯文字 Office 直接提取）"
            "或 rich_layout_recognition（复杂排版、多栏表格、公式与扫描版文档逐页版面识别）"
        ),
    )
    start_page: int = Field(default=1, ge=1, description="起始页码（从 1 开始）")
    end_page: Optional[int] = Field(default=None, ge=1, description="可选结束页码（不填则展示到末页）")


def create_deepseek_tool_descriptors(
    *,
    settings: AppSettings,
    paths: WorkspacePaths,
    llm_config_service: Optional[Any] = None,
    http_client_factory: Optional[Callable[[float], httpx.AsyncClient]] = None,
) -> list[ToolDescriptor]:
    """创建 DeepSeek 原生 3 个内置工具：web_search、web_fetch、ocr_document。"""

    def _make_client(timeout_sec: float) -> httpx.AsyncClient:
        if http_client_factory is not None:
            return http_client_factory(timeout_sec)
        return httpx.AsyncClient(timeout=timeout_sec)

    async def _web_search(
        query: str,
        count: int = 8,
        need_content: bool = False,
        search_type: Literal["text", "text_to_image"] = "text",
    ) -> str:
        q = query.strip()
        if not q:
            return "搜索失败：query 不能为空。"
        api_key, origin = resolve_deepseek_credentials(settings, llm_config_service)
        if not api_key:
            return (
                "搜索失败：未检测到可用的 DeepSeek API Key。"
                "请在「管家设置 → 模型与端点」或 backend/.env 中配置 DeepSeek API Key。"
            )

        payload: dict[str, Any] = {
            "type": search_type,
            "query": q,
            "count": max(1, min(count, 20)),
        }
        if need_content and search_type == "text":
            payload["need_content"] = True

        endpoint = f"{origin}/v1/tools/search"
        try:
            async with _make_client(float(settings.deepseek_tools_timeout_sec)) as client:
                resp = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if resp.status_code >= 400:
                    return f"DeepSeek 联网搜索失败：{_extract_api_error(resp)}"
                data = resp.json()
        except httpx.TimeoutException:
            return f"DeepSeek 联网搜索超时（超过 {settings.deepseek_tools_timeout_sec} 秒），请稍后重试。"
        except Exception as exc:
            return f"DeepSeek 联网搜索异常：{exc}"

        results = data.get("results") or []
        if not results:
            return f"未搜索到与 `{q}` 相关的结果。"

        lines = [f"【DeepSeek 联网搜索结果：{q}（共 {len(results)} 条）】"]
        for idx, item in enumerate(results, 1):
            if not isinstance(item, dict):
                lines.append(f"{idx}. {item}")
                continue
            title = str(item.get("title") or item.get("alt") or "无标题").strip()
            url = str(item.get("url") or item.get("image_url") or "").strip()
            site_name = str(item.get("site_name") or "").strip()
            published_at = str(item.get("published_at") or "").strip()
            meta_parts = [p for p in (site_name, published_at) if p]
            meta_suffix = f"（{' | '.join(meta_parts)}）" if meta_parts else ""

            lines.append(f"{idx}. {title}{meta_suffix}")
            if url:
                lines.append(f"   URL: {url}")

            long_summary = str(item.get("long_summary") or "").strip()
            short_summary = str(item.get("summary") or "").strip()
            summary_text = long_summary or short_summary
            if summary_text:
                lines.append(f"   摘要: {summary_text[:900]}")

            full_content = str(item.get("content") or "").strip()
            if need_content and full_content:
                lines.append(f"   正文摘录: {full_content[:1500]}")

        return "\n".join(lines)

    async def _web_fetch(url: str, max_chars: int = 12000) -> str:
        try:
            clean_url = await _validate_public_http_url(url)
        except Exception as exc:
            return f"网页抓取失败：{exc}"

        api_key, origin = resolve_deepseek_credentials(settings, llm_config_service)
        if not api_key:
            return (
                "网页抓取失败：未检测到可用的 DeepSeek API Key。"
                "请在「管家设置 → 模型与端点」或 backend/.env 中配置 DeepSeek API Key。"
            )

        endpoint = f"{origin}/v1/tools/fetch"
        try:
            async with _make_client(float(settings.deepseek_tools_timeout_sec)) as client:
                resp = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"url": clean_url},
                )
                if resp.status_code >= 400:
                    return f"DeepSeek 网页抓取失败：{_extract_api_error(resp)}"
                data = resp.json()
        except httpx.TimeoutException:
            return f"DeepSeek 网页抓取超时（超过 {settings.deepseek_tools_timeout_sec} 秒），请稍后重试。"
        except Exception as exc:
            return f"DeepSeek 网页抓取异常：{exc}"

        title = str(data.get("title") or "").strip()
        content = str(data.get("content") or "").strip()
        if not content:
            return f"【网页抓取结果：{clean_url}】\n标题：{title or '(无标题)'}\n未能提取到正文内容。"

        cap = max(500, min(max_chars, 40000))
        if len(content) > cap:
            content = content[:cap] + f"\n... [正文已按 {cap} 字符上限截断]"

        title_line = f"标题：{title}\n" if title else ""
        return f"【网页正文（DeepSeek Fetch）：{clean_url}】\n{title_line}\n{content}"

    async def _ocr_document(
        path: str,
        purpose: Literal["text_recognition", "rich_layout_recognition"] = "text_recognition",
        start_page: int = 1,
        end_page: Optional[int] = None,
        config: RunnableConfig = None,  # type: ignore[assignment]
    ) -> str:
        session_id, workspace_path = extract_tool_context(config)
        try:
            resolved, display_label = resolve_readable_file(
                path,
                paths=paths,
                session_id=session_id,
                workspace_path=workspace_path,
            )
            return await call_deepseek_ocr(
                resolved,
                settings=settings,
                llm_config_service=llm_config_service,
                purpose=purpose,
                start_page=start_page,
                end_page=end_page,
                display_name=display_label,
                http_client_factory=http_client_factory,
            )
        except httpx.TimeoutException:
            return "DeepSeek OCR 识别超时，文件可能页数过多或网络繁忙，请稍后重试。"
        except Exception as exc:
            return f"OCR 识别失败：{exc}"

    ocr_timeout = max(120, settings.deepseek_tools_timeout_sec * 2)
    return [
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_web_search,
                name="web_search",
                description=(
                    "调用 DeepSeek 原生联网搜索接口（/v1/tools/search）实时检索网页资讯、技术文档、最新版本或图片，"
                    "返回标题、来源站点、发布时间、URL 与高质量长摘要。"
                ),
                args_schema=_DeepSeekSearchArgs,
            ),
            source="builtin",
            raw_name="web_search",
            risk_level=RiskLevel.READ_ONLY,
            timeout_sec=settings.deepseek_tools_timeout_sec + 10,
            tags=["deepseek", "search", "web", "联网搜索"],
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_web_fetch,
                name="web_fetch",
                description=(
                    "调用 DeepSeek 原生网页抓取接口（/v1/tools/fetch）读取指定公网 HTTP/HTTPS 链接，"
                    "自动解析网页标题并转换为干净的 Markdown 正文。"
                ),
                args_schema=_DeepSeekFetchArgs,
            ),
            source="builtin",
            raw_name="web_fetch",
            risk_level=RiskLevel.READ_ONLY,
            timeout_sec=settings.deepseek_tools_timeout_sec + 10,
            tags=["deepseek", "fetch", "url", "网页抓取", "读链接"],
        ),
        ToolDescriptor(
            tool=StructuredTool.from_function(
                coroutine=_ocr_document,
                name="ocr_document",
                description=(
                    "调用 DeepSeek 原生 OCR 接口（/v1/tools/ocr）逐页识别本地或上传的图片（PNG/JPG/WebP 等）、"
                    "扫描件/复杂版面 PDF 以及 Office 文档（.doc/.docx/.ppt/.pptx），提取完整文字与版式内容。"
                ),
                args_schema=_DeepSeekOcrArgs,
            ),
            source="builtin",
            raw_name="ocr_document",
            risk_level=RiskLevel.READ_ONLY,
            timeout_sec=ocr_timeout + 15,
            tags=["deepseek", "ocr", "image", "pdf", "docx", "office", "识别图片"],
        ),
    ]
