"""Lucid 内置示例 MCP Server #1：联网搜索与网页正文提取（基于官方 FastMCP）。

运行方式：由 Lucid MCPManager 通过 stdio 子进程拉起，仅接收显式放行的搜索 API Key。
优先级：Tavily (TAVILY_API_KEY) -> 博查 Bocha (BOCHA_API_KEY，国内直连中文强) -> Brave Search (BRAVE_API_KEY) -> DuckDuckGo HTML 免密钥回退。
"""

import asyncio
from html import unescape
import ipaddress
import os
import re
import socket
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("lucid-web-search")

_MAX_FETCH_BYTES = 2 * 1024 * 1024  # 2 MB 上限防超大响应 OOM
_MAX_REDIRECTS = 5
_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
    }
)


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


async def _validate_public_url(url: str) -> str:
    """严格 SSRF 防护：仅放行公网可路由 HTTP/HTTPS 目标，阻断回环、内网、链路本地及云元数据地址。"""
    target = url.strip()
    parsed = urlparse(target)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"仅支持合法的 http/https 链接，收到 {url!r}")
    if parsed.username or parsed.password:
        raise ValueError("安全拦截：禁止抓取包含内嵌凭据的 URL。")

    hostname = parsed.hostname.strip().lower().rstrip(".")
    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise PermissionError(f"安全拦截：禁止访问本地或内网域名 {hostname!r}。")

    # 若直接为字面 IP，立即校验
    try:
        ipaddress.ip_address(hostname)
        if not _is_public_ip(hostname):
            raise PermissionError(f"安全拦截：禁止访问非公网 IP 地址 {hostname!r}。")
        return target
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = await asyncio.to_thread(
            socket.getaddrinfo, hostname, port, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise ValueError(f"域名解析失败：{hostname} ({exc})") from exc

    resolved_ips = {str(info[4][0]) for info in infos if info and info[4]}
    if not resolved_ips:
        raise ValueError(f"域名未解析到有效地址：{hostname}")
    for ip_str in resolved_ips:
        if not _is_public_ip(ip_str):
            raise PermissionError(
                f"安全拦截：域名 {hostname!r} 解析到非公网地址 {ip_str}，已拒绝访问以防 SSRF。"
            )
    return target

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_DDG_LINK_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_DDG_SNIPPET_RE = re.compile(
    r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>',
    re.DOTALL | re.IGNORECASE,
)


def _strip_html(raw_html: str) -> str:
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    cleaned = _TAG_RE.sub(" ", cleaned)
    cleaned = unescape(cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _unwrap_ddg_url(href: str) -> str:
    parsed = urlparse(href)
    qs = parse_qs(parsed.query)
    if "uddg" in qs and qs["uddg"]:
        return unquote(qs["uddg"][0])
    return href


@mcp.tool()
async def web_search(query: str, max_results: int = 5) -> str:
    """联网搜索资料，返回标题、摘要与链接。支持 Tavily / 博查 Bocha / Brave Search API 或免密钥回退检索。"""
    q = query.strip()
    if not q:
        return "搜索失败：query 不能为空。"
    limit = max(1, min(max_results, 10))
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    bocha_key = os.getenv("BOCHA_API_KEY", "").strip()
    brave_key = os.getenv("BRAVE_API_KEY", "").strip()

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        # 1. Tavily AI Search API（每月 1000 次免费额度，专为 Agent 优化）
        if tavily_key:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily_key, "query": q, "max_results": limit},
            )
            resp.raise_for_status()
            data = resp.json()
            items = data.get("results") or []
            if not items:
                return f"未搜索到与 `{q}` 相关的结果。"
            lines = [f"【Tavily 搜索结果：{q}】"]
            for idx, item in enumerate(items[:limit], 1):
                lines.append(
                    f"{idx}. {item.get('title', '无标题')}\n"
                    f"   URL: {item.get('url', '')}\n"
                    f"   摘要: {str(item.get('content', ''))[:300]}"
                )
            return "\n".join(lines)

        # 2. 博查 Bocha Web Search API（国内直连稳定、中文检索效果好）
        if bocha_key:
            resp = await client.post(
                "https://api.bochaai.com/v1/web-search",
                headers={"Authorization": f"Bearer {bocha_key}"},
                json={"query": q, "count": limit, "summary": True},
            )
            resp.raise_for_status()
            data = resp.json()
            items = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
            if not items:
                return f"未搜索到与 `{q}` 相关的结果。"
            lines = [f"【博查搜索结果：{q}】"]
            for idx, item in enumerate(items[:limit], 1):
                snippet = item.get("summary") or item.get("snippet") or ""
                lines.append(
                    f"{idx}. {item.get('name', '无标题')}\n"
                    f"   URL: {item.get('url', '')}\n"
                    f"   摘要: {str(snippet)[:300]}"
                )
            return "\n".join(lines)

        # 3. Brave Search API
        if brave_key:
            resp = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"X-Subscription-Token": brave_key, "Accept": "application/json"},
                params={"q": q, "count": limit},
            )
            resp.raise_for_status()
            data = resp.json()
            items = (data.get("web") or {}).get("results") or []
            if not items:
                return f"未搜索到与 `{q}` 相关的结果。"
            lines = [f"【Brave 搜索结果：{q}】"]
            for idx, item in enumerate(items[:limit], 1):
                lines.append(
                    f"{idx}. {item.get('title', '无标题')}\n"
                    f"   URL: {item.get('url', '')}\n"
                    f"   摘要: {str(item.get('description', ''))[:300]}"
                )
            return "\n".join(lines)

        # 4. 免密钥回退：DuckDuckGo HTML 接口（易受上游反爬/限流影响）
        resp = await client.get(
            "https://html.duckduckgo.com/html/",
            params={"q": q},
            headers={"User-Agent": "Mozilla/5.0 (compatible; LucidBot/0.1)"},
        )
        resp.raise_for_status()
        html = resp.text
        links = _DDG_LINK_RE.findall(html)
        snippets = _DDG_SNIPPET_RE.findall(html)

        if not links:
            return (
                f"未检索到与 `{q}` 直接匹配的网页结果（当前未配置搜索 API Key，"
                f"免密钥 DuckDuckGo 接口返回状态 HTTP {resp.status_code} 且触发上游防爬/频控。"
                f"请在 backend/.env 中任选配置 TAVILY_API_KEY、BOCHA_API_KEY 或 BRAVE_API_KEY 后重载 MCP 即可稳定检索）。"
            )

        lines = [f"【网页搜索结果：{q}】"]
        for idx, (href, title_html) in enumerate(links[:limit], 1):
            url = _unwrap_ddg_url(unescape(href))
            title = _strip_html(title_html)
            snippet = ""
            if idx - 1 < len(snippets):
                raw_snip = snippets[idx - 1][0] or snippets[idx - 1][1]
                snippet = _strip_html(raw_snip)[:300]
            lines.append(f"{idx}. {title}\n   URL: {url}\n   摘要: {snippet}")
        return "\n".join(lines)


@mcp.tool()
async def fetch_webpage(url: str, max_chars: int = 4000) -> str:
    """抓取指定公网 HTTP/HTTPS 网页的正文纯文本内容（内置 SSRF 防护、重定向逐跳校验与体积限制）。"""
    try:
        current_url = await _validate_public_url(url)
    except Exception as exc:
        return f"抓取失败：{exc}"

    cap = max(500, min(max_chars, 12000))
    headers = {"User-Agent": "Mozilla/5.0 (compatible; LucidBot/0.1)"}

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            async with client.stream("GET", current_url, headers=headers) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location", "").strip()
                    if not location:
                        return f"抓取失败：重定向缺少 Location 头（HTTP {resp.status_code}）。"
                    next_url = urljoin(current_url, location)
                    try:
                        current_url = await _validate_public_url(next_url)
                    except Exception as exc:
                        return f"抓取失败（重定向目标被拦截）：{exc}"
                    continue

                resp.raise_for_status()
                chunks: list[bytes] = []
                total_bytes = 0
                truncated_bytes = False
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    if total_bytes + len(chunk) > _MAX_FETCH_BYTES:
                        remain = _MAX_FETCH_BYTES - total_bytes
                        if remain > 0:
                            chunks.append(chunk[:remain])
                        truncated_bytes = True
                        break
                    chunks.append(chunk)
                    total_bytes += len(chunk)

                encoding = resp.encoding or "utf-8"
                raw_html = b"".join(chunks).decode(encoding, errors="replace")
                text = _strip_html(raw_html)
                if len(text) > cap:
                    text = text[:cap] + f"\n... [正文已截断至 {cap} 字]"
                elif truncated_bytes:
                    text += "\n... [原始网页超过 2MB 上限，已按安全上限截断]"
                return f"【网页正文：{current_url}】\n{text}"

        return f"抓取失败：重定向次数超过上限（{_MAX_REDIRECTS} 次）。"


if __name__ == "__main__":
    mcp.run(transport="stdio")
