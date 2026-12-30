"""Lucid 内置示例 MCP Server #1：联网搜索与网页正文提取（基于官方 FastMCP）。

运行方式：由 Lucid MCPManager 通过 stdio 子进程拉起，仅接收显式放行的 TAVILY_API_KEY。
当未配置 TAVILY_API_KEY 时，自动回退到免密钥的 DuckDuckGo HTML 检索接口。
"""

from html import unescape
import os
import re
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("lucid-web-search")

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
    """联网搜索资料，返回标题、摘要与链接。支持 Tavily（配置 TAVILY_API_KEY 时）或默认 DuckDuckGo 检索。"""
    q = query.strip()
    if not q:
        return "搜索失败：query 不能为空。"
    limit = max(1, min(max_results, 10))
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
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

        # 免密钥回退：DuckDuckGo HTML 接口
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
            return f"未检索到与 `{q}` 直接匹配的网页结果（可能触发检索站点频率限制，可配置 TAVILY_API_KEY 获得稳定结果）。"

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
    """抓取指定 HTTP/HTTPS 网页的正文纯文本内容（自动过滤脚本与样式）。"""
    target = url.strip()
    parsed = urlparse(target)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return f"抓取失败：仅支持合法的 http/https 链接，收到 {url!r}"
    cap = max(500, min(max_chars, 12000))

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        resp = await client.get(
            target,
            headers={"User-Agent": "Mozilla/5.0 (compatible; LucidBot/0.1)"},
        )
        resp.raise_for_status()
        text = _strip_html(resp.text)
        if len(text) > cap:
            text = text[:cap] + f"\n... [正文已截断至 {cap} 字]"
        return f"【网页正文：{target}】\n{text}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
