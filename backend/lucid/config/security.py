"""本地管理面 HTTP/WebSocket 安全边界校验（防 DNS Rebinding、CSRF、CSWSH 与可选 Bearer Token 鉴权）。"""

from __future__ import annotations

import secrets
from typing import Mapping, Optional
from urllib.parse import urlsplit

from .settings import AppSettings


def _extract_host_without_port(raw_host: str) -> str:
    host = raw_host.strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host
    return host.split(":", 1)[0]


def build_allowed_hosts(settings: AppSettings) -> set[str]:
    """返回允许访问本地后端的 Host 白名单（阻断恶意域名 DNS Rebinding）。"""
    allowed = {"127.0.0.1", "localhost", "::1", "testserver", "tauri.localhost"}
    configured = _extract_host_without_port(settings.host)
    if configured and configured not in ("0.0.0.0", "::"):
        allowed.add(configured)
    for origin in settings.cors_origins:
        parsed = urlsplit(origin.strip())
        if parsed.hostname:
            allowed.add(parsed.hostname.lower())
    return allowed


def build_allowed_origins(settings: AppSettings) -> set[str]:
    """返回允许跨域/WebSocket 握手的 Origin 白名单（默认兼容 Windows/macOS Tauri 2 桌面端）。"""
    allowed = {
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
        *(o.strip().rstrip("/").lower() for o in settings.cors_origins if o.strip()),
    }
    port = settings.port
    for h in ("127.0.0.1", "localhost", settings.host.strip().lower()):
        if h and h not in ("0.0.0.0", "::"):
            allowed.add(f"http://{h}:{port}")
            allowed.add(f"https://{h}:{port}")
    return allowed


def is_host_allowed(raw_host: Optional[str], settings: AppSettings) -> bool:
    """校验 HTTP/WS 请求的 Host 头。"""
    if not raw_host:
        return True
    host_only = _extract_host_without_port(raw_host)
    return host_only in build_allowed_hosts(settings)


def is_origin_allowed(raw_origin: Optional[str], settings: AppSettings) -> bool:
    """校验浏览器的 Origin 头（不存在时视为非浏览器本地客户端，由 Token/Host 保护）。"""
    if not raw_origin:
        return True
    normalized = raw_origin.strip().rstrip("/").lower()
    return normalized in build_allowed_origins(settings)


def verify_api_token(
    *,
    settings: AppSettings,
    headers: Mapping[str, str],
    query_token: Optional[str] = None,
) -> bool:
    """若配置了 LUCID_API_TOKEN，使用常量时间比较校验 Bearer / X-Lucid-Token / 查询参数令牌。"""
    expected = settings.api_token.strip()
    if not expected:
        return True

    candidates: list[str] = []
    auth_header = headers.get("authorization") or headers.get("Authorization") or ""
    if auth_header.lower().startswith("bearer "):
        candidates.append(auth_header[7:].strip())
    header_token = headers.get("x-lucid-token") or headers.get("X-Lucid-Token") or ""
    if header_token.strip():
        candidates.append(header_token.strip())
    if query_token and query_token.strip():
        candidates.append(query_token.strip())

    return any(secrets.compare_digest(c, expected) for c in candidates)
