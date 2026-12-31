"""透明事件脱敏、文本敏感凭据检测与长度安全裁剪工具。"""

import re
from typing import Any

_SENSITIVE_KEYWORDS = (
    "api_key",
    "apikey",
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
    "credential",
)

# 明确的 LLM Token 计量数值键白名单（仅当值为数字或 None 时放行，避免把 Token 计数误脱敏成 [REDACTED]）
_SAFE_TOKEN_METRIC_KEYS = frozenset(
    {
        "estimated_tokens",
        "folded_saved_tokens",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_tokens",
        "prompt_tokens",
        "completion_tokens",
        "max_run_tokens",
    }
)

DEFAULT_MAX_STR_LEN = 4000

# 文本级敏感凭据检测正则（阻断密钥/私钥/数据库连接密码泄漏至长期记忆或审计日志）
_SECRET_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{16,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("dsn_with_password", re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|redis|mongodb)://[^:\s]+:[^@\s]+@")),
    (
        "kv_secret_assign",
        re.compile(r"(?i)\b(?:api[_-]?key|password|passwd|secret|access[_-]?token)\s*[:=]\s*['\"]?[^\s'\",;]{8,}"),
    ),
)


def contains_sensitive_secret(text: str) -> str | None:
    """检测文本是否包含高危凭据，命中时返回规则名称，否则返回 None。"""
    if not text:
        return None
    for name, pattern in _SECRET_TEXT_PATTERNS:
        if pattern.search(text):
            return name
    return None


def redact_text_secrets(text: str) -> str:
    """将文本中命中的敏感凭据替换为 [REDACTED_SECRET]，保留其他可读信息。"""
    if not text:
        return text
    redacted = text
    for _, pattern in _SECRET_TEXT_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


def redact_value(value: Any, max_str_len: int = DEFAULT_MAX_STR_LEN) -> Any:
    """递归脱敏敏感键名对应的值，并限制过长文本防止审计表或 WebSocket 膨胀。"""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_lower = str(key).lower()
            is_safe_metric = (
                key_lower in _SAFE_TOKEN_METRIC_KEYS
                and (item is None or (isinstance(item, (int, float)) and not isinstance(item, bool)))
            )
            if not is_safe_metric and any(word in key_lower for word in _SENSITIVE_KEYWORDS):
                sanitized[str(key)] = "[REDACTED]"
            else:
                sanitized[str(key)] = redact_value(item, max_str_len=max_str_len)
        return sanitized
    if isinstance(value, list):
        return [redact_value(item, max_str_len=max_str_len) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item, max_str_len=max_str_len) for item in value]
    if isinstance(value, str):
        cleaned = redact_text_secrets(value)
        if len(cleaned) > max_str_len:
            return cleaned[:max_str_len] + f"... [truncated {len(cleaned) - max_str_len} chars]"
        return cleaned
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_value(str(value), max_str_len=max_str_len)
