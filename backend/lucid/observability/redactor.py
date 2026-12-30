"""透明事件脱敏与长度安全裁剪工具。"""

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

DEFAULT_MAX_STR_LEN = 4000


def redact_value(value: Any, max_str_len: int = DEFAULT_MAX_STR_LEN) -> Any:
    """递归脱敏敏感键名对应的值，并限制过长文本防止审计表或 WebSocket 膨胀。"""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_lower = str(key).lower()
            if any(word in key_lower for word in _SENSITIVE_KEYWORDS):
                sanitized[str(key)] = "[REDACTED]"
            else:
                sanitized[str(key)] = redact_value(item, max_str_len=max_str_len)
        return sanitized
    if isinstance(value, list):
        return [redact_value(item, max_str_len=max_str_len) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item, max_str_len=max_str_len) for item in value]
    if isinstance(value, str):
        if len(value) > max_str_len:
            return value[:max_str_len] + f"... [truncated {len(value) - max_str_len} chars]"
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_value(str(value), max_str_len=max_str_len)
