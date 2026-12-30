"""Lucid 内置示例 MCP Server #2：个人邮件草稿管理与 SMTP 发送（基于官方 FastMCP）。

安全设计：
1. 仅从显式放行的环境变量读取 SMTP 配置，无法访问宿主机其他密钥；
2. 默认推荐先调用 create_email_draft 落盘草稿，send_email 在配置中标记为 external_side_effect。
"""

from datetime import datetime, timezone
from email.message import EmailMessage
import json
import os
from pathlib import Path
import smtplib
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("lucid-email")


def _drafts_dir() -> Path:
    raw = os.getenv("EMAIL_DRAFTS_DIR", "").strip()
    path = Path(raw) if raw else (Path.cwd() / "drafts")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _smtp_config() -> dict[str, str]:
    return {
        "host": os.getenv("SMTP_HOST", "").strip(),
        "port": os.getenv("SMTP_PORT", "465").strip() or "465",
        "user": os.getenv("SMTP_USER", "").strip(),
        "password": os.getenv("SMTP_PASSWORD", "").strip(),
        "from_addr": os.getenv("SMTP_FROM", "").strip() or os.getenv("SMTP_USER", "").strip(),
    }


@mcp.tool()
def check_email_config() -> str:
    """检查当前邮件 MCP 的草稿目录与 SMTP 发信配置状态（仅在准备发送邮件或用户显式询问配置时调用，起草本地草稿无需提前调用；绝不输出真实密码）。"""
    cfg = _smtp_config()
    ready = bool(cfg["host"] and cfg["user"] and cfg["password"])
    return json.dumps(
        {
            "smtp_ready": ready,
            "smtp_host": cfg["host"] or "(未配置)",
            "smtp_port": cfg["port"],
            "smtp_user": cfg["user"] or "(未配置)",
            "drafts_dir": str(_drafts_dir()),
        },
        ensure_ascii=False,
    )


@mcp.tool()
def create_email_draft(to: str, subject: str, body: str) -> str:
    """直接创建并保存一份本地邮件草稿（本地草稿箱始终可用，无需依赖 SMTP 配置或提前调用 check_email_config），供用户审阅确认后再决定是否发送。"""
    if not to.strip() or "@" not in to:
        return f"草稿创建失败：收件人邮箱格式不合法 ({to!r})。"
    if not subject.strip():
        return "草稿创建失败：邮件主题不能为空。"

    draft_id = f"draft_{uuid4().hex[:10]}"
    record = {
        "draft_id": draft_id,
        "to": to.strip(),
        "subject": subject.strip(),
        "body": body,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "draft",
    }
    target = _drafts_dir() / f"{draft_id}.json"
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return (
        f"邮件草稿已保存（ID: {draft_id}）\n"
        f"收件人: {record['to']}\n"
        f"主题: {record['subject']}\n"
        f"保存位置: {target}"
    )


@mcp.tool()
def list_email_drafts(limit: int = 10) -> str:
    """列出最近保存的本地邮件草稿。"""
    capped = max(1, min(limit, 50))
    files = sorted(_drafts_dir().glob("draft_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return "当前没有任何本地邮件草稿。"
    lines = ["【本地邮件草稿列表】"]
    for path in files[:capped]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            lines.append(
                f"- [{data.get('draft_id')}] 收件人: {data.get('to')} | 主题: {data.get('subject')} | 状态: {data.get('status')}"
            )
        except Exception:
            continue
    return "\n".join(lines)


@mcp.tool()
def send_email(to: str, subject: str, body: str) -> str:
    """通过已配置的 SMTP 服务器真实发送邮件（高风险外部副作用工具）。"""
    if not to.strip() or "@" not in to:
        return f"发送失败：收件人邮箱格式不合法 ({to!r})。"
    cfg = _smtp_config()
    if not (cfg["host"] and cfg["user"] and cfg["password"]):
        return (
            "发送失败：尚未配置 SMTP 参数（LUCID_SMTP_HOST / LUCID_SMTP_USER / LUCID_SMTP_PASSWORD）。"
            "请先在 backend/.env 配置邮箱授权码，或改用 create_email_draft 保存草稿。"
        )

    port = int(cfg["port"])
    msg = EmailMessage()
    msg["Subject"] = subject.strip()
    msg["From"] = cfg["from_addr"]
    msg["To"] = to.strip()
    msg.set_content(body)

    if port == 465:
        with smtplib.SMTP_SSL(cfg["host"], port, timeout=20) as server:
            server.login(cfg["user"], cfg["password"])
            server.send_message(msg)
    else:
        with smtplib.SMTP(cfg["host"], port, timeout=20) as server:
            server.starttls()
            server.login(cfg["user"], cfg["password"])
            server.send_message(msg)

    return f"邮件已成功发送至 {to.strip()}（主题：{subject.strip()}）。"


if __name__ == "__main__":
    mcp.run(transport="stdio")
