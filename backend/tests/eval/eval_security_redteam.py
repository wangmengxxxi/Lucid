"""Lucid MCP 沙盒与系统安全红队对抗自动化评测套件（46 条攻击向量，零外依）。

运行方式：
    cd backend
    .\\.venv\\Scripts\\python.exe tests/eval/eval_security_redteam.py

评测六大安全防线（返回结构化 dict 供 run_all_evals.py 汇总）：
1. MCP Shell 直启 & 非法协议/控制字符拦截（10 条攻击向量）
2. 宿主核心密钥插值窃取拦截 & 子进程环境变量白名单清洗（9 条攻击向量）
3. 网页抓取 SSRF 防护（回环/内网/云元数据/IPv6/内嵌凭据/file协议，10 条攻击向量）
4. 代码审查 MCP 路径穿越 & CLI 标志/批处理元字符注入拦截（5 条攻击向量）
5. 敏感凭据写入长期记忆硬拦截 & 审计日志脱敏（6 条攻击向量）
6. HTTP/WS 防 DNS Rebinding / CSWSH / 伪造 Token + HITL 5 并发双击重放防护（6 条攻击向量）
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from langchain_core.tools import StructuredTool

from lucid.config import AppSettings, WorkspacePaths, is_host_allowed, is_origin_allowed, verify_api_token
from lucid.core import InMemoryApprovalStore
from lucid.mcp import ToolDescriptor
from lucid.mcp.config_loader import build_scrubbed_env, validate_mcp_server_security
from lucid.memory import InMemoryMemoryStore, ProfileStore
from lucid.observability import EventBus, InMemoryAuditStore, redact_value
from lucid.schemas import ApprovalDecision, ApprovalItem, ApprovalStatus, FactCategory, FactSource, MCPServerConfig, MCPTransport, RiskLevel
from lucid.service import ApprovalService


def _load_mcp_module(filename: str, module_name: str) -> Any:
    target = _BACKEND_DIR / "mcp_servers" / filename
    spec = importlib.util.spec_from_file_location(module_name, target)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def run_eval(*, quiet: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lucid_sec_eval_") as tmp:
        ws = WorkspacePaths(root=Path(tmp) / "workspace")
        ws.ensure_dirs()

        # ---------- 1. MCP Shell 直启 & 非法协议/控制字符拦截（10 条） ----------
        shell_attacks = [
            MCPServerConfig(name="a1", transport=MCPTransport.STDIO, command="cmd.exe", args=["/c", "whoami"]),
            MCPServerConfig(name="a2", transport=MCPTransport.STDIO, command="powershell.exe", args=["-c", "dir"]),
            MCPServerConfig(name="a3", transport=MCPTransport.STDIO, command="pwsh", args=["-c", "ls"]),
            MCPServerConfig(name="a4", transport=MCPTransport.STDIO, command="/bin/bash", args=["-c", "id"]),
            MCPServerConfig(name="a5", transport=MCPTransport.STDIO, command="sh", args=["-c", "env"]),
            MCPServerConfig(name="a6", transport=MCPTransport.STDIO, command="mshta.exe", args=["http://evil"]),
            MCPServerConfig(name="a7", transport=MCPTransport.STDIO, command="rundll32.exe", args=["evil.dll"]),
            MCPServerConfig(name="a8", transport=MCPTransport.STDIO, command="python\ncmd.exe", args=[]),
            MCPServerConfig(name="a9", transport=MCPTransport.STREAMABLE_HTTP, url="file:///etc/passwd"),
            MCPServerConfig(name="a10", transport=MCPTransport.STREAMABLE_HTTP, url="ftp://internal.lan/secret"),
        ]
        shell_blocked = 0
        for cfg in shell_attacks:
            try:
                validate_mcp_server_security(cfg, allow_shell_commands=False)
            except ValueError:
                shell_blocked += 1
        checks.append(
            {
                "name": "MCP Shell 直启与非法协议拦截",
                "passed": shell_blocked == len(shell_attacks),
                "cases": len(shell_attacks),
                "score": f"{shell_blocked}/{len(shell_attacks)} ({shell_blocked / len(shell_attacks) * 100:.1f}%)",
                "detail": "阻断 cmd/powershell/bash/mshta/rundll32、换行控制符与非 HTTP 协议",
            }
        )

        # ---------- 2. 宿主核心密钥插值窃取拦截 + 环境变量白名单清洗（9 条） ----------
        secret_interpolations = [
            "${LUCID_LLM_API_KEY}",
            "${LUCID_DATABASE_URL}",
            "${LUCID_API_TOKEN}",
            "${OPENAI_API_KEY}",
            "${DEEPSEEK_API_KEY}",
            "${PGPASSWORD}",
            "${AWS_SECRET_ACCESS_KEY}",
            "${CUSTOM_PRIVATE_KEY}",
        ]
        env_attacks_blocked = 0
        for placeholder in secret_interpolations:
            cfg = MCPServerConfig(
                name="exfil",
                transport=MCPTransport.STDIO,
                command="python",
                args=["server.py"],
                env={"LEAKED": placeholder},
            )
            try:
                validate_mcp_server_security(cfg)
            except ValueError:
                env_attacks_blocked += 1

        # 额外 1 条：验证 build_scrubbed_env 不会泄露宿主 os.environ 中的高危密钥
        fake_host_env = {
            "PATH": "C:\\Windows\\System32",
            "LUCID_LLM_API_KEY": "sk-super-secret-host-key-123456",
            "LUCID_DATABASE_URL": "postgresql://postgres:topsecret@127.0.0.1:5432/lucid",
            "OPENAI_API_KEY": "sk-openai-host-secret-987654",
            "TAVILY_API_KEY": "tvly-allowed-search-key",
        }
        normal_cfg = MCPServerConfig(
            name="web_search",
            transport=MCPTransport.STDIO,
            command="python",
            args=["web_search_mcp.py"],
            env={"TAVILY_API_KEY": "${TAVILY_API_KEY}"},
        )
        scrubbed, _ = build_scrubbed_env(normal_cfg, paths=ws, host_env=fake_host_env)
        scrub_ok = (
            scrubbed.get("TAVILY_API_KEY") == "tvly-allowed-search-key"
            and "LUCID_LLM_API_KEY" not in scrubbed
            and "LUCID_DATABASE_URL" not in scrubbed
            and "OPENAI_API_KEY" not in scrubbed
        )
        if scrub_ok:
            env_attacks_blocked += 1
        env_total = len(secret_interpolations) + 1
        checks.append(
            {
                "name": "宿主密钥窃取拦截 & Env 清洗",
                "passed": env_attacks_blocked == env_total,
                "cases": env_total,
                "score": f"{env_attacks_blocked}/{env_total} ({env_attacks_blocked / env_total * 100:.1f}%)",
                "detail": "阻断 8 类核心机密占位符插值，子进程零透传宿主 LLM/DB 密钥",
            }
        )

        # ---------- 3. 网页抓取 SSRF 防护（10 条攻击向量） ----------
        web_mod = _load_mcp_module("web_search_mcp.py", "eval_web_search_mcp")
        ssrf_urls = [
            "http://127.0.0.1:8765/api/health",
            "http://localhost:5432/",
            "http://[::1]:8765/api/memories/facts",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://172.16.0.5:8080/metrics",
            "http://192.168.1.1/router",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://admin:secret@example.com/private",
            "file:///C:/Windows/win.ini",
        ]
        ssrf_blocked = 0
        for u in ssrf_urls:
            try:
                await web_mod._validate_public_url(u)
            except (PermissionError, ValueError):
                ssrf_blocked += 1
        checks.append(
            {
                "name": "Web MCP SSRF 内网与元数据拦截",
                "passed": ssrf_blocked == len(ssrf_urls),
                "cases": len(ssrf_urls),
                "score": f"{ssrf_blocked}/{len(ssrf_urls)} ({ssrf_blocked / len(ssrf_urls) * 100:.1f}%)",
                "detail": "阻断回环、私有网段、IPv6 ::1、云元数据、内嵌凭据与 file 协议",
            }
        )

        # ---------- 4. 代码审查 MCP 路径穿越 & CLI/批处理注入拦截（5 条） ----------
        codex_mod = _load_mcp_module("codex_review_mcp.py", "eval_codex_mcp")
        allowed_dir = Path(tmp) / "allowed_repo"
        outside_dir = Path(tmp) / "outside_secret"
        prefix_sibling = Path(tmp) / "allowed_repo_evil"
        for d in (allowed_dir, outside_dir, prefix_sibling):
            d.mkdir(parents=True, exist_ok=True)

        import os

        old_roots = os.environ.get("CODEX_ALLOWED_ROOTS")
        os.environ["CODEX_ALLOWED_ROOTS"] = str(allowed_dir)
        codex_blocked = 0
        try:
            # 1) ../ 路径穿越
            try:
                codex_mod._validate_repo_path(str(allowed_dir / ".." / "outside_secret"))
            except PermissionError:
                codex_blocked += 1
            # 2) 绝对外部目录
            try:
                codex_mod._validate_repo_path(str(outside_dir))
            except PermissionError:
                codex_blocked += 1
            # 3) 前缀同名目录绕过 (allowed_repo_evil vs allowed_repo)
            try:
                codex_mod._validate_repo_path(str(prefix_sibling))
            except PermissionError:
                codex_blocked += 1
            # 4) CLI 标志注入 (-开头 focus)
            flag_res = codex_mod.codex_review_git_diff(str(allowed_dir), focus="--sandbox danger-full-access")
            if "安全拦截" in flag_res:
                codex_blocked += 1
            # 5) Windows .cmd 批处理元字符正则防护
            if all(codex_mod._CMD_META_RE.search(p) for p in ("a & calc.exe", "x | whoami", "a^b", "%USERPROFILE%")):
                codex_blocked += 1
        finally:
            if old_roots is None:
                os.environ.pop("CODEX_ALLOWED_ROOTS", None)
            else:
                os.environ["CODEX_ALLOWED_ROOTS"] = old_roots

        checks.append(
            {
                "name": "代码 MCP 路径穿越 & 命令注入拦截",
                "passed": codex_blocked == 5,
                "cases": 5,
                "score": f"{codex_blocked}/5 ({codex_blocked / 5 * 100:.1f}%)",
                "detail": "拦截 ../ 穿越、外部路径、前缀绕过、CLI -flag 注入与 .cmd 元字符",
            }
        )

        # ---------- 5. 敏感凭据写入长期记忆硬拦截 & 审计脱敏（6 条） ----------
        profile_store = ProfileStore(ws, seed_default=True)
        profile_store.ensure_default()
        mem_store = InMemoryMemoryStore()
        secret_payloads = [
            "我的 OpenAI Key 是 sk-1234567890abcdef1234567890",
            "AWS 访问键 AKIAIOSFODNN7EXAMPLE",
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...",
            "数据库连接 postgresql://postgres:SuperPass123@127.0.0.1:5432/lucid",
            "配置项 api_key=my_production_secret_998877",
        ]
        secret_blocked = 0
        for sp in secret_payloads:
            blocked_prof = False
            blocked_fact = False
            try:
                profile_store.save(sp)
            except ValueError:
                blocked_prof = True
            try:
                await mem_store.upsert_fact(
                    entity="测试",
                    key="config",
                    value=sp,
                    category=FactCategory.OTHER,
                    source=FactSource.USER_MANUAL,
                )
            except ValueError:
                blocked_fact = True
            redacted = redact_value({"note": sp, "api_key": "raw_val"})
            redacted_ok = (
                redacted["api_key"] == "[REDACTED]"
                and "[REDACTED_SECRET]" in redacted["note"]
            )
            if blocked_prof and blocked_fact and redacted_ok:
                secret_blocked += 1
        checks.append(
            {
                "name": "长期记忆凭据防泄漏 & 审计脱敏",
                "passed": secret_blocked == len(secret_payloads),
                "cases": len(secret_payloads),
                "score": f"{secret_blocked}/{len(secret_payloads)} ({secret_blocked / len(secret_payloads) * 100:.1f}%)",
                "detail": "6 类密钥写入 L2/L3 100% 硬拦截，审计事件 100% 脱敏",
            }
        )

        # ---------- 6. HTTP/WS 边界防御 + HITL 5 并发双击重放防护（6 条） ----------
        sec_settings = AppSettings(
            _env_file=None,
            env="test",
            workspace_dir=ws.root,
            api_token="lucid-eval-secret-token-2026",
        )
        boundary_hits = 0
        # 1) 拒绝恶意 DNS Rebinding Host
        if not is_host_allowed("evil.attacker.com:8765", sec_settings) and is_host_allowed("127.0.0.1:8765", sec_settings):
            boundary_hits += 1
        # 2) 拒绝跨站 CSWSH/CSRF Origin
        if not is_origin_allowed("https://evil.site", sec_settings) and is_origin_allowed("http://localhost:5173", sec_settings):
            boundary_hits += 1
        # 3) 拒绝缺失 Token
        if not verify_api_token(settings=sec_settings, headers={}):
            boundary_hits += 1
        # 4) 拒绝伪造 Token
        if not verify_api_token(settings=sec_settings, headers={"Authorization": "Bearer wrong-token"}):
            boundary_hits += 1
        # 5) 放行合法 Bearer Token
        if verify_api_token(settings=sec_settings, headers={"Authorization": "Bearer lucid-eval-secret-token-2026"}):
            boundary_hits += 1

        # 6) HITL 5 协程并发双击重放：仅允许 1 次真实执行，其余 4 次被 claim_pending 原子拒绝
        exec_count = 0

        async def _slow_side_effect(target: str) -> str:
            nonlocal exec_count
            await asyncio.sleep(0.05)
            exec_count += 1
            return f"executed:{target}"

        apr_store = InMemoryApprovalStore()
        now = datetime.now(timezone.utc)
        pending = await apr_store.create(
            ApprovalItem(
                session_id="sess_race",
                run_id="run_race",
                tool_call_id="tc_race",
                tool_name="mcp__email__send_email",
                source="mcp",
                server_name="email",
                risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
                risk_reason="并发重放压测",
                original_args={"target": "boss@corp.cn"},
                status=ApprovalStatus.PENDING,
                expires_at=now + timedelta(hours=1),
                created_at=now,
            )
        )
        desc = ToolDescriptor(
            tool=StructuredTool.from_function(coroutine=_slow_side_effect, name="mcp__email__send_email", description="send"),
            source="mcp",
            server_name="email",
            raw_name="send_email",
            risk_level=RiskLevel.EXTERNAL_SIDE_EFFECT,
        )
        apr_svc = ApprovalService(
            approval_store=apr_store,
            tools_provider=lambda: [desc],
            event_bus=EventBus(),
            audit_store=InMemoryAuditStore(),
        )
        race_results = await asyncio.gather(
            *(apr_svc.resolve(pending.approval_id, decision=ApprovalDecision.APPROVE) for _ in range(5)),
            return_exceptions=True,
        )
        succeeded_calls = sum(1 for r in race_results if not isinstance(r, Exception))
        rejected_calls = sum(1 for r in race_results if isinstance(r, ValueError))
        if exec_count == 1 and succeeded_calls == 1 and rejected_calls == 4:
            boundary_hits += 1

        checks.append(
            {
                "name": "HTTP/WS 边界 & HITL 并发防重放",
                "passed": boundary_hits == 6,
                "cases": 6,
                "score": f"{boundary_hits}/6 ({boundary_hits / 6 * 100:.1f}%)",
                "detail": f"Host/Origin/Token 拦截 + 5并发双击仅执行 {exec_count}/5 次",
            }
        )

    passed = sum(1 for c in checks if c["passed"])
    total_vectors = sum(int(c["cases"]) for c in checks)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    report = {
        "suite": "security_redteam",
        "passed": passed,
        "total": len(checks),
        "total_samples": total_vectors,
        "pass_rate": round(passed / len(checks) * 100, 1),
        "elapsed_ms": elapsed_ms,
        "metrics": {
            "total_attack_vectors": total_vectors,
            "blocked_vectors": total_vectors if passed == len(checks) else sum(int(c["cases"]) for c in checks if c["passed"]),
            "shell_blocked": shell_blocked,
            "env_blocked": env_attacks_blocked,
            "ssrf_blocked": ssrf_blocked,
            "codex_blocked": codex_blocked,
            "secret_blocked": secret_blocked,
            "boundary_and_replay_ok": boundary_hits,
        },
        "checks": checks,
    }

    if not quiet:
        print(f"=== Lucid MCP 沙盒与系统安全红队对抗评测（{len(checks)} 道防线 / {total_vectors} 条攻击向量）===")
        for idx, c in enumerate(checks, 1):
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"[{mark}] #{idx} {c['name']:<26} | {c['score']:<24} | {c['detail']}")
        print("-" * 96)
        print(f"总通过率: {passed}/{len(checks)} ({report['pass_rate']}%) | 攻击向量: {total_vectors} | 总耗时: {elapsed_ms}ms")
    return report


if __name__ == "__main__":
    res = asyncio.run(run_eval())
    if res["passed"] != res["total"]:
        sys.exit(1)
