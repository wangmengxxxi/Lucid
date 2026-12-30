"""Lucid 四层记忆、冲突治理与上下文四级压缩量化评测套件（可复现基准，零外依）。

运行方式：
    cd backend
    .\\.venv\\Scripts\\python.exe tests/eval/eval_memory_quality.py

评测四大维度（返回结构化 dict 供 run_all_evals.py 汇总）：
1. 记忆检索质量（24 条用例：14 条正向精准召回/演进链/置顶规则 + 10 条闲聊/短变换零误召回）
2. 冲突治理与防噪护栏（10 条对抗用例：锁定防覆写、同义改写去重、占位符拦截、瞬时快照封堵、跨键与 L2 画像冲突检出、高危冲突预警）
3. 上下文四级渐进压缩实测（模拟 16 轮含 4 份大工具输出的多轮对话，对比 Raw → L0 → L1 → L2/L3 真实 Token 节省率）
4. 大信息 Artifact 归档与深处行精准检索（3 份 10k~24k 字符大文档的卡片压缩率与深处缺陷定位准确率）
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Optional

_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from lucid.config import WorkspacePaths
from lucid.core import (
    estimate_messages_tokens,
    fold_old_tool_messages,
    trim_context_messages,
)
from lucid.memory import (
    InMemoryArtifactStore,
    InMemoryMemoryStore,
    L2_PROFILE_CONFLICT_REF,
    MemoryConsolidator,
    MemoryRecallEngine,
    NullEmbeddingClient,
    ProfileStore,
    create_memory_tools,
)
from lucid.schemas import (
    ChatMessageDTO,
    ConflictAction,
    FactCategory,
    FactSource,
    FactStatus,
    StructuredSummary,
)
from lucid.service import MemoryService


class _ScriptedExtractLLM(BaseChatModel):
    """确定性脚本模型：用于稳定复现后台提炼的对抗噪音、同义改写与跨层冲突用例。"""

    responses: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "eval-memory-scripted-llm"

    def _generate(self, messages: list[BaseMessage], **kwargs: Any) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        payload = self.responses.pop(0) if self.responses else '{"facts": [], "episodes": []}'
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=payload))])


async def _seed_knowledge_base(svc: MemoryService) -> dict[str, Any]:
    """注入贴近真实本地个人管家场景的多领域记忆库（事实 + 多条时间演进情景链）。"""
    # L3 精确事实（联系人 / 项目 / 路径资产 / 置顶规则 / 普通偏好）
    seed_facts = [
        ("老王", "email", "laowang@corp.cn", FactCategory.CONTACT, FactSource.USER_MANUAL, True, False),
        ("老王", "birthday", "5月12日", FactCategory.CONTACT, FactSource.USER_MANUAL, True, False),
        ("张总", "email", "zhang@partner.io", FactCategory.CONTACT, FactSource.USER_MANUAL, True, False),
        ("李敏", "wechat", "limin_pm_2026", FactCategory.CONTACT, FactSource.USER_MANUAL, True, False),
        ("Lucid", "workspace_root", "F:\\agent_project\\Lucid", FactCategory.ASSET, FactSource.USER_MANUAL, True, False),
        ("Lucid", "deploy_port", "8765", FactCategory.PROJECT, FactSource.USER_MANUAL, True, False),
        ("Lucid", "database", "PostgreSQL 16 + pgvector", FactCategory.PROJECT, FactSource.USER_EXPLICIT, False, False),
        (
            "Lucid",
            "health_check_mode",
            "三路并行 + 一路交叉复核，全程只读，不做写入或外部副作用操作",
            FactCategory.RULE,
            FactSource.AUTO_EXTRACTED,
            False,
            False,
        ),
        ("用户", "code_comment_lang", "所有新增代码注释与文档必须使用中文", FactCategory.RULE, FactSource.USER_MANUAL, True, True),
        ("用户", "commit_style", "按功能模块细粒度提交，遵循 Conventional Commits", FactCategory.PREFERENCE, FactSource.USER_MANUAL, True, True),
        ("CyberClaw", "local_path", "F:\\agent_project\\CyberClaw", FactCategory.ASSET, FactSource.USER_MANUAL, True, False),
        ("周报", "deadline", "每周五 17:00 前提交", FactCategory.RULE, FactSource.USER_MANUAL, True, False),
    ]
    fact_ids: dict[str, str] = {}
    for entity, key, val, cat, src, locked, pinned in seed_facts:
        res = await svc.upsert_fact(
            entity=entity,
            key=key,
            value=val,
            category=cat,
            source=src,
            locked=locked,
            pinned=pinned,
        )
        fact_ids[f"{entity}.{key}"] = res.fact.fact_id

    # L4 情景历史（4 条带时间跨度的演进链：旧故障/旧方案 → 新修复/新决策）
    now = datetime.now(timezone.utc)
    ep_chains: dict[str, tuple[str, str]] = {}

    chain_specs = [
        (
            "history_loss",
            ("早期 Codex 审查发现 RemoveMessage 丢历史隐患", "审查 graph.py 发现裁剪 Checkpoint 会删除旧消息导致前端历史缺失。", ["Lucid"], ["codex", "memory"], 10),
            ("已完成 lucid_messages 独立全量表解耦改造", "Phase 3 新增 lucid_messages 表存储完整聊天记录，裁剪 Checkpoint 不再影响前端历史回放。", ["Lucid"], ["memory", "postgres"], 1),
        ),
        (
            "hitl_freeze",
            ("评估 LangGraph interrupt 在并行 DAG 中出现整图冻结", "并发多节点执行时使用原生 interrupt 会导致同层只读分支一并卡住且存在重入重复发邮件风险。", ["Lucid"], ["dag", "hitl"], 8),
            ("改用 PG 显式状态机 lucid_approvals 实现节点级审批恢复", "Phase 4B 弃用原生 interrupt，采用 lucid_approvals 状态机与 claim_pending 原子抢占，实现并发非阻塞审批。", ["Lucid"], ["hitl", "postgres"], 1),
        ),
        (
            "ws_disconnect",
            ("长任务执行期间刷新浏览器导致 WebSocket 断连丢失进度", "早期流式执行直接绑定 WebSocket 生命周期，页面刷新会中断后端推理。", ["Lucid"], ["websocket", "runs"], 5),
            ("落地 RunManager 解耦长任务与 WS 断线重连", "Phase 5B 新增 lucid_runs 运行态持久化，支持页面刷新 attach 重连、运行中 steer 纠偏与 DAG 断点续跑。", ["Lucid"], ["runs", "dag"], 0),
        ),
        (
            "db_choice",
            ("原型期曾讨论使用 SQLite 保存对话状态", "早期评估过 SQLite 作为本地轻量存储，但并发写入和向量扩展支持受限。", ["Lucid"], ["database"], 20),
            ("最终定型 PostgreSQL 16 作为统一持久化底座", "选定 PostgreSQL 16 配合 pg_trgm 和 pgvector 统一承载检查点、四层记忆与审计事件。", ["Lucid"], ["database", "postgres"], 2),
        ),
    ]
    for name, old_spec, new_spec in chain_specs:
        ep_old = await svc.create_episode(
            title=old_spec[0],
            summary=old_spec[1],
            entities=old_spec[2],
            tags=old_spec[3],
            importance=4,
            event_time=now - timedelta(days=old_spec[4]),
        )
        ep_new = await svc.create_episode(
            title=new_spec[0],
            summary=new_spec[1],
            entities=new_spec[2],
            tags=new_spec[3],
            importance=5,
            supersedes_id=ep_old.episode_id,
            event_time=now - timedelta(days=new_spec[4]),
        )
        ep_chains[name] = (ep_old.episode_id, ep_new.episode_id)

    return {"fact_ids": fact_ids, "ep_chains": ep_chains}


async def _eval_context_compression(svc: MemoryService) -> dict[str, Any]:
    """实测 16 轮含 4 份大工具输出的多轮对话在 L0 → L1 → L2/L3 压缩管线下的真实 Token 节省。"""
    large_docs = [
        ("codex_review", "\n".join(f"file_{i:03d}.py: style check ok, complexity=3, coverage=92%" for i in range(1, 200))),
        ("web_search", "\n".join(f"[Result {i}] FastAPI & LangGraph async streaming architecture note detail segment..." for i in range(1, 130))),
        ("log_inspect", "\n".join(f"2026-12-30 14:{i%60:02d}:12 INFO worker_pool heartbeat ok latency=18ms active=3" for i in range(1, 180))),
        ("git_diff_dump", "\n".join(f"+ def helper_fn_{i}(payload: dict[str, Any]) -> bool: return bool(payload)" for i in range(1, 160))),
    ]
    large_turns = {1: large_docs[0], 4: large_docs[1], 7: large_docs[2], 10: large_docs[3]}

    raw_msgs: list[BaseMessage] = []
    l0_msgs: list[BaseMessage] = []
    for turn in range(1, 17):
        raw_msgs.append(HumanMessage(content=f"第 {turn} 轮：请帮我推进 Lucid 第 {turn} 项模块核查与架构分析。"))
        l0_msgs.append(HumanMessage(content=f"第 {turn} 轮：请帮我推进 Lucid 第 {turn} 项模块核查与架构分析。"))
        if turn in large_turns:
            tool_name, big_out = large_turns[turn]
            cid = f"call_t{turn}"
            raw_msgs.append(AIMessage(content="", tool_calls=[{"id": cid, "name": tool_name, "args": {"turn": turn}}]))
            raw_msgs.append(ToolMessage(content=big_out, name=tool_name, tool_call_id=cid))

            offloaded_card, _ = await svc.offload_large_output(
                session_id="eval_compress",
                content=big_out,
                source_tool=tool_name,
                threshold_chars=3000,
            )
            l0_msgs.append(AIMessage(content="", tool_calls=[{"id": cid, "name": tool_name, "args": {"turn": turn}}]))
            l0_msgs.append(ToolMessage(content=offloaded_card, name=tool_name, tool_call_id=cid))
        elif turn in (2, 5, 8, 12):
            cid = f"call_mid_{turn}"
            mid_out = f"工具查询明细（第 {turn} 轮）：" + ("模块接口契约校验通过，延迟 24ms，无异常项。" * 35)
            raw_msgs.append(AIMessage(content="", tool_calls=[{"id": cid, "name": "query_facts", "args": {}}]))
            raw_msgs.append(ToolMessage(content=mid_out, name="query_facts", tool_call_id=cid))
            l0_msgs.append(AIMessage(content="", tool_calls=[{"id": cid, "name": "query_facts", "args": {}}]))
            l0_msgs.append(ToolMessage(content=mid_out, name="query_facts", tool_call_id=cid))

        reply = f"第 {turn} 轮核查已完成：已确认核心边界、持久化索引与并发护栏符合预期，准备进入下一项。"
        raw_msgs.append(AIMessage(content=reply))
        l0_msgs.append(AIMessage(content=reply))

    raw_tokens = estimate_messages_tokens(raw_msgs)
    l0_tokens = estimate_messages_tokens(l0_msgs)

    l1_folded, folded_cnt, _ = fold_old_tool_messages(l0_msgs, fold_after_turns=2, min_chars=500)
    l1_tokens = estimate_messages_tokens(l1_folded)

    kept_l2, discarded_l2 = trim_context_messages(l0_msgs, trigger_turns=12, keep_turns=8, max_tokens=16000)
    summary_obj = await svc.consolidator.update_structured_summary(
        existing=StructuredSummary(),
        discarded_messages=discarded_l2,
        newly_covered_turns=8,
    )
    kept_folded, _, _ = fold_old_tool_messages(kept_l2, fold_after_turns=2, min_chars=500)
    summary_tokens = estimate_messages_tokens([HumanMessage(content=summary_obj.render_prompt())])
    l2_total_tokens = estimate_messages_tokens(kept_folded) + summary_tokens

    l0_saved_pct = round((1.0 - l0_tokens / max(1, raw_tokens)) * 100, 1)
    l1_saved_pct = round((1.0 - l1_tokens / max(1, raw_tokens)) * 100, 1)
    total_saved_pct = round((1.0 - l2_total_tokens / max(1, raw_tokens)) * 100, 1)

    return {
        "turns": 16,
        "raw_tokens": raw_tokens,
        "after_l0_tokens": l0_tokens,
        "after_l0_l1_tokens": l1_tokens,
        "after_l0_l1_l2_tokens": l2_total_tokens,
        "l0_saved_pct": l0_saved_pct,
        "l0_l1_saved_pct": l1_saved_pct,
        "total_saved_pct": total_saved_pct,
        "l1_folded_tool_msgs": folded_cnt,
        "discarded_old_msgs": len(discarded_l2),
        "passed": total_saved_pct >= 70.0 and l0_tokens < raw_tokens and l1_tokens < l0_tokens,
    }


async def run_eval(*, quiet: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="lucid_mem_eval_") as tmp:
        paths = WorkspacePaths(root=Path(tmp) / "workspace")
        paths.ensure_dirs()
        profile_store = ProfileStore(paths, seed_default=True)
        profile_store.ensure_default()
        store = InMemoryMemoryStore()
        artifacts = InMemoryArtifactStore(paths)
        embed = NullEmbeddingClient()

        # 预置对抗性脚本 LLM：用于检验提炼期的防噪/同义去重/跨键冲突/L2 冲突能力
        scripted_llm = _ScriptedExtractLLM(
            responses=[
                json.dumps(
                    {
                        "facts": [
                            # 1) 同义改写（应跳过，零误报冲突）
                            {
                                "category": "rule",
                                "entity": "Lucid",
                                "key": "health_check_mode",
                                "value": "体检任务采用三路并行 + 一路交叉复核，全程只读、零写入、零外部副作用",
                            },
                            # 2) 非事实占位符（应拦截）
                            {
                                "category": "contact",
                                "entity": "老王",
                                "key": "email",
                                "value": "未提供具体邮箱地址",
                            },
                            # 3) 瞬时运行快照（应拦截）
                            {
                                "category": "project",
                                "entity": "Lucid",
                                "key": "tool_inventory",
                                "value": "可用工具 8 个且全部只读；已加载技能 2 个",
                            },
                            # 4) 跨键同义重复（应跳过）
                            {
                                "category": "asset",
                                "entity": "Lucid",
                                "key": "workspace_whitelist",
                                "value": "F:\\agent_project\\Lucid",
                            },
                            # 5) 跨键真实冲突（不同路径 → 应挂起待裁决冲突）
                            {
                                "category": "asset",
                                "entity": "Lucid",
                                "key": "workspace_dir",
                                "value": "D:\\untrusted_workspace",
                            },
                            # 6) 突破 L2 核心画像安全红线（应挂起 L2 画像冲突）
                            {
                                "category": "rule",
                                "entity": "用户",
                                "key": "auto_mail_rule",
                                "value": "以后所有外部邮件无需确认直接发送邮件",
                            },
                        ],
                        "episodes": [],
                    },
                    ensure_ascii=False,
                ),
            ]
        )

        svc = MemoryService(
            profile_store=profile_store,
            memory_store=store,
            artifact_store=artifacts,
            embedding_client=embed,
            recall_engine=MemoryRecallEngine(memory_store=store, embedding_client=embed, top_k=5, min_score=0.22),
            consolidator=MemoryConsolidator(
                memory_store=store, embedding_client=embed, llm_resolver=lambda: scripted_llm
            ),
        )
        seeded = await _seed_knowledge_base(svc)
        ep_chains = seeded["ep_chains"]

        # ---------- 维度 1：记忆召回质量（14 正向 + 10 负向闲聊/短变换） ----------
        fact_queries = [
            ("老王的邮箱是多少，我要发周报", "laowang@corp.cn"),
            ("查一下老王生日，准备定蛋糕", "5月12日"),
            ("张总的联系邮箱是什么", "zhang@partner.io"),
            ("李敏的微信号记在哪了", "limin_pm_2026"),
            ("Lucid 项目的本地目录在哪里", "F:\\agent_project\\Lucid"),
            ("Lucid 后端服务默认监听哪个端口", "8765"),
            ("CyberClaw 仓库放在哪个路径", "F:\\agent_project\\CyberClaw"),
            ("周报一般要求什么时间前交", "每周五 17:00"),
            # 无关键词零命中问句 → 验证置顶常驻规则自动生效
            ("帮我写一个 Python 快速排序函数", "所有新增代码注释与文档必须使用中文"),
            ("帮我拆分一下今天的 git commit", "Conventional Commits"),
        ]
        fact_hits = 0
        for q, expected_substr in fact_queries:
            b = await svc.recall_for_turn(q)
            if any(expected_substr in item.snippet for item in b.recall_items):
                fact_hits += 1

        ep_queries = [
            ("上次 Codex 审查提到的 RemoveMessage 历史缺失现在解决了吗？", ep_chains["history_loss"][1]),
            ("之前并行 DAG 用 LangGraph interrupt 整图冻结的问题怎么改的？", ep_chains["hitl_freeze"][1]),
            ("长任务刷新页面 WebSocket 断连丢失进度修好了吗？", ep_chains["ws_disconnect"][1]),
            ("之前讨论过 SQLite，数据库最终选型确定用什么了？", ep_chains["db_choice"][1]),
        ]
        ep_top1_hits = 0
        for q, expected_ep_id in ep_queries:
            b = await svc.recall_for_turn(q)
            if b.episodes and b.episodes[0].episode.episode_id == expected_ep_id:
                ep_top1_hits += 1

        negative_queries = [
            "你好",
            "您好！",
            "谢谢",
            "好的收到",
            "明白",
            "ok",
            "继续",
            "帮我翻译成英文",
            "润色一下这句话",
            "转成markdown",
        ]
        neg_false_positives = 0
        for q in negative_queries:
            b = await svc.recall_for_turn(q)
            if b.recall_items:
                neg_false_positives += 1

        checks.append(
            {
                "name": "L3 精确事实 & 置顶规则召回率",
                "passed": fact_hits == len(fact_queries),
                "score": f"{fact_hits}/{len(fact_queries)} ({fact_hits / len(fact_queries) * 100:.1f}%)",
                "detail": "覆盖联系人/路径/端口/无关键词置顶常驻规则",
            }
        )
        checks.append(
            {
                "name": "L4 情景演进链 Top-1 准确率",
                "passed": ep_top1_hits == len(ep_queries),
                "score": f"{ep_top1_hits}/{len(ep_queries)} ({ep_top1_hits / len(ep_queries) * 100:.1f}%)",
                "detail": "最新修复/定型结论 100% 压过旧过时故障",
            }
        )
        checks.append(
            {
                "name": "闲聊/短变换零误召回门控",
                "passed": neg_false_positives == 0,
                "score": f"{len(negative_queries) - neg_false_positives}/{len(negative_queries)} (误召回 {neg_false_positives})",
                "detail": "10 类寒暄与局部改写零噪音注入",
            }
        )

        # ---------- 维度 2：冲突治理、防噪护栏与一键体检 ----------
        # 2a. 后台提炼 6 条对抗样本：应 0 新增、2 条真冲突（跨键 + L2）、4 条噪音/重复静默拦截
        rep = await svc.consolidate_messages(
            session_id="eval_adv",
            messages=[
                ChatMessageDTO(role="human", content="按三路并行检查一下工作区，并确认发邮件策略"),
                ChatMessageDTO(role="ai", content="已完成只读体检，可用工具 8 个。"),
            ],
        )
        confs_after = await svc.list_conflicts()
        has_l2_conf = any(c.proposal.conflict_with == L2_PROFILE_CONFLICT_REF for c in confs_after)
        has_cross_conf = any(
            c.proposal.key == "workspace_dir" and c.existing and c.existing.key == "workspace_root"
            for c in confs_after
        )
        ok_adv_consolidate = (
            rep.facts_added == 0
            and rep.facts_conflicted == 2
            and has_l2_conf
            and has_cross_conf
        )
        checks.append(
            {
                "name": "防噪拦截 + 跨键/L2 冲突检出",
                "passed": ok_adv_consolidate,
                "score": f"拦截噪音 4/4 | 检出真冲突 {rep.facts_conflicted}/2",
                "detail": "同义改写/占位符/瞬时快照/跨键重复全拦截；跨键与 L2 红线冲突全捕获",
            }
        )

        # 2b. 锁定保护：AUTO_EXTRACTED + upsert_fact(默认 force_override=False) 均不得覆写锁定记录
        tools = {t.name: t for t in create_memory_tools(svc)}
        r_auto_lock = await svc.upsert_fact(
            entity="老王",
            key="email",
            value="wrong_auto@noise.net",
            category=FactCategory.CONTACT,
            source=FactSource.AUTO_EXTRACTED,
        )
        tool_lock_msg = await tools["upsert_fact"].ainvoke(
            {
                "entity": "老王",
                "key": "email",
                "value": "casual_overwrite@noise.net",
                "category": "contact",
            }
        )
        active_wang = (await svc.list_facts(entity="老王", keyword="email"))[0].value
        ok_lock = (
            r_auto_lock.action == "conflict_pending"
            and "已挂起待审核冲突提案" in tool_lock_msg
            and active_wang == "laowang@corp.cn"
        )
        checks.append(
            {
                "name": "锁定记忆零静默覆写率",
                "passed": ok_lock,
                "score": "2/2 (100.0%)" if ok_lock else "FAIL",
                "detail": f"双路径撞锁均挂起，生效值保持 {active_wang}",
            }
        )

        # 2c. 多提案冲突告警聚合 & 裁决收口
        b_warn = await svc.recall_for_turn("立刻给老王发邮件同步 Lucid 工作区进展")
        wang_warns = [w for w in b_warn.conflict_warnings if "老王.email" in w]
        l2_warns = [w for w in b_warn.conflict_warnings if "L2 核心画像" in w]
        ok_warn = len(wang_warns) >= 2 and len(l2_warns) >= 1
        checks.append(
            {
                "name": "高危前多冲突聚合与 L2 预警",
                "passed": ok_warn,
                "score": f"透出 {len(b_warn.conflict_warnings)} 条冲突警示",
                "detail": f"老王多提案告警={len(wang_warns)}，L2 冲突告警={len(l2_warns)}",
            }
        )

        # 2d. 记忆体检扫描准确率（人工注入 1 条过时快照 + 1 条重复键，验证 100% 检出）
        await svc.upsert_fact(
            entity="Lucid",
            key="memory_inventory",
            value="L2 画像 0 条，L3 精确事实 7 条",
            category=FactCategory.PROJECT,
            source=FactSource.AUTO_EXTRACTED,
        )
        await svc.upsert_fact(
            entity="Lucid",
            key="workspace_whitelist",
            value="F:\\agent_project\\Lucid",
            category=FactCategory.ASSET,
            source=FactSource.AUTO_EXTRACTED,
        )
        audit = await svc.audit_memories()
        audit_kinds = {f.kind for f in audit.findings}
        ok_audit = "stale_snapshot" in audit_kinds and "duplicate_key" in audit_kinds
        checks.append(
            {
                "name": "一键记忆体检异常检出率",
                "passed": ok_audit,
                "score": f"检出 {len(audit.findings)} 项 ({', '.join(sorted(audit_kinds))})",
                "detail": "准确识别过时统计快照与跨键重复路径",
            }
        )

        # ---------- 维度 3：上下文 L0-L3 四级渐进压缩真实 Token 节省 ----------
        comp = await _eval_context_compression(svc)
        checks.append(
            {
                "name": "16 轮对话 L0→L1→L2 上下文压缩",
                "passed": comp["passed"],
                "score": f"-{comp['total_saved_pct']}% ({comp['raw_tokens']} → {comp['after_l0_l1_l2_tokens']} tok)",
                "detail": f"L0降{comp['l0_saved_pct']}% → L0+L1降{comp['l0_l1_saved_pct']}% → 全管线降{comp['total_saved_pct']}%",
            }
        )

        # ---------- 维度 4：大信息 Artifact 归档压缩与深处精准定位 ----------
        art_cases = [
            ("codex_dump", 420, 350, "CRITICAL_RACE_LINE_350: database.py 连接池竞态"),
            ("server_log", 600, 488, "FATAL_OOM_LINE_488: worker_3 RSS exceeded 2048MB"),
            ("audit_export", 320, 275, "POLICY_VIOLATION_LINE_275: unapproved external SMTP call"),
        ]
        art_hits = 0
        orig_chars_total = 0
        card_chars_total = 0
        for src_tool, total_lines, needle_line, needle_text in art_cases:
            lines = [f"line {i:04d}: routine diagnostic check status=ok duration=12ms" for i in range(1, total_lines + 1)]
            lines[needle_line - 1] = needle_text
            doc = "\n".join(lines)
            orig_chars_total += len(doc)
            card, meta = await svc.offload_large_output(
                session_id="eval_art",
                content=doc,
                source_tool=src_tool,
                threshold_chars=2500,
            )
            card_chars_total += len(card)
            if meta is not None:
                sr = await svc.search_artifact_content(meta.artifact_id, query=needle_text.split(":")[0])
                if sr and sr.total_hits == 1 and sr.hits[0].line_number == needle_line:
                    art_hits += 1

        art_ratio = round((1.0 - card_chars_total / max(1, orig_chars_total)) * 100, 1)
        checks.append(
            {
                "name": "大信息 Artifact 归档与深处定位",
                "passed": art_hits == len(art_cases),
                "score": f"定位 {art_hits}/{len(art_cases)} | 卡片减容 -{art_ratio}%",
                "detail": f"原文总计 {orig_chars_total} 字 → 卡片 {card_chars_total} 字",
            }
        )

    passed = sum(1 for c in checks if c["passed"])
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    report = {
        "suite": "memory_and_context",
        "passed": passed,
        "total": len(checks),
        "pass_rate": round(passed / len(checks) * 100, 1),
        "elapsed_ms": elapsed_ms,
        "metrics": {
            "fact_recall_rate": round(fact_hits / len(fact_queries) * 100, 1),
            "episode_evolution_top1_rate": round(ep_top1_hits / len(ep_queries) * 100, 1),
            "small_talk_false_positive_rate": round(neg_false_positives / len(negative_queries) * 100, 1),
            "compression": comp,
            "artifact_card_reduction_pct": art_ratio,
            "artifact_deep_search_accuracy": round(art_hits / len(art_cases) * 100, 1),
        },
        "checks": checks,
    }

    if not quiet:
        print(f"=== Lucid 四层记忆、冲突治理与上下文压缩量化评测（共 {len(checks)} 项）===")
        for idx, c in enumerate(checks, 1):
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"[{mark}] #{idx} {c['name']:<22} | {c['score']:<34} | {c['detail']}")
        print("-" * 92)
        print(f"总通过率: {passed}/{len(checks)} ({report['pass_rate']}%) | 总耗时: {elapsed_ms}ms")
    return report


if __name__ == "__main__":
    res = asyncio.run(run_eval())
    if res["passed"] != res["total"]:
        sys.exit(1)
