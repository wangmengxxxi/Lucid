"""Lucid Phase 3 四层记忆与冲突治理自动化评测脚本。

运行方式：
    cd backend
    .\\.venv\\Scripts\\python.exe tests/eval/eval_memory_quality.py

评测维度（6 项可量化指标）：
1. 精确事实命中率（联系人邮箱/生日、仓库路径精准召回）
2. 锁定记忆零覆写率（后台提炼撞上用户锁定事实时 100% 挂起冲突不覆写）
3. 闲聊与局部变换零误召回率（意图门控阻断上下文噪音）
4. 冲突提醒暴露准确率（高危动作前将 pending_review 透明注入上下文）
5. 跨会话情景回忆与过时降权准确率（最新修复结论压过已过时缺陷）
6. 大信息 Artifact 引用按需定位准确率（15,000+ 字输出截留为卡片并精准检索深处行）
"""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import time

_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from lucid.config import WorkspacePaths
from lucid.memory import (
    InMemoryArtifactStore,
    InMemoryMemoryStore,
    MemoryConsolidator,
    MemoryRecallEngine,
    NullEmbeddingClient,
    ProfileStore,
)
from lucid.schemas import FactCategory, FactSource, FactStatus
from lucid.service import MemoryService


async def run_eval() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lucid_mem_eval_") as tmp:
        paths = WorkspacePaths(root=Path(tmp) / "workspace")
        paths.ensure_dirs()
        store = InMemoryMemoryStore()
        artifacts = InMemoryArtifactStore(paths)
        embed = NullEmbeddingClient()
        svc = MemoryService(
            profile_store=ProfileStore(paths),
            memory_store=store,
            artifact_store=artifacts,
            embedding_client=embed,
            recall_engine=MemoryRecallEngine(memory_store=store, embedding_client=embed, min_score=0.22),
            consolidator=MemoryConsolidator(memory_store=store, embedding_client=embed),
        )

        # 预置典型管家记忆数据
        await svc.upsert_fact(
            entity="老王",
            key="email",
            value="laowang@corp.cn",
            category=FactCategory.CONTACT,
            source=FactSource.USER_MANUAL,
        )
        await svc.upsert_fact(
            entity="老王",
            key="birthday",
            value="5月12日",
            category=FactCategory.CONTACT,
            source=FactSource.USER_MANUAL,
        )
        await svc.upsert_fact(
            entity="Lucid",
            key="local_path",
            value="F:\\agent_project\\lucid",
            category=FactCategory.PROJECT,
            source=FactSource.USER_MANUAL,
        )

        ep_old = await svc.create_episode(
            title="昨日 Codex 审查发现 RemoveMessage 丢历史隐患",
            summary="审查 graph.py 发现触发裁剪后会删除 Checkpoint 消息导致前端历史缺失。",
            entities=["Lucid"],
            tags=["codex", "review"],
            importance=4,
            event_time=datetime.now(timezone.utc) - timedelta(days=2),
        )
        ep_new = await svc.create_episode(
            title="已完成 lucid_messages 独立全量表解耦改造",
            summary="Phase 3 新增 lucid_messages 独立表，裁剪 Checkpoint 不再影响前端历史回放。",
            entities=["Lucid"],
            tags=["memory", "codex"],
            importance=5,
            supersedes_id=ep_old.episode_id,
        )

        results: list[tuple[str, bool, str]] = []

        # 指标 1：精确事实命中率
        b_fact = await svc.recall_for_turn("帮我查一下老王的邮箱和生日，准备发祝福")
        ok1 = any("laowang@corp.cn" in i.snippet for i in b_fact.recall_items) and any(
            "5月12日" in i.snippet for i in b_fact.recall_items
        )
        results.append(("精确事实精准召回", ok1, f"命中 {len(b_fact.facts)} 条精确事实"))

        # 指标 2：锁定记忆零覆写率
        conf_res = await svc.upsert_fact(
            entity="老王",
            key="email",
            value="wrong_guess@noise.net",
            category=FactCategory.CONTACT,
            source=FactSource.AUTO_EXTRACTED,
        )
        active_email = (await svc.list_facts(entity="老王", keyword="email"))[0].value
        ok2 = conf_res.action == "conflict_pending" and active_email == "laowang@corp.cn"
        results.append(("锁定记忆防覆写保护", ok2, f"action={conf_res.action}, active={active_email}"))

        # 指标 3：闲聊与局部变换零误召回
        casual_queries = ["你好", "谢谢！", "好的收到", "翻译成英文", "润色一下"]
        false_positives = 0
        for q in casual_queries:
            b = await svc.recall_for_turn(q)
            if b.recall_items:
                false_positives += 1
        ok3 = false_positives == 0
        results.append(("闲聊/短变换零误召回", ok3, f"误召回 {false_positives}/{len(casual_queries)}"))

        # 指标 4：冲突提醒暴露准确率
        b_conf = await svc.recall_for_turn("立刻给老王发邮件同步进度")
        ok4 = bool(b_conf.conflict_warnings) and any(i.has_conflict for i in b_conf.recall_items)
        results.append(("高危前冲突提醒暴露", ok4, f"告警条数={len(b_conf.conflict_warnings)}"))

        # 指标 5：跨会话情景回忆 & 最新方案压过旧方案
        b_ep = await svc.recall_for_turn("上次 Codex 审查提到的 RemoveMessage 历史缺失现在解决了吗？")
        ok5 = bool(b_ep.episodes) and b_ep.episodes[0].episode.episode_id == ep_new.episode_id
        results.append(("跨会话情景回忆与演进排序", ok5, f"Top1={b_ep.episodes[0].episode.title if b_ep.episodes else '无'}"))

        # 指标 6：大信息 Artifact 引用归档与深处定位
        huge_doc = "\n".join(
            [f"log line {i}: normal heartbeat ok" for i in range(1, 350)]
            + ["LINE_350_TARGET: 发现数据库连接池泄露点位于 database.py:92"]
            + [f"log line {i}: tail ok" for i in range(351, 420)]
        )
        card, meta = await svc.offload_large_output(
            session_id="eval_sess",
            content=huge_doc,
            source_tool="codex_analyze_repo",
            threshold_chars=2000,
        )
        assert meta is not None
        search_res = await svc.search_artifact_content(meta.artifact_id, query="LINE_350_TARGET")
        ok6 = (
            len(card) < 2000
            and search_res is not None
            and search_res.total_hits == 1
            and "database.py:92" in search_res.hits[0].snippet
        )
        results.append(
            (
                "大信息引用归档与精准检索",
                ok6,
                f"原文 {len(huge_doc)} 字 → 卡片 {len(card)} 字，命中行 {search_res.hits[0].line_number if (search_res and search_res.hits) else -1}",
            )
        )

    passed = sum(1 for _, ok, _ in results if ok)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    print(f"=== Lucid Phase 3 四层记忆与冲突治理自动化评测（共 {len(results)} 项）===")
    for idx, (name, ok, detail) in enumerate(results, 1):
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] #{idx} {name:<18} | {detail}")
    print("-" * 72)
    print(f"总通过率: {passed}/{len(results)} ({passed / len(results) * 100:.1f}%) | 总耗时: {elapsed_ms}ms")
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_eval())
