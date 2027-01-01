"""透明审计事件持久化存储（PostgreSQL 实现 + 测试用内存实现 + 工具成功率指标聚合）。"""

from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from lucid.config import SQLiteDatabaseManager, dt_to_iso, iso_to_dt, json_dumps, json_loads
from lucid.schemas import EventType, HarnessMetricsReport, LucidEvent, ToolMetricItem, ToolMetricsReport


class AuditEventStore(Protocol):
    """审计事件仓储接口（类比 Java Repository 接口）。"""

    async def save(self, event: LucidEvent) -> None: ...

    async def list_by_session(
        self,
        session_id: str,
        *,
        event_type: Optional[EventType] = None,
        limit: int = 200,
    ) -> list[LucidEvent]: ...

    async def list_by_run(self, run_id: str) -> list[LucidEvent]: ...

    async def delete_by_session(self, session_id: str) -> int: ...

    async def get_tool_metrics(self) -> ToolMetricsReport: ...

    async def get_harness_metrics(self) -> HarnessMetricsReport: ...


class PostgresAuditStore:
    """基于 PostgreSQL lucid_audit_events 表的透明审计仓储。"""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def save(self, event: LucidEvent) -> None:
        sql = """
            INSERT INTO lucid_audit_events (
                event_id, session_id, run_id, parent_run_id, node_id,
                step_index, event_type, duration_ms, summary, payload, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        async with self._pool.connection() as conn:
            await conn.execute(
                sql,
                (
                    event.event_id,
                    event.session_id,
                    event.run_id,
                    event.parent_run_id,
                    event.node_id,
                    event.step_index,
                    event.event_type.value,
                    event.duration_ms,
                    event.summary,
                    Jsonb(event.payload),
                    event.timestamp,
                ),
            )

    async def list_by_session(
        self,
        session_id: str,
        *,
        event_type: Optional[EventType] = None,
        limit: int = 200,
    ) -> list[LucidEvent]:
        capped_limit = max(1, min(limit, 1000))
        if event_type is not None:
            sql = """
                SELECT event_id, session_id, run_id, parent_run_id, node_id,
                       step_index, event_type, duration_ms, summary, payload, created_at
                FROM lucid_audit_events
                WHERE session_id = %s AND event_type = %s
                ORDER BY created_at ASC, step_index ASC
                LIMIT %s
            """
            params = (session_id, event_type.value, capped_limit)
        else:
            sql = """
                SELECT event_id, session_id, run_id, parent_run_id, node_id,
                       step_index, event_type, duration_ms, summary, payload, created_at
                FROM lucid_audit_events
                WHERE session_id = %s
                ORDER BY created_at ASC, step_index ASC
                LIMIT %s
            """
            params = (session_id, capped_limit)

        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
        return [self._row_to_event(row) for row in rows]

    async def list_by_run(self, run_id: str) -> list[LucidEvent]:
        sql = """
            SELECT event_id, session_id, run_id, parent_run_id, node_id,
                   step_index, event_type, duration_ms, summary, payload, created_at
            FROM lucid_audit_events
            WHERE run_id = %s OR parent_run_id = %s
            ORDER BY created_at ASC, step_index ASC
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (run_id, run_id))
            rows = await cur.fetchall()
        return [self._row_to_event(row) for row in rows]

    async def delete_by_session(self, session_id: str) -> int:
        sql = "DELETE FROM lucid_audit_events WHERE session_id = %s"
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql, (session_id,))
            return cur.rowcount or 0

    async def get_tool_metrics(self) -> ToolMetricsReport:
        sql = """
            SELECT
                COALESCE(payload->>'tool', 'unknown') AS tool_name,
                COALESCE(payload->>'source', 'unknown') AS source,
                COUNT(*) AS total_calls,
                COUNT(*) FILTER (WHERE payload->>'status' = 'ok') AS success_calls,
                COUNT(*) FILTER (WHERE COALESCE(payload->>'status', '') <> 'ok') AS error_calls,
                COALESCE(AVG(duration_ms), 0) AS avg_duration_ms
            FROM lucid_audit_events
            WHERE event_type = 'tool_result'
            GROUP BY payload->>'tool', payload->>'source'
            ORDER BY total_calls DESC, tool_name ASC
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(sql)
            rows = await cur.fetchall()

        items: list[ToolMetricItem] = []
        total_all = 0
        success_all = 0
        for row in rows:
            total = int(row["total_calls"])
            success = int(row["success_calls"])
            errors = int(row["error_calls"])
            total_all += total
            success_all += success
            items.append(
                ToolMetricItem(
                    tool_name=str(row["tool_name"]),
                    source=str(row["source"]),
                    total_calls=total,
                    success_calls=success,
                    error_calls=errors,
                    success_rate=round(success / total, 4) if total else 0.0,
                    avg_duration_ms=round(float(row["avg_duration_ms"] or 0.0), 2),
                )
            )

        return ToolMetricsReport(
            total_tool_calls=total_all,
            overall_success_rate=round(success_all / total_all, 4) if total_all else 0.0,
            tools=items,
        )

    async def get_harness_metrics(self) -> HarnessMetricsReport:
        sql_usage = """
            SELECT
                COUNT(*) AS runs_recorded,
                COALESCE(SUM(CASE WHEN (payload->'run_usage'->>'llm_calls') ~ '^[0-9]+$'
                    THEN (payload->'run_usage'->>'llm_calls')::int ELSE 1 END), 0) AS llm_calls,
                COALESCE(SUM(CASE WHEN (payload->'run_usage'->>'input_tokens') ~ '^[0-9]+$'
                    THEN (payload->'run_usage'->>'input_tokens')::bigint ELSE 0 END), 0) AS input_tokens,
                COALESCE(SUM(CASE WHEN (payload->'run_usage'->>'output_tokens') ~ '^[0-9]+$'
                    THEN (payload->'run_usage'->>'output_tokens')::bigint ELSE 0 END), 0) AS output_tokens,
                COALESCE(SUM(CASE WHEN (payload->'run_usage'->>'total_tokens') ~ '^[0-9]+$'
                    THEN (payload->'run_usage'->>'total_tokens')::bigint ELSE 0 END), 0) AS total_tokens,
                COALESCE(SUM(CASE WHEN (payload->'run_usage'->>'cached_tokens') ~ '^[0-9]+$'
                    THEN (payload->'run_usage'->>'cached_tokens')::bigint ELSE 0 END), 0) AS cached_tokens,
                COALESCE(SUM(CASE WHEN (payload->'run_usage'->>'estimated_cost_usd') ~ '^[0-9]+(\\.[0-9]+)?$'
                    THEN (payload->'run_usage'->>'estimated_cost_usd')::double precision ELSE 0.0 END), 0.0) AS cost_usd,
                COALESCE(AVG(duration_ms), 0.0) AS avg_dur_ms
            FROM lucid_audit_events
            WHERE event_type = 'ai_message'
        """
        sql_guards = """
            SELECT
                COALESCE(payload->>'guard', 'unknown') AS guard_type,
                COUNT(*) AS cnt
            FROM lucid_audit_events
            WHERE event_type = 'system_action'
              AND payload->>'action' = 'harness_guard_triggered'
            GROUP BY payload->>'guard'
        """
        async with self._pool.connection() as conn:
            u_row = await (await conn.execute(sql_usage)).fetchone()
            g_rows = await (await conn.execute(sql_guards)).fetchall()

        runs = int(u_row["runs_recorded"] or 0) if u_row else 0
        llm_calls = int(u_row["llm_calls"] or 0) if u_row else 0
        in_tok = int(u_row["input_tokens"] or 0) if u_row else 0
        out_tok = int(u_row["output_tokens"] or 0) if u_row else 0
        tot_tok = int(u_row["total_tokens"] or 0) if u_row else 0
        cached_tok = int(u_row["cached_tokens"] or 0) if u_row else 0
        cost_usd = round(float(u_row["cost_usd"] or 0.0), 6) if u_row else 0.0
        avg_dur = round(float(u_row["avg_dur_ms"] or 0.0), 2) if u_row else 0.0

        guards_by_type = {str(r["guard_type"]): int(r["cnt"] or 0) for r in g_rows}
        return HarnessMetricsReport(
            total_runs_recorded=runs,
            total_llm_calls=llm_calls,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_tokens=tot_tok,
            total_cached_tokens=cached_tok,
            cache_hit_ratio=round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
            estimated_cost_usd=cost_usd,
            avg_ai_duration_ms=avg_dur,
            guard_triggers_total=sum(guards_by_type.values()),
            guard_triggers_by_type=guards_by_type,
        )

    @staticmethod
    def _row_to_event(row: dict) -> LucidEvent:
        return LucidEvent(
            event_id=row["event_id"],
            timestamp=row["created_at"],
            event_type=EventType(row["event_type"]),
            session_id=row["session_id"],
            run_id=row["run_id"],
            parent_run_id=row["parent_run_id"],
            node_id=row["node_id"],
            step_index=row["step_index"],
            duration_ms=row["duration_ms"],
            summary=row["summary"],
            payload=row["payload"] or {},
        )


class InMemoryAuditStore:
    """单元测试专用内存审计仓储，与 PostgresAuditStore 保持完全一致的契约。"""

    def __init__(self) -> None:
        self._events: list[LucidEvent] = []

    async def save(self, event: LucidEvent) -> None:
        self._events.append(event)

    async def list_by_session(
        self,
        session_id: str,
        *,
        event_type: Optional[EventType] = None,
        limit: int = 200,
    ) -> list[LucidEvent]:
        capped_limit = max(1, min(limit, 1000))
        filtered = [
            e
            for e in self._events
            if e.session_id == session_id and (event_type is None or e.event_type == event_type)
        ]
        filtered.sort(key=lambda e: (e.timestamp, e.step_index))
        return filtered[:capped_limit]

    async def list_by_run(self, run_id: str) -> list[LucidEvent]:
        filtered = [e for e in self._events if e.run_id == run_id or e.parent_run_id == run_id]
        filtered.sort(key=lambda e: (e.timestamp, e.step_index))
        return filtered

    async def delete_by_session(self, session_id: str) -> int:
        before = len(self._events)
        self._events = [e for e in self._events if e.session_id != session_id]
        return before - len(self._events)

    async def get_tool_metrics(self) -> ToolMetricsReport:
        grouped: dict[tuple[str, str], list[LucidEvent]] = defaultdict(list)
        for event in self._events:
            if event.event_type != EventType.TOOL_RESULT:
                continue
            tool_name = str(event.payload.get("tool", "unknown"))
            source = str(event.payload.get("source", "unknown"))
            grouped[(tool_name, source)].append(event)

        items: list[ToolMetricItem] = []
        total_all = 0
        success_all = 0
        for (tool_name, source), evs in grouped.items():
            total = len(evs)
            success = sum(1 for e in evs if e.payload.get("status") == "ok")
            errors = total - success
            durations = [e.duration_ms for e in evs if e.duration_ms is not None]
            avg_ms = sum(durations) / len(durations) if durations else 0.0
            total_all += total
            success_all += success
            items.append(
                ToolMetricItem(
                    tool_name=tool_name,
                    source=source,
                    total_calls=total,
                    success_calls=success,
                    error_calls=errors,
                    success_rate=round(success / total, 4) if total else 0.0,
                    avg_duration_ms=round(avg_ms, 2),
                )
            )

        items.sort(key=lambda x: (-x.total_calls, x.tool_name))
        return ToolMetricsReport(
            total_tool_calls=total_all,
            overall_success_rate=round(success_all / total_all, 4) if total_all else 0.0,
            tools=items,
        )

    async def get_harness_metrics(self) -> HarnessMetricsReport:
        runs = 0
        llm_calls = 0
        in_tok = 0
        out_tok = 0
        tot_tok = 0
        cached_tok = 0
        cost_usd = 0.0
        durations: list[int] = []
        guards_by_type: dict[str, int] = defaultdict(int)

        for ev in self._events:
            if ev.event_type == EventType.AI_MESSAGE:
                runs += 1
                if ev.duration_ms is not None:
                    durations.append(ev.duration_ms)
                ru = ev.payload.get("run_usage") if isinstance(ev.payload, dict) else None
                if isinstance(ru, dict):
                    def _num(val: object, default: int = 0) -> int:
                        try:
                            return int(val)  # type: ignore[arg-type]
                        except (TypeError, ValueError):
                            return default

                    llm_calls += _num(ru.get("llm_calls"), 1)
                    in_tok += _num(ru.get("input_tokens"))
                    out_tok += _num(ru.get("output_tokens"))
                    tot_tok += _num(ru.get("total_tokens"))
                    cached_tok += _num(ru.get("cached_tokens"))
                    try:
                        cost_usd += float(ru.get("estimated_cost_usd") or 0.0)
                    except (TypeError, ValueError):
                        pass
                else:
                    llm_calls += 1
            elif (
                ev.event_type == EventType.SYSTEM_ACTION
                and isinstance(ev.payload, dict)
                and ev.payload.get("action") == "harness_guard_triggered"
            ):
                gtype = str(ev.payload.get("guard") or "unknown")
                guards_by_type[gtype] += 1

        return HarnessMetricsReport(
            total_runs_recorded=runs,
            total_llm_calls=llm_calls,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_tokens=tot_tok,
            total_cached_tokens=cached_tok,
            cache_hit_ratio=round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
            estimated_cost_usd=round(cost_usd, 6),
            avg_ai_duration_ms=round(sum(durations) / len(durations), 2) if durations else 0.0,
            guard_triggers_total=sum(guards_by_type.values()),
            guard_triggers_by_type=dict(guards_by_type),
        )


class SqliteAuditStore:
    """基于 SQLite lucid_audit_events 表的透明审计仓储（支持工具成功率与 Harness 成本聚合）。"""

    def __init__(self, db: SQLiteDatabaseManager) -> None:
        self._db = db

    async def save(self, event: LucidEvent) -> None:
        await self._db.execute_write(
            """
            INSERT INTO lucid_audit_events (
                event_id, session_id, run_id, parent_run_id, node_id,
                step_index, event_type, duration_ms, summary, payload, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.session_id,
                event.run_id,
                event.parent_run_id,
                event.node_id,
                event.step_index,
                event.event_type.value,
                event.duration_ms,
                event.summary,
                json_dumps(event.payload or {}),
                dt_to_iso(event.timestamp),
            ),
        )

    async def list_by_session(
        self,
        session_id: str,
        *,
        event_type: Optional[EventType] = None,
        limit: int = 200,
    ) -> list[LucidEvent]:
        capped_limit = max(1, min(limit, 1000))
        if event_type is not None:
            rows = await self._db.fetch_all(
                """
                SELECT event_id, session_id, run_id, parent_run_id, node_id,
                       step_index, event_type, duration_ms, summary, payload, created_at
                FROM lucid_audit_events
                WHERE session_id = ? AND event_type = ?
                ORDER BY created_at ASC, step_index ASC
                LIMIT ?
                """,
                (session_id, event_type.value, capped_limit),
            )
        else:
            rows = await self._db.fetch_all(
                """
                SELECT event_id, session_id, run_id, parent_run_id, node_id,
                       step_index, event_type, duration_ms, summary, payload, created_at
                FROM lucid_audit_events
                WHERE session_id = ?
                ORDER BY created_at ASC, step_index ASC
                LIMIT ?
                """,
                (session_id, capped_limit),
            )
        return [self._row_to_event(row) for row in rows]

    async def list_by_run(self, run_id: str) -> list[LucidEvent]:
        rows = await self._db.fetch_all(
            """
            SELECT event_id, session_id, run_id, parent_run_id, node_id,
                   step_index, event_type, duration_ms, summary, payload, created_at
            FROM lucid_audit_events
            WHERE run_id = ? OR parent_run_id = ?
            ORDER BY created_at ASC, step_index ASC
            """,
            (run_id, run_id),
        )
        return [self._row_to_event(row) for row in rows]

    async def delete_by_session(self, session_id: str) -> int:
        return await self._db.execute_write(
            "DELETE FROM lucid_audit_events WHERE session_id = ?", (session_id,)
        )

    async def get_tool_metrics(self) -> ToolMetricsReport:
        rows = await self._db.fetch_all(
            """
            SELECT
                COALESCE(json_extract(payload, '$.tool'), 'unknown') AS tool_name,
                COALESCE(json_extract(payload, '$.source'), 'unknown') AS source,
                COUNT(*) AS total_calls,
                SUM(CASE WHEN json_extract(payload, '$.status') = 'ok' THEN 1 ELSE 0 END) AS success_calls,
                SUM(CASE WHEN COALESCE(json_extract(payload, '$.status'), '') <> 'ok' THEN 1 ELSE 0 END) AS error_calls,
                COALESCE(AVG(duration_ms), 0) AS avg_duration_ms
            FROM lucid_audit_events
            WHERE event_type = 'tool_result'
            GROUP BY tool_name, source
            ORDER BY total_calls DESC, tool_name ASC
            """
        )
        items: list[ToolMetricItem] = []
        total_all = 0
        success_all = 0
        for row in rows:
            total = int(row["total_calls"] or 0)
            success = int(row["success_calls"] or 0)
            errors = int(row["error_calls"] or 0)
            total_all += total
            success_all += success
            items.append(
                ToolMetricItem(
                    tool_name=str(row["tool_name"]),
                    source=str(row["source"]),
                    total_calls=total,
                    success_calls=success,
                    error_calls=errors,
                    success_rate=round(success / total, 4) if total else 0.0,
                    avg_duration_ms=round(float(row["avg_duration_ms"] or 0.0), 2),
                )
            )
        return ToolMetricsReport(
            total_tool_calls=total_all,
            overall_success_rate=round(success_all / total_all, 4) if total_all else 0.0,
            tools=items,
        )

    async def get_harness_metrics(self) -> HarnessMetricsReport:
        # 仅对数值型 run_usage 字段做安全累加，防止脱敏占位符（如 "[REDACTED]"）触发转换异常
        ai_rows = await self._db.fetch_all(
            "SELECT duration_ms, payload FROM lucid_audit_events WHERE event_type = 'ai_message'"
        )
        guard_rows = await self._db.fetch_all(
            """
            SELECT
                COALESCE(json_extract(payload, '$.guard'), 'unknown') AS guard_type,
                COUNT(*) AS cnt
            FROM lucid_audit_events
            WHERE event_type = 'system_action'
              AND json_extract(payload, '$.action') = 'harness_guard_triggered'
            GROUP BY guard_type
            """
        )
        runs = len(ai_rows)
        llm_calls = 0
        in_tok = 0
        out_tok = 0
        tot_tok = 0
        cached_tok = 0
        cost_usd = 0.0
        durations: list[int] = []

        def _num(val: object, default: int = 0) -> int:
            try:
                return int(val)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return default

        for row in ai_rows:
            if row["duration_ms"] is not None:
                durations.append(int(row["duration_ms"]))
            payload = json_loads(row["payload"], {})
            ru = payload.get("run_usage") if isinstance(payload, dict) else None
            if isinstance(ru, dict):
                llm_calls += _num(ru.get("llm_calls"), 1)
                in_tok += _num(ru.get("input_tokens"))
                out_tok += _num(ru.get("output_tokens"))
                tot_tok += _num(ru.get("total_tokens"))
                cached_tok += _num(ru.get("cached_tokens"))
                try:
                    cost_usd += float(ru.get("estimated_cost_usd") or 0.0)
                except (TypeError, ValueError):
                    pass
            else:
                llm_calls += 1

        guards_by_type = {str(r["guard_type"]): int(r["cnt"] or 0) for r in guard_rows}
        return HarnessMetricsReport(
            total_runs_recorded=runs,
            total_llm_calls=llm_calls,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_tokens=tot_tok,
            total_cached_tokens=cached_tok,
            cache_hit_ratio=round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0,
            estimated_cost_usd=round(cost_usd, 6),
            avg_ai_duration_ms=round(sum(durations) / len(durations), 2) if durations else 0.0,
            guard_triggers_total=sum(guards_by_type.values()),
            guard_triggers_by_type=guards_by_type,
        )

    @staticmethod
    def _row_to_event(row: dict) -> LucidEvent:
        payload = json_loads(row["payload"], {})
        return LucidEvent(
            event_id=row["event_id"],
            timestamp=iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
            event_type=EventType(row["event_type"]),
            session_id=row["session_id"],
            run_id=row["run_id"],
            parent_run_id=row["parent_run_id"],
            node_id=row["node_id"],
            step_index=int(row["step_index"]),
            duration_ms=row["duration_ms"],
            summary=row["summary"],
            payload=payload if isinstance(payload, dict) else {},
        )
