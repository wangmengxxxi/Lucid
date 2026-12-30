"""透明审计事件持久化存储（PostgreSQL 实现 + 测试用内存实现 + 工具成功率指标聚合）。"""

from collections import defaultdict
from typing import Optional, Protocol

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from lucid.schemas import EventType, LucidEvent, ToolMetricItem, ToolMetricsReport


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
