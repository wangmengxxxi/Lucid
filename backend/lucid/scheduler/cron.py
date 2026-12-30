"""零第三方依赖的标准 5 段 Cron 表达式解析器（本地时区解析，UTC 输出）。

支持语法：分(0-59) 时(0-23) 日(1-31) 月(1-12) 周(0-7, 0与7均为周日，支持 MON-SUN / JAN-DEC)
支持通配符 `*`、步长 `*/n`、区间 `a-b`、区间步长 `a-b/n`、枚举 `a,b,c`。
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

_MONTH_NAMES = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_DOW_NAMES = {
    "sun": 0,
    "mon": 1,
    "tue": 2,
    "wed": 3,
    "thu": 4,
    "fri": 5,
    "sat": 6,
}


@dataclass(frozen=True)
class CronSchedule:
    """解析后的 5 段 Cron 集合。"""

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0=Sun, 1=Mon, ..., 6=Sat
    day_is_wildcard: bool
    weekday_is_wildcard: bool


def _parse_value(token: str, min_val: int, max_val: int, names: Optional[dict[str, int]], is_dow: bool) -> int:
    low = token.strip().lower()
    if names and low in names:
        return names[low]
    try:
        num = int(low)
    except ValueError as exc:
        raise ValueError(f"非法 Cron 数值：{token!r}") from exc
    if is_dow and num == 7:
        num = 0
    if num < min_val or num > max_val:
        raise ValueError(f"Cron 数值 {num} 超出允许范围 [{min_val}, {max_val}]")
    return num


def _parse_field(
    field: str,
    min_val: int,
    max_val: int,
    *,
    names: Optional[dict[str, int]] = None,
    is_dow: bool = False,
) -> tuple[frozenset[int], bool]:
    raw = field.strip()
    if not raw:
        raise ValueError("Cron 字段不能为空")
    is_wild = raw == "*"
    result: set[int] = set()

    for part in raw.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"非法 Cron 分段：{field!r}")

        step = 1
        if "/" in part:
            base, step_str = part.split("/", 1)
            try:
                step = int(step_str.strip())
            except ValueError as exc:
                raise ValueError(f"非法 Cron 步长：{step_str!r}") from exc
            if step <= 0:
                raise ValueError(f"Cron 步长必须大于 0：{step}")
        else:
            base = part

        if base == "*":
            lo, hi = min_val, max_val
        elif "-" in base:
            lo_s, hi_s = base.split("-", 1)
            lo = _parse_value(lo_s, min_val, max_val, names, is_dow)
            hi = _parse_value(hi_s, min_val, max_val, names, is_dow)
            if lo > hi:
                raise ValueError(f"Cron 区间起始不能大于结束：{base!r}")
        else:
            val = _parse_value(base, min_val, max_val, names, is_dow)
            if "/" in part:
                lo, hi = val, max_val
            else:
                result.add(val)
                continue

        for n in range(lo, hi + 1, step):
            result.add(0 if (is_dow and n == 7) else n)

    if not result:
        raise ValueError(f"Cron 字段未匹配任何有效值：{field!r}")
    return frozenset(result), is_wild


def parse_cron_expr(expr: str) -> CronSchedule:
    """解析并校验标准 5 段 Cron 表达式（如 '0 15 * * 1-5' 表示工作日 15:00）。"""
    parts = expr.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Cron 表达式必须为标准 5 段（分 时 日 月 周），当前收到：{expr!r}")

    minutes, _ = _parse_field(parts[0], 0, 59)
    hours, _ = _parse_field(parts[1], 0, 23)
    days, day_wild = _parse_field(parts[2], 1, 31)
    months, _ = _parse_field(parts[3], 1, 12, names=_MONTH_NAMES)
    weekdays, dow_wild = _parse_field(parts[4], 0, 6, names=_DOW_NAMES, is_dow=True)
    return CronSchedule(
        minutes=minutes,
        hours=hours,
        days=days,
        months=months,
        weekdays=weekdays,
        day_is_wildcard=day_wild,
        weekday_is_wildcard=dow_wild,
    )


def _day_matches(schedule: CronSchedule, dt: datetime) -> bool:
    # Python weekday(): Mon=0..Sun=6 → Cron dow: Sun=0, Mon=1..Sat=6
    cron_dow = (dt.weekday() + 1) % 7
    dom_ok = dt.day in schedule.days
    dow_ok = cron_dow in schedule.weekdays
    if schedule.day_is_wildcard and schedule.weekday_is_wildcard:
        return True
    if schedule.day_is_wildcard:
        return dow_ok
    if schedule.weekday_is_wildcard:
        return dom_ok
    return dom_ok or dow_ok


def next_cron_time(expr: str, *, after: Optional[datetime] = None) -> datetime:
    """按宿主机本地时区计算 expr 在 after 之后的下一次触发时间，并统一返回 UTC datetime。"""
    schedule = parse_cron_expr(expr)
    local_tz = datetime.now().astimezone().tzinfo or timezone.utc
    ref = after or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    cursor = (ref.astimezone(local_tz).replace(second=0, microsecond=0)) + timedelta(minutes=1)

    max_year = cursor.year + 5
    while cursor.year <= max_year:
        if cursor.month not in schedule.months:
            next_month = cursor.month + 1
            next_year = cursor.year + (1 if next_month > 12 else 0)
            cursor = cursor.replace(year=next_year, month=1 if next_month > 12 else next_month, day=1, hour=0, minute=0)
            continue
        if not _day_matches(schedule, cursor):
            cursor = (cursor + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if cursor.hour not in schedule.hours:
            next_hours = [h for h in sorted(schedule.hours) if h > cursor.hour]
            if next_hours:
                cursor = cursor.replace(hour=next_hours[0], minute=min(schedule.minutes))
            else:
                cursor = (cursor + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if cursor.minute not in schedule.minutes:
            next_mins = [m for m in sorted(schedule.minutes) if m > cursor.minute]
            if next_mins:
                cursor = cursor.replace(minute=next_mins[0])
            else:
                cursor = (cursor + timedelta(hours=1)).replace(minute=0)
            continue
        return cursor.astimezone(timezone.utc)

    raise ValueError(f"无法在未来 5 年内找到匹配 Cron 表达式 `{expr}` 的触发时间。")
