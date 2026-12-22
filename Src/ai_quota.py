"""Atomic shared request reservations on a single Streamlit instance."""

from contextlib import closing
from pathlib import Path
import sqlite3
import time
from datetime import datetime, timedelta, timezone

DB = Path.home() / ".cache" / "tennis-lab" / "usage.sqlite3"
ZONE = timezone(timedelta(hours=8))


class AIError(RuntimeError):
    """Only messages safe to display to users."""


def reserve(session, daily=20, per_session=3):
    try:
        DB.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(DB, timeout=3)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("CREATE TABLE IF NOT EXISTS calls (day TEXT, sid TEXT, ts REAL)")
            now = time.time()
            day = datetime.fromtimestamp(now, ZONE).date().isoformat()
            conn.execute("DELETE FROM calls WHERE day < ? AND ts < ?", (day, now - 60))
            total, used, recent, last = conn.execute(
                "SELECT COUNT(CASE WHEN day=? THEN 1 END), "
                "COUNT(CASE WHEN day=? AND sid=? THEN 1 END), "
                "COUNT(CASE WHEN ts>? THEN 1 END), MAX(CASE WHEN sid=? THEN ts END) FROM calls",
                (day, day, session, now - 60, session),
            ).fetchone()
            if total >= daily:
                raise AIError("今日全站共享次数已用完，北京时间零点重置。仍可查看本地分析。")
            if used >= per_session:
                raise AIError("本会话今日共享次数已用完，仍可查看本地分析。")
            if last is not None and now - last < 15:
                raise AIError("请等待 15 秒后再请求共享解读。")
            if recent >= 5:
                raise AIError("共享解读繁忙，请在一分钟后重试。")
            conn.execute("INSERT INTO calls VALUES (?,?,?)", (day, session, now))
    except (OSError, sqlite3.Error):
        raise AIError("共享额度暂时无法核对，已暂停外部调用。") from None
