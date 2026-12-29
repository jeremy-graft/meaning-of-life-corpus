"""Is the corpus still growing?

WHY THIS EXISTS. The collector has stalled three times: a quota window that was
never re-run, a fixed seed order plus no network retry, and a lock file of mine
that could not expire. Each was found weeks late, and each time for the same
reason: the check being made was "did the scheduled task run", which was always
yes. The task ran. It ran perfectly and collected nothing.

So this measures OUTPUT, not status. It keeps a daily snapshot, compares today
against the last one, and says LOUDLY when the number stops moving. A line in a
log nobody reads is still better than an inference from item counts two months
later, and `cli.py health` makes the state answerable in one command.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from db import db as dbmod

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "health.log"

# A day that adds fewer than this many items is not a slow day, it is a fault.
# Ordinary collection adds tens of thousands; the three stalls all sat near zero.
FLOOR = 200


def _ensure(conn) -> None:
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS health_snapshots ("
        "  taken_at TEXT PRIMARY KEY,"
        "  items INTEGER, comments INTEGER, captions INTEGER,"
        "  reply_pairs INTEGER, seams INTEGER, langs INTEGER);"
    )
    conn.commit()


def snapshot(conn) -> dict:
    g = lambda s: conn.execute(s).fetchone()[0]
    return {
        "items": g("SELECT COUNT(*) FROM items"),
        "comments": g("SELECT COUNT(*) FROM items WHERE kind='comment'"),
        "captions": g("SELECT COUNT(*) FROM items WHERE kind='caption'"),
        "reply_pairs": g("SELECT COUNT(*) FROM items WHERE kind='comment' "
                         "AND instr(id,'.')>0"),
        "seams": g("SELECT COUNT(DISTINCT genre_seed) FROM items"),
        "langs": g("SELECT COUNT(DISTINCT COALESCE(lang,'en')) FROM items "
                   "WHERE kind='comment'"),
    }


def check(conn, *, record: bool = True) -> dict:
    _ensure(conn)
    now = datetime.now(timezone.utc)
    cur = snapshot(conn)

    prev = conn.execute(
        "SELECT taken_at, items, captions FROM health_snapshots "
        "ORDER BY taken_at DESC LIMIT 1").fetchone()

    lines: list[str] = []
    verdict = "OK"

    if prev is None:
        lines.append("first snapshot, nothing to compare against yet")
    else:
        then = datetime.fromisoformat(prev["taken_at"])
        hours = max(0.01, (now - then).total_seconds() / 3600)
        d_items = cur["items"] - prev["items"]
        d_caps = cur["captions"] - prev["captions"]
        per_day = d_items / (hours / 24)

        lines.append(f"since last check {hours:.1f}h ago: "
                     f"{d_items:+,} items ({per_day:,.0f}/day), "
                     f"{d_caps:+,} transcripts")

        # Only judge collection once a real day has passed, otherwise an hourly
        # run would cry stall every time.
        if hours >= 20:
            if d_items < FLOOR:
                verdict = "STALLED"
                lines.append(f"*** COLLECTION HAS STALLED: {d_items:,} items in "
                             f"{hours/24:.1f} days, floor is {FLOOR} ***")
                lines.append("    check: a stuck .collect.lock, the scheduled task, "
                             "the API key, the last lines of collect.log")
            elif per_day < FLOOR * 5:
                verdict = "SLOW"
                lines.append(f"!! collection is slow: {per_day:,.0f}/day")

        # The harvester is allowed quiet stretches (it stops itself when blocked),
        # but a fortnight of nothing means it is not running at all.
        if hours >= 24 * 14 and d_caps == 0:
            verdict = "STALLED" if verdict == "OK" else verdict
            lines.append("*** no transcripts in two weeks: the harvester is not "
                         "running ***")

    if record:
        conn.execute(
            "INSERT OR REPLACE INTO health_snapshots"
            "(taken_at, items, comments, captions, reply_pairs, seams, langs)"
            " VALUES (?,?,?,?,?,?,?)",
            (now.isoformat(), cur["items"], cur["comments"], cur["captions"],
             cur["reply_pairs"], cur["seams"], cur["langs"]))
        conn.commit()

    stamp = now.strftime("%Y-%m-%d %H:%M")
    body = "\n".join(f"  {l}" for l in lines)
    entry = f"[{stamp}] {verdict}  items={cur['items']:,}\n{body}\n"
    if record:
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(entry)

    return {"verdict": verdict, "now": cur, "lines": lines}


def history(conn, limit: int = 14) -> list:
    _ensure(conn)
    return conn.execute(
        "SELECT taken_at, items, captions FROM health_snapshots "
        "ORDER BY taken_at DESC LIMIT ?", (limit,)).fetchall()
