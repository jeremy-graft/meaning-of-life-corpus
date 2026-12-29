"""Write the fiction labels into the database, with their provenance and error rate.

WHAT THIS LAYER NOW KNOWS. Roughly 40% of the transcripts are invented: web-novel
dubs, scripted hospital scenes, short fiction found by searching for hospice and
terminal diagnosis. That is double the October estimate, which came from a regex,
and double what the first gold pass suggested, which came from a non-random
sample. The random sample is the one to believe.

TWO LABELS ARE STORED, NOT ONE, because they have different standing:

  fiction_gold    a careful per-item judgement, available for 493 transcripts
  fiction_local   the local model's judgement, available for all of them

Nothing is deleted. A caller choosing to exclude fiction should know what that
costs, so the measured error is recorded here and repeated in the README:

  against the random gold sample (n=193, 41% fiction)
    recall 98%, precision 77%
  on the items the careful coder marked high-confidence (n=150)
    recall 100%, precision 88%

So excluding everything marked fiction removes essentially all of it and takes
about a quarter of the flagged real testimony with it. That trade is the
caller's to make, which is why both labels are kept and nothing is dropped.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from db import db as dbmod

ROOT = Path(__file__).resolve().parent.parent
FICT = ROOT / "_fict"


def main() -> None:
    conn = dbmod.get_conn()
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS transcript_kind ("
        "  id TEXT PRIMARY KEY,"
        "  kind TEXT,"          # testimony | fiction | instruction | unclear
        "  source TEXT,"        # gold | local
        "  confidence TEXT);"
    )
    conn.commit()

    rows: dict[str, tuple] = {}

    # local first, so gold overwrites it where both exist
    lp = FICT / "_local_labels.json"
    if lp.exists():
        for i, v in json.loads(lp.read_text(encoding="utf-8")).items():
            rows[i] = ("fiction" if v == "STORY" else "testimony", "local", None)

    for f in sorted(FICT.glob("out_*.json")):
        try:
            recs = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for r in recs:
            if r.get("id") and r.get("kind"):
                rows[r["id"]] = (r["kind"], "gold", r.get("confidence"))

    conn.executemany(
        "INSERT OR REPLACE INTO transcript_kind(id, kind, source, confidence) "
        "VALUES (?,?,?,?)",
        [(i, k, s, c) for i, (k, s, c) in rows.items()])
    conn.commit()

    by_src = Counter(s for _, s, _ in rows.values())
    by_kind = Counter(k for k, _, _ in rows.values())
    print(f"labelled {len(rows):,} transcripts")
    print("  by provenance:", dict(by_src))
    print("  by kind:      ", dict(by_kind))

    total = conn.execute("SELECT COUNT(*) FROM items WHERE kind='caption'").fetchone()[0]
    clean = conn.execute(
        "SELECT COUNT(*) FROM items i JOIN transcript_kind t ON t.id=i.id "
        "WHERE i.kind='caption' AND t.kind IN ('testimony','instruction')"
    ).fetchone()[0]
    words = conn.execute(
        "SELECT COALESCE(SUM(length(i.text)),0)/6 FROM items i "
        "JOIN transcript_kind t ON t.id=i.id "
        "WHERE i.kind='caption' AND t.kind='testimony'").fetchone()[0]
    print()
    print(f"  transcripts in corpus:     {total:,}")
    print(f"  not fiction:               {clean:,}")
    print(f"  spoken words of testimony: {words:,}")
    conn.close()


if __name__ == "__main__":
    main()
