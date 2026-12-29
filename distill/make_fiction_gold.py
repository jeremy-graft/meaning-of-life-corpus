"""Sort the transcript layer into real testimony and fiction.

THE PROBLEM. Searching for "hospice last words" on YouTube returns hospice
nurses and it also returns drama channels: Chinese web-novel dubs, scripted
hospital scenes, short-form fiction about a dying chairman. A crude regex over
603 transcripts in October put the fiction share around 20%. The layer has since
grown to 1,391 and nobody has sorted it, so every future use of spoken content
would be reading invented deathbeds alongside real ones.

THE SHORTCUT THAT MAKES THIS CHEAP. A whole transcript averages 6,600 words, far
too much to judge in bulk. But the distinction is gross, not subtle: "I'm a
hospice nurse and people ask me what my patients say" against "Young Master Zhou,
your mother has entrusted me with your care". The opening is enough. So only the
first ~200 words of each are carried, which makes the whole layer judgeable in a
handful of passes instead of dozens.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from db import db as dbmod

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "_fict"
CHUNK = 150
OPENING_WORDS = 200


def main() -> None:
    conn = dbmod.get_conn()
    rows = conn.execute(
        "SELECT id, genre_seed, COALESCE(lang,'en'), text FROM items "
        "WHERE kind='caption' AND text IS NOT NULL AND length(text) > 200"
    ).fetchall()

    recs = []
    for i, seam, lang, text in rows:
        words = re.sub(r"\s+", " ", text).strip().split()
        recs.append({
            "id": i,
            "seam": seam,
            "lang": lang,
            "opening": " ".join(words[:OPENING_WORDS]),
            "total_words": len(words),
        })

    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*.json*"):
        f.unlink()

    n = 0
    for k in range(0, len(recs), CHUNK):
        part = recs[k:k + CHUNK]
        lines = [json.dumps({"id": r["id"], "seam": r["seam"],
                             "opening": r["opening"]}, ensure_ascii=False)
                 for r in part]
        (OUT / f"chunk_{k // CHUNK:02d}.jsonl").write_text("\n".join(lines),
                                                           encoding="utf-8")
        n += 1

    (OUT / "_meta.json").write_text(
        json.dumps({r["id"]: {"seam": r["seam"], "lang": r["lang"],
                              "total_words": r["total_words"]} for r in recs},
                   ensure_ascii=False), encoding="utf-8")

    print(f"transcripts to sort: {len(recs):,} -> {n} chunks of {CHUNK}")
    print("  by seam:", dict(Counter(r["seam"] for r in recs).most_common(8)))
    print("  median length:", sorted(r["total_words"] for r in recs)[len(recs) // 2], "words")


if __name__ == "__main__":
    main()
