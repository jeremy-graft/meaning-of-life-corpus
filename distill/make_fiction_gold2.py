"""A RANDOM gold sample across the whole transcript layer.

WHY A SECOND ONE. The first gold pass took chunks 00 and 01, which are the
database's own order, not a sample. Measured there, the local model scored
precision 0.73 and looked usable. Applied to the rest it flagged 52% of
transcripts as fiction against a 22% base rate, and spot-checking showed why:
it calls any third-person narration a story, including real footage being
narrated ("this couple was waiting to meet their newborn"). Chunks 00 and 01
simply contained less of that.

So the measurement was not wrong, it was measured on the wrong thing. This draws
a genuinely random sample spanning the whole layer, which is what the first pass
should have been.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FICT = ROOT / "_fict"
SEED = 404
N = 200


def main() -> None:
    openings = {}
    for f in sorted(FICT.glob("chunk_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                openings[r["id"]] = r

    # exclude what the first pass already judged, so this adds coverage
    done = set()
    for f in sorted(FICT.glob("out_0[01].json")):
        try:
            for r in json.loads(f.read_text(encoding="utf-8")):
                done.add(r["id"])
        except json.JSONDecodeError:
            pass

    pool = [r for i, r in openings.items() if i not in done]
    rng = random.Random(SEED)
    pick = rng.sample(pool, min(N, len(pool)))

    out = FICT / "random_00.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in pick),
                   encoding="utf-8")
    print(f"random gold sample: {len(pick)} of {len(pool):,} unjudged -> {out.name}")
    print("  seams:", dict(Counter(r["seam"] for r in pick).most_common(8)))


if __name__ == "__main__":
    main()
