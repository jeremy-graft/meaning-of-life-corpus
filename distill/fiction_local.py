"""Sort transcripts with the local model, measured against gold first.

WHY TRY THE 7B AGAIN. It failed badly at stance detection, twice, and I concluded
it could not be trusted with judgement. That conclusion was too broad. Stance is
a fine distinction inside a sentence ("God bless you" against "God is why I
live"). This is a gross distinction between two kinds of document: a nurse
describing her patients against a dub of a web novel about a dying chairman. A
7B that cannot do the first may well do the second, and if it can, 1,263
transcripts sort themselves for nothing.

The order matters and is the whole point: measure against gold BEFORE trusting
it on anything. Run with --measure first; only then --apply.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FICT = ROOT / "_fict"
MODEL = "qwen2.5:7b"
WORKERS = 4

PROMPT = (
    "Here is the opening of a video transcript.\n\n"
    "---\n{t}\n---\n\n"
    "Is this a REAL person speaking from their own life or professional "
    "experience, or is it a SCRIPTED STORY with characters and a plot?\n\n"
    "Answer REAL if someone is describing their own illness, grief, work or life, "
    "or teaching or explaining something factual.\n"
    "Answer STORY if it is fiction: drama dialogue between characters, a narrated "
    "web novel, people addressed as Young Master or Chairman or CEO, a plot.\n\n"
    "Reply with exactly one word: REAL or STORY."
)


def load_gold() -> dict:
    """Gold labels collapsed to the binary the local model is asked for."""
    gold = {}
    for f in sorted(FICT.glob("out_*.json")):
        try:
            recs = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for r in recs:
            k = r.get("kind")
            if k == "fiction":
                gold[r["id"]] = "STORY"
            elif k in ("testimony", "instruction"):
                gold[r["id"]] = "REAL"
            # 'unclear' is left out: it is not a label, it is an abstention
    return gold


def load_openings() -> dict:
    out = {}
    for f in sorted(FICT.glob("chunk_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r["opening"]
    return out


def ask_many(ids, openings):
    import ollama

    def one(i):
        try:
            r = ollama.chat(
                model=MODEL,
                messages=[{"role": "user", "content": PROMPT.format(t=openings[i][:2000])}],
                options={"temperature": 0, "num_ctx": 2048, "num_predict": 4})
            a = r["message"]["content"].strip().upper()
            if "STORY" in a[:8]:
                return i, "STORY"
            if "REAL" in a[:8]:
                return i, "REAL"
            return i, None
        except Exception:
            return i, None

    out = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for n, (i, v) in enumerate(ex.map(one, ids), 1):
            out[i] = v
            if n % 50 == 0:
                print(f"  {n}/{len(ids)}", flush=True)
    return out


def measure() -> None:
    gold = load_gold()
    openings = load_openings()
    ids = [i for i in gold if i in openings]
    if not ids:
        print("no gold yet; run the agent passes first")
        return
    print(f"measuring {MODEL} against {len(ids)} gold labels\n", flush=True)
    pred = ask_many(ids, openings)

    tp = fp = fn = tn = 0
    failed = 0
    for i in ids:
        p, g = pred.get(i), gold[i]
        if p is None:
            failed += 1
            continue
        if p == "STORY" and g == "STORY":
            tp += 1
        elif p == "STORY" and g == "REAL":
            fp += 1
        elif p == "REAL" and g == "STORY":
            fn += 1
        else:
            tn += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    base = sum(1 for i in ids if gold[i] == "STORY") / len(ids)

    print(f"\nFICTION DETECTION, local {MODEL}")
    print(f"  accuracy        {100*acc:.0f}%   (fiction is {100*base:.0f}% of gold)")
    print(f"  precision       {100*prec:.0f}%   recall {100*rec:.0f}%   F1 {f1:.3f}")
    print(f"  tp {tp}  fp {fp}  fn {fn}  tn {tn}  unanswered {failed}")
    print()
    if f1 >= 0.85:
        print("  -> GOOD ENOUGH. Sort the remaining transcripts locally, for free.")
    elif f1 >= 0.70:
        print("  -> USABLE AS A FILTER, not as a label. Let it pre-sort, have")
        print("     agents check only what it calls fiction.")
    else:
        print("  -> NOT GOOD ENOUGH. Spend agents on the rest.")


def apply_all() -> None:
    """Label every transcript the gold passes did not cover."""
    gold = load_gold()
    openings = load_openings()
    todo = [i for i in openings if i not in gold]
    print(f"labelling {len(todo):,} transcripts not covered by gold", flush=True)
    pred = ask_many(todo, openings)
    out = {i: v for i, v in pred.items() if v}
    (FICT / "_local_labels.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {len(out):,} labels to _fict/_local_labels.json")
    print("  ", dict(Counter(out.values())))


if __name__ == "__main__":
    if "--apply" in sys.argv:
        apply_all()
    else:
        measure()
