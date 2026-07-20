"""Evaluate retrieval hit@k on JSONL eval set."""

from __future__ import annotations

import json
from pathlib import Path

from query import retrieve

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval.jsonl"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"


def main():
    rows = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    details = []
    hits = 0
    for row in rows:
        results = retrieve(row["question"], top_k=3)
        blob = " ".join(r["text"] for r in results)
        ok = row["must_include"] in blob
        hits += int(ok)
        details.append(
            {
                "question": row["question"],
                "must_include": row["must_include"],
                "hit": ok,
                "top_ids": [r["id"] for r in results],
            }
        )
        print(("OK  " if ok else "MISS"), row["question"])

    rate = hits / max(len(rows), 1)
    summary = {"n": len(rows), "hit_at_3": rate, "hits": hits}
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    (OUT / "eval_metrics.json").write_text(json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2), encoding="utf-8")
    (FIG / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
