"""Evaluate retrieval hit@k on a small JSONL eval set."""

import json
from pathlib import Path

from query import retrieve

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval.jsonl"


def ensure_eval_file():
    if EVAL.exists():
        return
    EVAL.parent.mkdir(parents=True, exist_ok=True)
    samples = [
        {"question": "退款政策是什么？", "must_include": "退款"},
        {"question": "实习一般多久？", "must_include": "实习"},
        {"question": "申请退款需要什么？", "must_include": "订单号"},
    ]
    with EVAL.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("Wrote sample eval set:", EVAL)


def main():
    ensure_eval_file()
    rows = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    hits = 0
    for row in rows:
        results = retrieve(row["question"], top_k=3)
        blob = " ".join(r["text"] for r in results)
        ok = row["must_include"] in blob
        hits += int(ok)
        print(("OK" if ok else "MISS"), row["question"])
    rate = hits / max(len(rows), 1)
    out = {"n": len(rows), "hit_at_3": rate}
    out_path = ROOT / "outputs"
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "eval_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
