"""Retrieve top chunks and answer with citations."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import faiss
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data" / "index"
TOP_K = int(os.getenv("TOP_K", "3"))


def load_index():
    index = faiss.read_index(str(INDEX_DIR / "index.faiss"))
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    meta = json.loads((INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
    return index, chunks, meta


def encode_query(question: str, meta: dict) -> np.ndarray:
    if meta["backend"] == "sentence-transformers":
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(meta["model"])
        q = model.encode([question], normalize_embeddings=True)
        return np.asarray(q, dtype="float32")

    vectorizer = joblib.load(INDEX_DIR / meta["vectorizer"])
    mat = vectorizer.transform([question]).astype("float32").toarray()
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return (mat / norms).astype("float32")


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    index, chunks, meta = load_index()
    q = encode_query(question, meta)
    scores, ids = index.search(q, top_k)
    hits = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        item = dict(chunks[idx])
        item["score"] = float(score)
        hits.append(item)
    return hits


def answer_with_context(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        best = hits[0]["text"] if hits else "未检索到相关内容。"
        cites = ", ".join(h["id"] for h in hits)
        return (
            f"根据检索到的文档，相关说明如下：\n{best}\n\n"
            f"（未设置 OPENAI_API_KEY，以上为检索摘要；引用：{cites}）"
        )

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    prompt = (
        "你是文档问答助手。只根据给定引用回答，并在句末标注引用 id。"
        f"\n\n问题：{question}\n\n引用：\n{context}"
    )
    resp = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""


def main():
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "暑期实习一般多久？"
    hits = retrieve(question)
    print("=== Top chunks ===")
    for h in hits:
        print(f"{h['score']:.3f} {h['id']}: {h['text'][:120]}...")
    print("\n=== Answer ===")
    print(answer_with_context(question, hits))


if __name__ == "__main__":
    main()
