"""Retrieve top chunks and optionally answer with OpenAI."""

import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data" / "index"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3


def load_index():
    index = faiss.read_index(str(INDEX_DIR / "index.faiss"))
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(MODEL_NAME)
    return index, chunks, model


def retrieve(question: str, top_k: int = TOP_K):
    index, chunks, model = load_index()
    q = model.encode([question], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")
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
        return (
            "（未设置 OPENAI_API_KEY，返回检索拼接结果）\n\n"
            + context
            + "\n\n请基于以上引用作答。"
        )

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    prompt = (
        "你是文档问答助手。只根据给定引用回答，并在句末标注引用 id。"
        f"\n\n问题：{question}\n\n引用：\n{context}"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content or ""


def main():
    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "退款政策是什么？"
    hits = retrieve(question)
    print("=== Top chunks ===")
    for h in hits:
        print(f"{h['score']:.3f} {h['id']}: {h['text'][:120]}...")
    print("\n=== Answer ===")
    print(answer_with_context(question, hits))


if __name__ == "__main__":
    main()
