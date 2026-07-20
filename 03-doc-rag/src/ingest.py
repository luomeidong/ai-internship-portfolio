"""Chunk local docs and build a FAISS index (dense or TF-IDF fallback)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import faiss
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
INDEX_DIR = ROOT / "data" / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 420
CHUNK_OVERLAP = 80
MODEL_NAME = os.getenv(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, source: str) -> list[dict]:
    parts = re.split(r"\n(?=##\s)", text.strip())
    chunks: list[dict] = []
    for part in parts:
        part = re.sub(r"\s+", " ", part).strip()
        if not part:
            continue
        if len(part) <= CHUNK_SIZE:
            chunks.append({"id": f"{source}::{len(chunks)}", "source": source, "text": part})
            continue
        i = 0
        while i < len(part):
            piece = part[i : i + CHUNK_SIZE]
            chunks.append({"id": f"{source}::{len(chunks)}", "source": source, "text": piece})
            i += max(CHUNK_SIZE - CHUNK_OVERLAP, 1)
    return chunks


def embed_dense(texts: list[str]) -> tuple[np.ndarray, dict]:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    emb = np.asarray(emb, dtype="float32")
    meta = {"backend": "sentence-transformers", "model": MODEL_NAME}
    return emb, meta


def embed_tfidf(texts: list[str]) -> tuple[np.ndarray, dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    mat = vectorizer.fit_transform(texts).astype("float32")
    dense = mat.toarray()
    norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12
    dense = (dense / norms).astype("float32")
    joblib.dump(vectorizer, INDEX_DIR / "tfidf_vectorizer.joblib")
    meta = {"backend": "tfidf", "vectorizer": "tfidf_vectorizer.joblib"}
    return dense, meta


def main():
    files = [p for p in DOCS.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"}]
    if not files:
        raise SystemExit(f"No docs under {DOCS}")

    chunks: list[dict] = []
    for f in files:
        chunks.extend(chunk_text(read_file(f), f.name))

    texts = [c["text"] for c in chunks]
    try:
        emb, meta = embed_dense(texts)
        print("Using dense embeddings:", meta["model"])
    except Exception as exc:  # noqa: BLE001
        print("Dense embedding failed, fallback to TF-IDF:", exc)
        emb, meta = embed_tfidf(texts)

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    faiss.write_index(index, str(INDEX_DIR / "index.faiss"))
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (INDEX_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Indexed {len(chunks)} chunks from {len(files)} files | "
        f"dim={emb.shape[1]} | backend={meta['backend']}"
    )


if __name__ == "__main__":
    main()
