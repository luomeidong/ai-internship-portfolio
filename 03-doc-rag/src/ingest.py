"""Chunk local docs and build a FAISS index with sentence-transformers."""

import json
import re
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
INDEX_DIR = ROOT / "data" / "index"
INDEX_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, source: str) -> list[dict]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    i = 0
    while i < len(text):
        piece = text[i : i + CHUNK_SIZE]
        if piece:
            chunks.append({"id": f"{source}::{len(chunks)}", "source": source, "text": piece})
        i += max(CHUNK_SIZE - CHUNK_OVERLAP, 1)
    return chunks


def main():
    files = [p for p in DOCS.rglob("*") if p.suffix.lower() in {".md", ".txt", ".pdf"}]
    if not files:
        DOCS.mkdir(parents=True, exist_ok=True)
        sample = DOCS / "sample_faq.md"
        sample.write_text(
            "# 示例 FAQ\n\n## 退款政策\n购买后 7 天内可申请全额退款，需提供订单号。\n\n"
            "## 实习时长\n暑期实习通常为 8–12 周，每周不少于 4 天。\n",
            encoding="utf-8",
        )
        files = [sample]
        print("No docs found; wrote sample FAQ at", sample)

    chunks = []
    for f in files:
        chunks.extend(chunk_text(read_file(f), f.name))

    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode([c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)
    emb = np.asarray(emb, dtype="float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    faiss.write_index(index, str(INDEX_DIR / "index.faiss"))
    (INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks from {len(files)} files")


if __name__ == "__main__":
    main()
