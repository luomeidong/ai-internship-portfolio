"""Create a README demo figure for one RAG query."""

from pathlib import Path

import matplotlib.pyplot as plt

from query import answer_with_context, retrieve

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT / "outputs"


def setup_font():
    # Prefer common Chinese fonts on Windows
    from matplotlib import font_manager

    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


def main():
    setup_font()
    question = "暑期实习一般多久？"
    hits = retrieve(question)
    answer = answer_with_context(question, hits)

    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    lines = [f"Q: {question}", "", "Answer:", answer, "", "Top chunks:"]
    for h in hits:
        lines.append(f"- {h['id']} ({h['score']:.3f}): {h['text'][:90]}...")
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10, wrap=True)
    ax.set_title("Doc RAG Demo")
    fig.tight_layout()
    for folder in (FIG, OUT):
        path = folder / "demo_qa.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print("Saved", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
