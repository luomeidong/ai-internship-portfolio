"""Save a demo prediction figure for README (no browser needed)."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
CKPT = OUT / "best.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tf = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def load_model():
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    classes = ckpt["classes"]
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["model"])
    model.to(DEVICE).eval()
    return model, classes


def pick_sample() -> Path:
    # Prefer a plastic/glass sample for a clear demo
    for cls in ("plastic", "glass", "paper", "cardboard", "metal", "trash"):
        folder = ROOT / "data" / "raw" / "val" / cls
        if folder.exists():
            files = sorted(folder.glob("*"))
            if files:
                return files[0]
    raise SystemExit("No val images found. Run prepare_split first.")


@torch.no_grad()
def main():
    model, classes = load_model()
    path = pick_sample()
    img = Image.open(path).convert("RGB")
    x = tf(img).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(x), dim=1)[0].cpu()
    topk = torch.topk(probs, k=min(3, len(classes)))

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(img)
    axes[0].set_title(f"Input: {path.parent.name}/{path.name}")
    axes[0].axis("off")

    labels = [classes[i] for i in topk.indices.tolist()]
    values = topk.values.tolist()
    axes[1].barh(labels[::-1], values[::-1], color="#3b82f6")
    axes[1].set_xlim(0, 1)
    axes[1].set_xlabel("probability")
    axes[1].set_title("Top-3 Predictions")
    for y, v in enumerate(values[::-1]):
        axes[1].text(v + 0.02, y, f"{v:.1%}", va="center")
    fig.suptitle("Waste Classifier Demo", fontsize=13)
    fig.tight_layout()
    for folder in (OUT, FIG):
        out = folder / "demo_prediction.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print("Saved", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
