"""Fine-tune a small ImageNet backbone for waste classification."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH = 32
EPOCHS = 12
LR = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_loaders():
    train_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    train_ds = datasets.ImageFolder(DATA / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA / "val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    return train_loader, val_loader, train_ds.classes


def build_model(n_classes: int):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model.to(DEVICE)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    ys, preds = [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        ys.extend(y.cpu().tolist())
        preds.extend(pred.cpu().tolist())
    return correct / max(total, 1), ys, preds


def main():
    train_loader, val_loader, classes = get_loaders()
    model = build_model(len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss()
    history = []
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.size(0)
        train_loss = running / len(train_loader.dataset)
        val_acc, ys, preds = evaluate(model, val_loader)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(f"epoch {epoch}: loss={train_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {"model": model.state_dict(), "classes": classes, "acc": best_acc},
                OUT / "best.pt",
            )

    (OUT / "metrics.json").write_text(
        json.dumps({"best_val_acc": best_acc, "classes": classes, "history": history}, indent=2),
        encoding="utf-8",
    )

    cm = confusion_matrix(ys, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    print("Best val acc:", best_acc)


if __name__ == "__main__":
    main()
