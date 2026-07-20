"""Fine-tune a small ImageNet backbone for waste classification."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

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
            transforms.RandomRotation(10),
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
    return train_loader, val_loader, train_ds, val_ds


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


def save_curve(history: list[dict]):
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6.5, 4.5))
    ax1.plot(epochs, [h["train_loss"] for h in history], "b-o", label="train_loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train_loss", color="b")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_acc"] for h in history], "r-o", label="val_acc")
    ax2.set_ylabel("val_acc", color="r")
    ax1.set_title("Training Curve")
    fig.tight_layout()
    for folder in (OUT, FIG):
        fig.savefig(folder / "training_curve.png", dpi=150)
    plt.close(fig)


def export_errors(model, val_ds, classes, max_per_class: int = 8):
    err_dir = OUT / "errors"
    if err_dir.exists():
        shutil.rmtree(err_dir)
    err_dir.mkdir(parents=True, exist_ok=True)

    # reload val without heavy aug; use paths from ImageFolder samples
    plain = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    ds = datasets.ImageFolder(DATA / "val", transform=plain)
    model.eval()
    counts = {c: 0 for c in classes}
    with torch.no_grad():
        for idx in range(len(ds)):
            path, y_true = ds.samples[idx]
            x, _ = ds[idx]
            pred = int(model(x.unsqueeze(0).to(DEVICE)).argmax(1).item())
            if pred == y_true:
                continue
            true_name, pred_name = classes[y_true], classes[pred]
            if counts[true_name] >= max_per_class:
                continue
            counts[true_name] += 1
            dest = err_dir / f"true-{true_name}__pred-{pred_name}"
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest / Path(path).name)
    print("Exported error samples to", err_dir)


def main():
    print("device:", DEVICE)
    train_loader, val_loader, train_ds, val_ds = get_loaders()
    classes = train_ds.classes
    model = build_model(len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss()
    history = []
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{EPOCHS}"):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.size(0)
        sched.step()
        train_loss = running / len(train_loader.dataset)
        val_acc, ys, preds = evaluate(model, val_loader)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_acc": val_acc,
                "lr": float(sched.get_last_lr()[0]),
            }
        )
        print(f"epoch {epoch}: loss={train_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {"model": model.state_dict(), "classes": classes, "acc": best_acc},
                OUT / "best.pt",
            )

    # reload best for final plots / error export
    ckpt = torch.load(OUT / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model"])
    val_acc, ys, preds = evaluate(model, val_loader)

    (OUT / "metrics.json").write_text(
        json.dumps(
            {
                "best_val_acc": best_acc,
                "final_eval_acc": val_acc,
                "classes": classes,
                "device": DEVICE,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (FIG / "metrics_summary.json").write_text(
        json.dumps({"best_val_acc": best_acc, "classes": classes}, indent=2),
        encoding="utf-8",
    )

    save_curve(history)
    cm = confusion_matrix(ys, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(xticks_rotation=45)
    plt.tight_layout()
    for folder in (OUT, FIG):
        plt.savefig(folder / "confusion_matrix.png", dpi=150)
    plt.close()

    export_errors(model, val_ds, classes)
    print("Best val acc:", best_acc)


if __name__ == "__main__":
    main()
