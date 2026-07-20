"""Print class counts and verify ImageFolder can load train/val."""

from pathlib import Path

from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw"


def count_split(split: str) -> dict[str, int]:
    base = DATA / split
    if not base.exists():
        return {}
    counts = {}
    for cls_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        n = len(
            [
                f
                for f in cls_dir.iterdir()
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            ]
        )
        counts[cls_dir.name] = n
    return counts


def main():
    for split in ("train", "val"):
        counts = count_split(split)
        total = sum(counts.values())
        print(f"\n[{split}] total={total}")
        for k, v in counts.items():
            print(f"  {k}: {v}")

    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    train_ds = datasets.ImageFolder(DATA / "train", transform=tf)
    val_ds = datasets.ImageFolder(DATA / "val", transform=tf)
    x, y = train_ds[0]
    print("\nDataLoader smoke test OK")
    print("classes:", train_ds.classes)
    print("train size:", len(train_ds), "val size:", len(val_ds))
    print("sample tensor:", tuple(x.shape), "label:", train_ds.classes[y])


if __name__ == "__main__":
    main()
