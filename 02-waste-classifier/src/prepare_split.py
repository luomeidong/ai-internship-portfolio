"""Split a flat class-folder dataset into train/val (8:2)."""

import argparse
import random
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True, help="folder with class subdirs")
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    classes = [p for p in args.src.iterdir() if p.is_dir()]
    if not classes:
        raise SystemExit(f"No class folders under {args.src}")

    for split in ("train", "val"):
        for c in classes:
            (args.dst / split / c.name).mkdir(parents=True, exist_ok=True)

    for c in classes:
        files = [f for f in c.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        random.shuffle(files)
        n_val = max(1, int(len(files) * args.val_ratio))
        val_files = set(files[:n_val])
        for f in files:
            split = "val" if f in val_files else "train"
            shutil.copy2(f, args.dst / split / c.name / f.name)
        print(f"{c.name}: train={len(files) - n_val} val={n_val}")


if __name__ == "__main__":
    main()
