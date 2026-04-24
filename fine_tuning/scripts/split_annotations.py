from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Split annotation JSON files into train/val/test folders.")
    parser.add_argument("--annotations", default="data/annotations")
    parser.add_argument("--output", default="fine_tuning/datasets/annotations")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = sorted(Path(args.annotations).glob("*.json"))
    if not paths:
        raise ValueError(f"No annotation JSON files found in {args.annotations}")
    rng = random.Random(args.seed)
    rng.shuffle(paths)

    test_count = round(len(paths) * args.test_ratio)
    val_count = round(len(paths) * args.val_ratio)
    splits = {
        "test": paths[:test_count],
        "val": paths[test_count : test_count + val_count],
        "train": paths[test_count + val_count :],
    }

    output = Path(args.output)
    for name, split_paths in splits.items():
        split_dir = output / name
        split_dir.mkdir(parents=True, exist_ok=True)
        for old_file in split_dir.glob("*.json"):
            old_file.unlink()
        for path in split_paths:
            shutil.copy2(path, split_dir / path.name)
        print(f"{name}: {len(split_paths)} file(s)")


if __name__ == "__main__":
    main()
