from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create Label Studio import tasks for board images.")
    parser.add_argument(
        "--images",
        nargs="+",
        default=["data/raw/images", "data/raw/captures"],
        help="Image files or directories. Directories are scanned recursively.",
    )
    parser.add_argument("--repo-root", default=".", help="Document root for Label Studio local file serving.")
    parser.add_argument("--output", default="label_studio/tasks/board_tasks.json")
    parser.add_argument(
        "--annotations",
        default="",
        help="Optional data/annotations directory to import as model-assisted pre-labels.",
    )
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    annotations = load_annotations(Path(args.annotations)) if args.annotations else {}
    tasks: list[dict[str, Any]] = []

    for image_path in collect_images([Path(item) for item in args.images]):
        image_path = image_path.resolve()
        relative = image_path.relative_to(repo_root).as_posix()
        task: dict[str, Any] = {
            "data": {
                "image": f"/data/local-files/?d={quote(relative)}",
                "image_path": relative,
            }
        }
        prelabels = annotations.get(image_path.stem)
        if prelabels:
            width, height = image_size(image_path)
            task["predictions"] = [
                {
                    "model_version": "board-vlm-bootstrap",
                    "result": [
                        annotation_to_label_studio_region(obj, width, height)
                        for obj in prelabels.get("objects", [])
                    ],
                }
            ]
        tasks.append(task)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(tasks)} Label Studio task(s) to {output}")


def collect_images(inputs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES:
            paths.append(item)
        elif item.is_dir():
            for path in item.rglob("*"):
                if path.suffix.lower() in IMAGE_SUFFIXES and not path.name.endswith("_depth.jpg"):
                    paths.append(path)
    return sorted(set(paths))


def load_annotations(directory: Path) -> dict[str, dict[str, Any]]:
    annotations: dict[str, dict[str, Any]] = {}
    if not directory.exists():
        return annotations
    for path in directory.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        image = Path(payload["image"])
        annotations[image.stem] = payload
    return annotations


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def annotation_to_label_studio_region(obj: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    x1, y1, x2, y2 = [float(value) / 10.0 for value in obj["bbox_norm_1000"]]
    return {
        "from_name": "label",
        "to_name": "image",
        "type": "rectanglelabels",
        "original_width": width,
        "original_height": height,
        "image_rotation": 0,
        "value": {
            "x": x1,
            "y": y1,
            "width": max(0.0, x2 - x1),
            "height": max(0.0, y2 - y1),
            "rotation": 0,
            "rectanglelabels": [obj["label"]],
        },
    }


if __name__ == "__main__":
    main()
