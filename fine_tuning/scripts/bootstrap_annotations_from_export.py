from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create editable annotation JSON files from board-vlm JSON/JSONL exports."
    )
    parser.add_argument("--export", default="data/exports/latest_detection.json")
    parser.add_argument("--image", default="", help="Image path to use if export rows do not contain image_path.")
    parser.add_argument("--output-dir", default="data/annotations")
    args = parser.parse_args()

    export_path = Path(args.export)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_export_records(export_path)
    written = 0
    for record in records:
        image = record.get("image_path") or args.image
        if not image:
            raise ValueError(
                f"{export_path} does not contain image_path. Re-run inference with the latest code or pass --image."
            )
        annotation = {
            "image": image,
            "source_export": str(export_path),
            "objects": clean_objects(record.get("objects", [])),
        }
        output_path = output_dir / f"{Path(image).stem}.json"
        output_path.write_text(json.dumps(annotation, indent=2) + "\n", encoding="utf-8")
        written += 1
        print(output_path)

    print(f"Wrote {written} annotation file(s). Now manually correct labels and boxes before training.")


def load_export_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    return [payload]


def clean_objects(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for obj in objects:
        label = str(obj.get("label", "")).strip()
        bbox = obj.get("bbox_norm_1000")
        if not label or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        cleaned.append(
            {
                "label": label,
                "bbox_norm_1000": [round(float(value), 2) for value in bbox],
            }
        )
    return cleaned


if __name__ == "__main__":
    main()
