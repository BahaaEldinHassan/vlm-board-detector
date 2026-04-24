from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse


DEFAULT_ALLOWED_LABELS = {
    "bottom_left_knob",
    "top_left_knob",
    "right_knob",
    "top_right_capacitor",
    "middle_capacitor",
    "blue_capacitor",
    "black_box",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Label Studio JSON exports into board annotation JSON files."
    )
    parser.add_argument("--export", required=True, help="Label Studio JSON export file.")
    parser.add_argument("--output-dir", default="data/annotations")
    parser.add_argument("--min-box-size", type=float, default=1.0, help="Minimum box width/height on 0-1000 scale.")
    parser.add_argument(
        "--allow-any-label",
        action="store_true",
        help="Do not warn about labels outside the current board vocabulary.",
    )
    args = parser.parse_args()

    export_path = Path(args.export)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(export_path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise ValueError("Label Studio export must be a JSON list.")

    written = 0
    skipped = 0
    seen_labels: set[str] = set()
    for task in tasks:
        image_path = image_path_from_task(task)
        annotation = latest_completed_annotation(task)
        if annotation is None:
            skipped += 1
            continue
        objects = [
            region_to_object(region, args.min_box_size)
            for region in annotation.get("result", [])
            if region.get("type") == "rectanglelabels"
        ]
        objects = [obj for obj in objects if obj is not None]
        seen_labels.update(obj["label"] for obj in objects)
        payload = {
            "image": image_path,
            "source_export": str(export_path),
            "objects": objects,
        }
        output_path = output_dir / f"{Path(image_path).stem}.json"
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written += 1
        print(output_path)

    print(f"Wrote {written} annotation file(s); skipped {skipped} unlabeled task(s).")
    unexpected = seen_labels - DEFAULT_ALLOWED_LABELS
    if unexpected and not args.allow_any_label:
        print(f"Warning: labels outside current board vocabulary: {sorted(unexpected)}")


def image_path_from_task(task: dict[str, Any]) -> str:
    data = task.get("data") or {}
    if data.get("image_path"):
        return str(data["image_path"])
    image = str(data.get("image", ""))
    parsed = urlparse(image)
    if parsed.path.endswith("/data/local-files/") or "/data/local-files/" in parsed.path:
        values = parse_qs(parsed.query).get("d")
        if values:
            return unquote(values[0])
    if image.startswith("/data/local-files/?d="):
        return resolve_project_image_path(unquote(image.split("?d=", 1)[1]))
    return resolve_project_image_path(image)


def resolve_project_image_path(image: str) -> str:
    path = image.replace("\\", "/")
    if path.startswith("/data/upload/"):
        name = Path(path).name
        candidate_names = [name]
        if "-" in name:
            candidate_names.append(name.split("-", 1)[1])
        for candidate in candidate_names:
            for folder in [Path("data/raw/captures"), Path("data/raw/images")]:
                local = folder / candidate
                if local.exists():
                    return local.as_posix()
    if path.startswith("./"):
        path = path[2:]
    return path


def latest_completed_annotation(task: dict[str, Any]) -> dict[str, Any] | None:
    annotations = task.get("annotations") or []
    completed = [
        annotation
        for annotation in annotations
        if not annotation.get("cancelled") and annotation.get("result")
    ]
    if not completed:
        return None
    return completed[-1]


def region_to_object(region: dict[str, Any], min_box_size: float) -> dict[str, Any] | None:
    value = region.get("value") or {}
    labels = value.get("rectanglelabels") or []
    if not labels:
        return None
    x = float(value.get("x", 0.0))
    y = float(value.get("y", 0.0))
    width = float(value.get("width", 0.0))
    height = float(value.get("height", 0.0))
    bbox = [
        clamp_1000(x * 10.0),
        clamp_1000(y * 10.0),
        clamp_1000((x + width) * 10.0),
        clamp_1000((y + height) * 10.0),
    ]
    if bbox[2] - bbox[0] < min_box_size or bbox[3] - bbox[1] < min_box_size:
        return None
    return {
        "label": str(labels[0]),
        "bbox_norm_1000": [round(value, 2) for value in bbox],
    }


def clamp_1000(value: float) -> float:
    return max(0.0, min(1000.0, value))


if __name__ == "__main__":
    main()
