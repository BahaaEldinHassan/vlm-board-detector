from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


CSV_FIELDS = [
    "timestamp",
    "frame_id",
    "model",
    "label",
    "confidence",
    "bbox_px",
    "target_px",
    "depth_m",
    "camera_xyz_m",
    "board_xyz_mm",
    "robot_xyz_m",
    "source",
]


def write_json(record: dict[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return output


def write_jsonl(record: dict[str, Any], path: str | Path, append: bool = True) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with output.open(mode, encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return output


def write_csv(record: dict[str, Any], path: str | Path, append: bool = True) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = list(_rows(record))
    file_exists = output.exists()
    mode = "a" if append else "w"
    with output.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if not append or not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return output


def _rows(record: dict[str, Any]):
    for obj in record.get("objects", []):
        yield {
            "timestamp": record.get("timestamp"),
            "frame_id": record.get("frame_id"),
            "model": record.get("model"),
            "label": obj.get("label"),
            "confidence": obj.get("confidence"),
            "bbox_px": _json_cell(obj.get("bbox_px")),
            "target_px": _json_cell(obj.get("target_px")),
            "depth_m": obj.get("depth_m"),
            "camera_xyz_m": _json_cell(obj.get("camera_xyz_m")),
            "board_xyz_mm": _json_cell(obj.get("board_xyz_mm")),
            "robot_xyz_m": _json_cell(obj.get("robot_xyz_m")),
            "source": obj.get("source"),
        }


def _json_cell(value: Any) -> str:
    return "" if value is None else json.dumps(value, separators=(",", ":"))
