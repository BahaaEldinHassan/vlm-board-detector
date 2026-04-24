from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(slots=True)
class Detection:
    label: str
    bbox_norm_1000: list[float]
    confidence: float | None = None
    bbox_px: list[int] | None = None
    target_px: list[int] | None = None
    depth_m: float | None = None
    camera_xyz_m: list[float] | None = None
    board_xyz_mm: list[float] | None = None
    robot_xyz_m: list[float] | None = None
    source: str = "qwen3vl-8b-gguf"

    def as_record(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "bbox_norm_1000": self.bbox_norm_1000,
            "bbox_px": self.bbox_px,
            "target_px": self.target_px,
            "depth_m": self.depth_m,
            "camera_xyz_m": self.camera_xyz_m,
            "board_xyz_mm": self.board_xyz_mm,
            "robot_xyz_m": self.robot_xyz_m,
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass(slots=True)
class DetectionSet:
    frame_id: str
    image_size: dict[str, int]
    model: str
    timestamp: str
    image_path: str | None = None
    objects: list[Detection] = field(default_factory=list)

    def as_record(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
            "image_path": self.image_path,
            "image_size": self.image_size,
            "model": self.model,
            "objects": [obj.as_record() for obj in self.objects],
        }


def extract_json_text(response_text: str) -> str:
    stripped = response_text.strip()
    fenced = JSON_FENCE_RE.search(stripped)
    if fenced:
        return fenced.group(1).strip()
    first_object = stripped.find("{")
    last_object = stripped.rfind("}")
    first_array = stripped.find("[")
    last_array = stripped.rfind("]")
    if first_array != -1 and last_array > first_array and (
        first_object == -1 or first_array < first_object
    ):
        return stripped[first_array : last_array + 1]
    if first_object != -1 and last_object > first_object:
        return stripped[first_object : last_object + 1]
    return stripped


def parse_detection_response(response_text: str) -> list[Detection]:
    payload = json.loads(extract_json_text(response_text))
    if isinstance(payload, list):
        objects = payload
    elif isinstance(payload, dict):
        objects = payload.get("objects") or payload.get("detections") or []
    else:
        raise ValueError("Qwen response must be a JSON object or list")

    detections: list[Detection] = []
    for item in objects:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("name") or item.get("class") or "").strip()
        bbox = (
            item.get("bbox_norm_1000")
            or item.get("bbox_1000")
            or item.get("bbox")
            or item.get("box")
        )
        if not label or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        detections.append(
            Detection(
                label=label,
                bbox_norm_1000=normalize_bbox([float(value) for value in bbox]),
                confidence=_optional_float(item.get("confidence")),
            )
        )
    return detections


def normalize_bbox(values: list[float], scale: int = 1000) -> list[float]:
    x1, y1, x2, y2 = values
    left, right = sorted((max(0.0, min(float(scale), x1)), max(0.0, min(float(scale), x2))))
    top, bottom = sorted((max(0.0, min(float(scale), y1)), max(0.0, min(float(scale), y2))))
    return [left, top, right, bottom]


def scale_detection(detection: Detection, width: int, height: int, scale: int = 1000) -> Detection:
    x1, y1, x2, y2 = detection.bbox_norm_1000
    bbox_px = [
        int(round(x1 * width / scale)),
        int(round(y1 * height / scale)),
        int(round(x2 * width / scale)),
        int(round(y2 * height / scale)),
    ]
    bbox_px[0] = max(0, min(width - 1, bbox_px[0]))
    bbox_px[2] = max(0, min(width - 1, bbox_px[2]))
    bbox_px[1] = max(0, min(height - 1, bbox_px[1]))
    bbox_px[3] = max(0, min(height - 1, bbox_px[3]))
    detection.bbox_px = bbox_px
    detection.target_px = [
        int(round((bbox_px[0] + bbox_px[2]) / 2)),
        int(round((bbox_px[1] + bbox_px[3]) / 2)),
    ]
    return detection


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
