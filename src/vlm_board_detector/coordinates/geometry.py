from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float


def deproject_pixel_to_point(
    pixel: Sequence[float],
    depth_m: float,
    intrinsics: CameraIntrinsics,
) -> list[float]:
    x_px, y_px = pixel
    x = (float(x_px) - intrinsics.ppx) / intrinsics.fx * depth_m
    y = (float(y_px) - intrinsics.ppy) / intrinsics.fy * depth_m
    return [x, y, float(depth_m)]


def median_depth(depth_values: Sequence[Sequence[float]], min_depth_m: float = 0.05, max_depth_m: float = 2.0) -> float | None:
    values: list[float] = []
    for row in depth_values:
        for value in row:
            depth = float(value)
            if min_depth_m <= depth <= max_depth_m:
                values.append(depth)
    if not values:
        return None
    values.sort()
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


def apply_transform(point_xyz: Sequence[float], matrix_4x4: Sequence[Sequence[float]]) -> list[float]:
    if len(point_xyz) != 3:
        raise ValueError("point_xyz must contain exactly three values")
    if len(matrix_4x4) != 4 or any(len(row) != 4 for row in matrix_4x4):
        raise ValueError("matrix_4x4 must be a 4x4 matrix")

    x, y, z = [float(value) for value in point_xyz]
    vector = [x, y, z, 1.0]
    result = [sum(float(row[col]) * vector[col] for col in range(4)) for row in matrix_4x4]
    w = result[3] if result[3] else 1.0
    return [result[0] / w, result[1] / w, result[2] / w]


def load_enabled_transform(path: str | Path) -> list[list[float]] | None:
    import yaml

    transform_path = Path(path)
    if not transform_path.exists():
        return None
    with transform_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not payload.get("enabled", False):
        return None
    matrix = payload.get("matrix_4x4")
    if not matrix:
        return None
    return [[float(value) for value in row] for row in matrix]
