from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for path in (current, *current.parents):
        if (path / "pyproject.toml").exists():
            return path
    return current


ROOT = project_root(Path(__file__).resolve())


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (root or ROOT) / candidate


def load_yaml(path: str | Path) -> dict[str, Any]:
    full_path = resolve_path(path)
    if not full_path.exists():
        raise FileNotFoundError(full_path)
    with full_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {full_path}")
    return data


def app_config() -> dict[str, Any]:
    return load_yaml("configs/app.yaml")


def models_config() -> dict[str, Any]:
    return load_yaml("configs/models.yaml")


def prompt_text(name: str = "board_detection") -> str:
    path = resolve_path(f"configs/prompts/{name}.md")
    return path.read_text(encoding="utf-8")
