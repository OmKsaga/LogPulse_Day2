"""Shared JSON helpers so every agent writes outputs the same way."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def save_models(path: Path, models: list[BaseModel]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([m.model_dump(mode="json") for m in models], indent=2), encoding="utf-8")
    return path


def load_models(path: Path, model_cls: type[M]) -> list[M]:
    if not path.exists():
        return []
    return [model_cls.model_validate(x) for x in json.loads(path.read_text(encoding="utf-8"))]


def save_json(path: Path, data: dict | list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))
