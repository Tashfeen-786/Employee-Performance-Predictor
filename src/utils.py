"""
Small shared helpers: JSON saving, markdown report writing, timing.

Developed by Mohammad Tashfeen
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def save_json(data: Any, path: Path) -> None:
    """Write a JSON file (directories created as needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)


def load_json(path: Path) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_text(text: str, path: Path) -> None:
    """Write a text/markdown file (directories created as needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class Timer:
    """Tiny context manager used to report step durations."""

    def __init__(self, label: str):
        self.label = label
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        print(f"[start] {self.label}")
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self._start
        print(f"[done ] {self.label}  ({self.elapsed:.2f}s)")
        return False


def hr_line(char: str = "-", width: int = 78) -> str:
    return char * width
