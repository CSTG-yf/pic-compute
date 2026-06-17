from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Sequence


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_class_names(data_root: str | Path, split: str = "train") -> list[str]:
    split_dir = Path(data_root) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset split directory does not exist: {split_dir}")

    class_names = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    if not class_names:
        raise ValueError(f"No class directories found under: {split_dir}")
    return class_names


def collect_image_paths(image_root: str | Path) -> list[Path]:
    root = Path(image_root)
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {root}")

    paths = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return sorted(paths, key=lambda path: path.relative_to(root).as_posix().lower())


def write_predictions_csv(output_csv: str | Path, rows: Iterable[tuple[str, str]]) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)


def save_class_names(path: str | Path, class_names: Sequence[str]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(list(class_names), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_class_names(path: str | Path) -> list[str]:
    input_path = Path(path)
    class_names = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not all(isinstance(item, str) for item in class_names):
        raise ValueError(f"Invalid class name file: {input_path}")
    return class_names

