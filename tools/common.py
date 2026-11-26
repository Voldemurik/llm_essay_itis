"""Утилиты формата данных; без исполнения студенческого кода."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def read_jsonl(path: Path, *, max_bytes: int = 30_000_000, max_rows: int = 100_000) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Файл не найден: {path}")
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Слишком большой файл: {path} (лимит {max_bytes} байт)")
    items = []
    with path.open("r", encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: неправильный JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{lineno}: нужна JSON-структура (object)")
            items.append(item)
            if len(items) > max_rows:
                raise ValueError(f"Слишком много записей: {path}")
    return items


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest(root: Path) -> dict:
    path = root / "study.yml"
    if not path.is_file():
        raise ValueError("Не найден study.yml")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("study.yml должен быть YAML object")
    return data


def safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("Путь должен быть непустой строкой")
    p = Path(relative)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Небезопасный путь в study.yml: {relative}")
    resolved_root = root.resolve()
    resolved = (resolved_root / p).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"Путь выходит за пределы репозитория: {relative}")
    return resolved
