from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sha256_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path: Path, data: Dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def list_files(root: Path, exts: Iterable[str] | None = None) -> list[Path]:
    if exts is None:
        return [p for p in root.rglob("*") if p.is_file()]
    exts_norm = {e.lower() for e in exts}
    return [
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts_norm
    ]


