"""Artifact integrity manifests for ONNX models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(directory: str | Path, suffix: str = ".onnx") -> dict[str, dict[str, object]]:
    root = Path(directory)
    manifest: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob(f"*{suffix}")):
        if path.name.endswith(".validation.json"):
            continue
        manifest[str(path.relative_to(root))] = {
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
    return manifest


def write_manifest(directory: str | Path, out: str | Path, suffix: str = ".onnx") -> Path:
    out_path = Path(out)
    out_path.write_text(json.dumps(build_manifest(directory, suffix), indent=2, sort_keys=True) + "\n")
    return out_path


def verify_manifest(directory: str | Path, manifest_path: str | Path) -> list[str]:
    root = Path(directory)
    entries = json.loads(Path(manifest_path).read_text())
    problems: list[str] = []
    for name, meta in entries.items():
        path = root / name
        if not path.is_file():
            problems.append(f"missing: {name}")
            continue
        if _sha256(path) != meta["sha256"]:
            problems.append(f"checksum mismatch: {name}")
    return problems