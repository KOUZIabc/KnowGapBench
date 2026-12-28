"""Benchmark records and immutable image identities."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

BENCHMARKS = ("knowgapbench", "commonconceptbench")
TASK_NAMES = {
    "CR": "Concept Realization",
    "CI": "Contextual Integration",
    "SC": "Structured Composition",
    "JC": "Joint Concept Composition",
}
TASKS = tuple(TASK_NAMES)
PACKAGE = Path(__file__).resolve().parent
DATA_ROOT = PACKAGE / "benchmarks"
if not DATA_ROOT.is_dir():
    DATA_ROOT = PACKAGE.parent / "benchmarks"
TEMPLATES = Path(__file__).with_name("prompts")
QUALITY = "diagnostic:quality"
HPS = "hpsv3"


def records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {n}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path} at line {n}")
            yield row


def index(path: Path, key: str) -> dict[str, dict]:
    result = {}
    for row in records(path):
        if row[key] in result:
            raise ValueError(f"Duplicate {key} in {path}")
        result[row[key]] = row
    if not result:
        raise ValueError(f"No records in {path}")
    return result


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def eligible(reference: dict) -> bool:
    audit = reference["audit"]
    expected = "compatible" if reference["role"] == "Entity" else "not_applicable"
    return (
        audit["status"] in {"matched", "partial"}
        and 0.70 <= audit["confidence"] <= 1
        and audit["target_is_main_subject"] is True
        and audit["parent_status"] == expected
    )


def reference_path(directory: Path, reference: dict) -> Path:
    digest = reference["sha256"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid SHA-256 digest")
    extension = {"PNG": "png", "JPEG": "jpg"}[reference["format"]]
    return directory / f"{digest}.{extension}"


def verified(path: Path, reference: dict) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == reference["bytes"]
        and file_hash(path) == reference["sha256"]
    )


@dataclass
class Benchmark:
    name: str
    prompts: dict[str, dict]
    concepts: dict[str, dict]
    references: dict[str, dict]
    digest: str

    @classmethod
    def load(cls, name: str, root: Path = DATA_ROOT) -> Benchmark:
        if name not in BENCHMARKS:
            raise ValueError(f"Unknown benchmark {name}")
        folder = root / name
        files = [folder / f"{stem}.jsonl" for stem in ("benchmark", "concepts", "reference_index")]
        templates = sorted(p for p in TEMPLATES.iterdir() if p.suffix in {".txt", ".json"})
        digest = fingerprint({p.name: file_hash(p) for p in files + templates})
        return cls(name, index(files[0], "prompt_id"), index(files[1], "concept_id"),
                   index(files[2], "concept_id"), digest)

    def select(self, task: str | None = None, limit: int | None = None) -> list[dict]:
        rows = [r for r in self.prompts.values() if not task or r["task"] == task]
        if not rows:
            raise ValueError("The selection contains no prompts")
        return rows[:limit]
