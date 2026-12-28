#!/usr/bin/env python3
"""Install one evaluated model's images from the Hugging Face dataset."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knowgapbench.archive import HF_BASE, fetch_part
from knowgapbench.data import BENCHMARKS, TASK_NAMES, Benchmark

MANIFEST = Path(__file__).resolve().parents[1] / "knowgapbench" / "generations.manifest.json"


def unpack(archive, directory, data, model, record):
    """Install a complete run atomically, accepting only benchmark IDs and its manifest."""
    images = {}
    manifest = None
    with TemporaryDirectory(dir=directory) as staging:
        root = Path(staging) / model
        root.mkdir()
        with tarfile.open(archive, mode="r:") as tar:
            for member in tar:
                path = Path(member.name)
                if not member.isfile() or member.name != f"{model}/{path.name}":
                    raise ValueError(f"Unexpected archive member {member.name!r}")
                if path.name == "manifest.jsonl" and manifest is None:
                    manifest = tar.extractfile(member).read()
                    continue
                pid = path.stem
                if path.suffix != ".png" or pid not in data.prompts or pid in images:
                    raise ValueError(f"Unexpected or duplicate image {member.name!r}")
                image = tar.extractfile(member).read()
                (root / path.name).write_bytes(image)
                prompt = data.prompts[pid]
                images[pid] = {
                    "prompt_id": pid, "model": record["model"], "prompt": prompt["prompt"],
                    "task": TASK_NAMES[prompt["task"]], "image_relpath": member.name,
                    "bytes": len(image), "sha256": sha256(image).hexdigest(),
                }
        if not manifest or len(images) != record["image_count"]:
            raise ValueError("Incomplete generation archive")
        for line in manifest.splitlines():
            row = json.loads(line)
            if not isinstance(row, dict) or images.pop(row.get("prompt_id"), None) != row:
                raise ValueError("Generation manifest does not match the images and prompts")
        if images:
            raise ValueError("Incomplete generation manifest")
        (root / "manifest.jsonl").write_bytes(manifest)
        root.rename(directory / model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=BENCHMARKS[0])
    parser.add_argument("--model", required=True, help="Model slug, for example gpt-image-2")
    parser.add_argument("--output-dir", type=Path, default=Path("images"),
                        help="Root for <benchmark>/<model> (default: images)")
    parser.add_argument("--archive-dir", type=Path, help="Reuse and keep tar files for this benchmark")
    args = parser.parse_args(argv)
    try:
        archives = json.loads(MANIFEST.read_text(encoding="utf-8"))["archives"]
        choices = {Path(a["path"]).stem: a for a in archives if a["benchmark"] == args.benchmark}
        if args.model not in choices:
            parser.error(f"Available models for {args.benchmark}: " + ", ".join(choices))
        record = choices[args.model]
        directory = args.output_dir / args.benchmark
        target = directory / args.model
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"{target} already exists. Choose a fresh --output-dir.")
        directory.mkdir(parents=True, exist_ok=True)
        cache = args.archive_dir or directory / ".download"
        cache.mkdir(parents=True, exist_ok=True)
        base = f"{HF_BASE}/generations/{args.benchmark}"
        archive = fetch_part({**record, "name": f"{args.model}.tar"}, cache, 60, base)
        unpack(archive, directory, Benchmark.load(args.benchmark), args.model, record)
        if not args.archive_dir:
            archive.unlink()
        print(f"Installed {record['image_count']:,} images in {target}")
        return 0
    except (OSError, ValueError, tarfile.TarError, requests.RequestException) as exc:
        print(f"Generation installation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
