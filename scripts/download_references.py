#!/usr/bin/env python3
"""Install both audited libraries from Hugging Face or GitHub Releases, or check existing files offline."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import tarfile

from PIL import Image
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knowgapbench.archive import REFERENCE_SOURCES, pull
from knowgapbench.cli import add_task_argument
from knowgapbench.data import BENCHMARKS, DATA_ROOT, Benchmark, eligible, reference_path, verified
from knowgapbench.references import download


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--benchmark", choices=BENCHMARKS, help="Limit installation to one benchmark")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output-dir", type=Path, default=Path("references"),
                        help="Root for the two benchmark subdirectories (default: references)")
    output.add_argument("--output", type=Path, help="Exact directory for a single benchmark")
    parser.add_argument("--parts-dir", type=Path, help="Reuse and retain archive parts in this directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--source", choices=REFERENCE_SOURCES,
                       help="Download from Hugging Face (hf, default) or GitHub Releases (github)")
    modes.add_argument("--from-source-urls", action="store_true", help="Use individual public source URLs")
    modes.add_argument("--mirror-base", help="Use an alternative base URL with files named by SHA-256")
    modes.add_argument("--verify-only", action="store_true", help="Check files without any network requests")
    add_task_argument(parser)
    parser.add_argument("--limit", type=int, help="Select the first N prompts before deduplicating targets")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent source or mirror requests")
    parser.add_argument("--timeout", type=float, default=60, help="Network read timeout in seconds")
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.concurrency < 1 or (args.limit is not None and args.limit <= 0):
        parser.error("Timeout, concurrency and limit must be positive")
    if args.parts_dir and (args.verify_only or args.from_source_urls or args.mirror_base):
        parser.error("--parts-dir applies only to archive downloads")
    if not args.benchmark and (args.output or args.limit or args.task):
        args.benchmark = BENCHMARKS[0]
    return args


def run(args):
    use_archive = not (args.verify_only or args.from_source_urls or args.mirror_base)
    names = BENCHMARKS if use_archive or not args.benchmark else [args.benchmark]
    datasets = [Benchmark.load(name, args.data_root) for name in names]
    targets, refs = {}, {}
    entries = 0
    for data in datasets:
        if args.benchmark and args.benchmark != data.name:
            continue
        selection = data.select(args.task, args.limit)
        ids = {cid for row in selection for cid in row["target_concept_ids"]}
        entries += len(ids)
        directory = args.output or args.output_dir / data.name
        for cid in sorted(ids):
            ref = data.references[cid]
            if not eligible(ref):
                raise ValueError(f"Ineligible reference for {cid}")
            path = reference_path(directory, ref)
            key = f"{data.name}/{path.name}"
            targets[key] = path
            refs[key] = ref

    counts = Counter()
    if use_archive:
        cache = args.parts_dir or args.output_dir / ".download"
        counts["installed"] = pull(datasets, targets, cache, args.timeout,
                                   keep_parts=bool(args.parts_dir), source=args.source or "hf")
    elif not args.verify_only:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            jobs = {pool.submit(download, refs[key], path.parent, args.timeout,
                                mirror_base=args.mirror_base): key for key, path in targets.items()}
            for job in as_completed(jobs):
                try:
                    if job.result() == "downloaded":
                        counts["installed"] += 1
                except (OSError, ValueError, requests.RequestException, Image.DecompressionBombError) as exc:
                    print(f"{jobs[job]}: {exc}", file=sys.stderr)
    for key, path in targets.items():
        if verified(path, refs[key]):
            counts["verified"] += 1
        else:
            counts["failed"] += 1
            print(f"Missing or invalid reference {key}", file=sys.stderr)
    print(json.dumps({"benchmark": args.benchmark or "all", "entries": entries,
                      "references": len(targets), **counts}))
    return int(bool(counts["failed"]))


def main(argv=None):
    try:
        return run(parse_args(argv))
    except (OSError, ValueError, tarfile.TarError, requests.RequestException) as exc:
        print(f"Reference installation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
