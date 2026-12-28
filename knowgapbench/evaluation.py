"""Plan isolated conversations, persist individual answers and resume safely."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import json
from pathlib import Path

from .backends import ChatServer, OfflineJudge, Preference, judge_call
from .data import Benchmark, HPS, QUALITY, file_hash, fingerprint, records, reference_path, verified
from .judge import build_questions
from .scoring import aggregate, raw_score, score_prompt


def _image(directory: Path, pid: str) -> Path | None:
    paths = [directory / (pid + ext) for ext in (".png", ".jpg", ".jpeg", ".webp")]
    matches = [p for p in paths if p.is_file()]
    if len(matches) > 1:
        raise ValueError(f"Multiple generated images for {pid}")
    return matches[0] if matches else None


def _judge_id(args) -> str:
    if args.backend == "api" or args.local_engine == "server":
        endpoint = args.api_base if args.backend == "api" else args.local_url
        return fingerprint([args.backend, endpoint, args.model])
    model = str(args.model_path.resolve()) if args.model_path else None
    return fingerprint([args.local_engine, model, args.tensor_parallel_size])


def _read_cache(path: Path, benchmark: Benchmark, judge_id=None) -> dict:
    rows = defaultdict(dict)
    images = {}
    judges = set()
    for row in records(path):
        pid, key = row["prompt_id"], row["claim_id"]
        if row["benchmark_sha256"] != benchmark.digest or pid not in benchmark.prompts:
            raise ValueError("Cache belongs to a different benchmark or template version")
        judges.add(row["judge_sha256"])
        if len(judges) > 1 or (judge_id and row["judge_sha256"] != judge_id):
            raise ValueError("Judge configuration changed. Use a separate output file")
        if images.setdefault(pid, row["image_sha256"]) != row["image_sha256"]:
            raise ValueError(f"Mixed images in cache for {pid}")
        if key in rows[pid]:
            raise ValueError(f"Duplicate judgment for {pid} / {key}")
        kinds = {c["claim_id"]: c["category"] for c in benchmark.prompts[pid]["atomic_claims"]}
        kinds.update({QUALITY: "quality", HPS: HPS})
        if key not in kinds:
            raise ValueError(f"Unexpected judgment for {pid} / {key}")
        raw_score(row, kinds[key])
        rows[pid][key] = row
    return rows


def _recover_tail(path: Path):
    """Only a final, unterminated write can be discarded after an interruption."""
    if not path.is_file() or not path.stat().st_size:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, 2)
        if stream.read(1) == b"\n":
            return
        stream.seek(0)
        start = 0
        for line in stream:
            if line.endswith(b"\n"):
                start += len(line)
        try:
            json.loads(line)
        except (ValueError, UnicodeError):
            if start == 0:
                raise ValueError("Unrecognized output file. Choose an empty cache") from None
            stream.truncate(start)
        else:
            stream.write(b"\n")


def _summarize(benchmark, rows, expected_hps=False):
    samples = []
    for pid, values in rows.items():
        if QUALITY not in values or (expected_hps and HPS not in values):
            raise ValueError(f"Incomplete cache for {pid}. Resume evaluation first")
        samples.append(score_prompt(benchmark.prompts[pid], values))
    return {"benchmark": benchmark.name, "benchmark_size": len(benchmark.prompts),
            **aggregate(samples)}, samples


def score_file(benchmark: Benchmark, path: Path):
    return _summarize(benchmark, _read_cache(path, benchmark))


def _answers(pending, args, network):
    if not pending:
        return
    if not network:
        runner = OfflineJudge(args)
        try:
            for question in pending:
                yield question, judge_call(runner, question, args.max_retries)
        finally:
            runner.close()
        return

    runner = ChatServer(args)
    # Bound outstanding requests so an error still leaves a useful, resumable file.
    with ThreadPoolExecutor(max_workers=args.concurrency) as workers:
        for start in range(0, len(pending), args.concurrency * 2):
            batch = pending[start:start + args.concurrency * 2]
            futures = {workers.submit(judge_call, runner, q, args.max_retries): q for q in batch}
            for future in as_completed(futures):
                yield futures[future], future.result()


def evaluate(benchmark: Benchmark, args, *, distributed=None):
    leader = distributed is None or distributed.get_rank() == 0
    selected = benchmark.select(args.task, args.limit)
    network = args.backend == "api" or args.local_engine == "server"
    judge_id = _judge_id(args)
    output = args.output
    if not args.dry_run and leader:
        _recover_tail(output)
    if distributed is not None:
        distributed.barrier()
    cache = {}
    if not args.dry_run and output.exists():
        cache = _read_cache(output, benchmark, judge_id)

    counts = Counter()
    images = {}
    hashes = {}
    checked = set()
    missing = 0
    pending = []
    selected_rows = {}
    for prompt in selected:
        pid = prompt["prompt_id"]
        image = args.images / f"{pid}.png" if args.dry_run else _image(args.images, pid)
        if image is None:
            if not args.allow_missing_images:
                raise FileNotFoundError(f"Missing generated image for {pid} in {args.images}")
            missing += 1
            continue
        images[pid] = image
        selected_rows[pid] = cache.get(pid, {})
        if not args.dry_run:
            hashes[pid] = file_hash(image)
            if any(r["image_sha256"] != hashes[pid] for r in selected_rows[pid].values()):
                raise ValueError(f"Generated image changed for {pid}. Use a separate output file")
        for q in build_questions(benchmark, prompt, image, args.references):
            counts[q.category] += 1
            if args.dry_run or q.claim_id in selected_rows[pid]:
                continue
            if q.reference and q.reference not in checked:
                for cid in prompt["target_concept_ids"]:
                    ref = benchmark.references[cid]
                    if reference_path(args.references, ref) == q.reference:
                        if not verified(q.reference, ref):
                            raise ValueError(f"Missing or invalid reference for {cid} at {q.reference}")
                        checked.add(q.reference)
                        break
            pending.append(q)

    if not images:
        raise ValueError("No generated images matched the selection")
    if args.dry_run:
        return {"benchmark": benchmark.name, "images": len(images), "questions": sum(counts.values()),
                "by_category": dict(counts), "hpsv3_calls": len(images) if args.with_hpsv3 else 0,
                "dry_run": True}

    if distributed is not None:
        distributed.barrier()
    if leader:
        output.parent.mkdir(parents=True, exist_ok=True)
    writer = output.open("a", encoding="utf-8") if leader else nullcontext()
    with writer as stream:
        def save(pid, key, result):
            record = {"prompt_id": pid, "claim_id": key, "benchmark_sha256": benchmark.digest,
                      "judge_sha256": judge_id, "image_sha256": hashes[pid], **result}
            if stream is not None:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            selected_rows[pid][key] = record

        if args.with_hpsv3 and leader:
            needed = [pid for pid in images if HPS not in selected_rows[pid]]
            if needed:
                preference = Preference(args)
                for pid in needed:
                    save(pid, HPS, preference(benchmark.prompts[pid]["prompt"], images[pid]))
                del preference
        for question, result in _answers(pending, args, network):
            save(question.prompt_id, question.claim_id, result)
    if not leader:
        return None
    summary, _ = _summarize(benchmark, selected_rows, args.with_hpsv3)
    return {**summary, "missing_images": missing, "new_judgments": len(pending),
            "cached_judgments": sum(counts.values()) - len(pending)}
