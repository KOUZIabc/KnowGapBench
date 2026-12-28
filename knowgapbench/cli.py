"""Command line interface for evaluation and offline aggregation."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .data import BENCHMARKS, DATA_ROOT, TASK_NAMES, Benchmark
from .evaluation import evaluate, score_file


def _positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def add_task_argument(parser):
    """Accept paper names and keep the frozen records' short identifiers unchanged."""
    lookup = {label: code for code, label in TASK_NAMES.items()}

    def task_code(value):
        if value in TASK_NAMES:
            return value
        if value not in lookup:
            raise argparse.ArgumentTypeError("Choose one of " + ", ".join(lookup))
        return lookup[value]

    parser.add_argument("--task", type=task_code, metavar="TASK",
                        help="Select a task by name (" + ", ".join(lookup) + ")")


def _parser():
    parser = argparse.ArgumentParser(prog="knowgapbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, help="Flat YAML or JSON settings, overridden by flags")
    shared.add_argument("--benchmark", choices=BENCHMARKS, default=BENCHMARKS[0])
    shared.add_argument("--data-root", type=Path, default=DATA_ROOT, help="Directory containing both releases")
    run = commands.add_parser("evaluate", parents=[shared], help="Judge generated images and resume cached calls")
    run.add_argument("--images", type=Path, help="Generated image directory")
    run.add_argument("--references", type=Path, help="Verified reference image directory")
    run.add_argument("--output", type=Path, help="Append-only judgment cache in JSONL format")
    add_task_argument(run)
    run.add_argument("--limit", type=_positive, help="First N prompts in the selected task")
    run.add_argument("--allow-missing-images", action="store_true",
                     help="Skip failed generations and report coverage")
    run.add_argument("--dry-run", action="store_true", help="Render the evaluation plan without images or inference")
    run.add_argument("--backend", choices=("api", "local"), default="api")
    run.add_argument("--model", default="Qwen/Qwen3.8-27B", help="Model name as served")
    run.add_argument("--api-base", help="OpenAI-compatible base URL including /v1")
    run.add_argument("--api-key-env", help="Name of credential environment variable (API default OPENAI_API_KEY)")
    run.add_argument("--concurrency", type=_positive, default=4, help="Simultaneous HTTP requests")
    run.add_argument("--max-retries", type=int, default=3)
    run.add_argument("--timeout", type=float, default=180, help="HTTP timeout in seconds")
    run.add_argument("--local-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--local-engine", choices=("server", "vllm", "transformers"), default="server")
    run.add_argument("--model-path", type=Path, help="Local checkpoint directory for direct inference")
    run.add_argument("--tensor-parallel-size", type=_positive, default=1)
    run.add_argument("--with-hpsv3", action="store_true", help="Add native HPSv3 preference scores")
    run.add_argument("--hps-config", type=Path)
    run.add_argument("--hps-checkpoint", type=Path)
    score = commands.add_parser("score", parents=[shared], help="Recompute gated metrics from the cache")
    score.add_argument("--input", type=Path, help="Judgment cache produced by evaluate")
    score.add_argument("--output", type=Path, help="Save the summary as JSON")
    score.add_argument("--samples-output", type=Path, help="Save per-image raw and gated scores as JSONL")
    return parser, {"score": score, "evaluate": run}


def _config_flags(path, command):
    import yaml

    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid YAML or JSON configuration") from exc
    if not isinstance(values, dict):
        raise ValueError("The configuration must be a flat mapping")
    allowed = {a.dest: a for a in command._actions if a.dest not in ("config", "help")}
    flags = []
    for key, value in values.items():
        if not isinstance(key, str) or key.replace("-", "_") not in allowed:
            raise ValueError(f"Unknown configuration key {key}")
        action = allowed[key.replace("-", "_")]
        flag = action.option_strings[0]
        if action.nargs == 0:
            if type(value) is not bool:
                raise ValueError(f"Expected a Boolean for {key}")
            if value:
                flags.append(flag)
        elif type(value) in (str, int, float):
            flags.append(f"{flag}={value}")
        else:
            raise ValueError(f"Expected a single value for {key}")
    return flags


def parse_args(argv):
    parser, actions = _parser()
    args = parser.parse_args(argv)
    if args.config:
        flags = _config_flags(args.config, actions[args.command])
        args = parser.parse_args([argv[0], *flags, *argv[1:]])
    default_cache = Path("outputs") / args.benchmark / "judgments.jsonl"
    if args.command == "evaluate":
        args.images = args.images or Path("images") / args.benchmark
        args.references = args.references or Path("references") / args.benchmark
        args.output = args.output or default_cache
        if args.max_retries < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Provide nonnegative retries and a positive, finite timeout")
        if args.backend == "api":
            if not args.dry_run and not args.api_base:
                raise ValueError("Provide --api-base for API evaluation")
            if args.local_engine != "server" or args.model_path:
                raise ValueError("Direct inference requires --backend local")
        elif args.local_engine != "server" and not args.dry_run and not args.model_path:
            raise ValueError("Direct inference requires --model-path")
        if args.local_engine == "server" and (args.model_path or args.tensor_parallel_size != 1):
            raise ValueError("Choose a direct local engine for model loading options")
    else:
        args.input = args.input or default_cache
        paths = [p.resolve() for p in (args.input, args.output, args.samples_output) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("Input, summary and sample files must be distinct")
    return args


def _write(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    distributed = None
    try:
        args = parse_args(argv)
        if (args.command == "evaluate" and not args.dry_run
                and args.local_engine == "transformers" and args.tensor_parallel_size > 1):
            if "WORLD_SIZE" not in os.environ:
                launch = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                          "--nproc-per-node", str(args.tensor_parallel_size), "-m", "knowgapbench"]
                return subprocess.run(launch + argv, check=False).returncode
            if int(os.environ["WORLD_SIZE"]) != args.tensor_parallel_size:
                raise ValueError("WORLD_SIZE differs from --tensor-parallel-size")
            import torch

            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            distributed = torch.distributed
            distributed.init_process_group(backend="nccl")
        data = Benchmark.load(args.benchmark, args.data_root)
        if args.command == "evaluate":
            report = evaluate(data, args, distributed=distributed)
            if report is None:
                return 0
        else:
            report, samples = score_file(data, args.input)
            if args.samples_output:
                _write(args.samples_output, "".join(json.dumps(s, allow_nan=False) + "\n" for s in samples))
        result = json.dumps(report, indent=2, allow_nan=False)
        if args.command == "score" and args.output:
            _write(args.output, result + "\n")
        print(result)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f"knowgapbench: {exc}", file=sys.stderr)
        return 1
    finally:
        if distributed is not None and distributed.is_initialized():
            distributed.destroy_process_group()
