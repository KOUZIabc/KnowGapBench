"""Apply the prerequisite graph before pooling by concept or concept pair."""

from __future__ import annotations

from collections import defaultdict
import math
from statistics import fmean

from .data import HPS, QUALITY, TASKS

ATOMS = frozenset(("object_presence", "attribute_binding", "relation", "count"))
COMPONENTS = {
    "Object Presence": "object_presence",
    "Attribute Binding": "attribute_binding",
    "Relation": "relation",
}
METRICS = ("Parent", "Knowledge", "Atomic", "Style", "HPSv3")


def mean(values):
    available = [value for value in values if value is not None]
    return fmean(available) if available else None


def raw_score(row: dict, category: str) -> float | None:
    """Validate the judge's scale. Unavailable observations have no numeric value."""
    if row.get("status") == "not_judgeable":
        return None
    if row.get("status") != "scored":
        raise ValueError(f"Invalid judgment status for {category}")
    score = row.get("score")
    if category == HPS:
        if type(score) not in (float, int) or not math.isfinite(score):
            raise ValueError("HPSv3 requires a finite score")
        return float(score)
    if type(score) is not int or not 0 <= score <= 4:
        raise ValueError(f"Invalid 0 to 4 rating for {category}")
    if category in ATOMS and score not in (0, 4):
        raise ValueError(f"Expected a binary rating of 0 or 4 for {category}")
    return score / 4.0


def gate(claims: list[dict], raw: dict[str, float | None]) -> dict[str, float | None]:
    """Take minima over *gated* prerequisites, independent of claim order."""
    pending = {c["claim_id"]: c["dependencies"] for c in claims}
    if len(pending) != len(claims) or pending.keys() != raw.keys():
        raise ValueError("Duplicated or missing claim")
    gated = {}
    while pending:
        ready = [key for key, deps in pending.items() if all(d in gated for d in deps)]
        if not ready:
            raise ValueError("Cyclic or missing prerequisite")
        for key in ready:
            values = [raw[key]] + [gated[d] for d in pending.pop(key)]
            gated[key] = None if None in values else min(values)
    return gated


def score_prompt(prompt: dict, judgments: dict[str, dict]) -> dict:
    """Score a single image, keeping raw and gated values available for inspection."""
    claims = prompt["atomic_claims"]
    expected = {c["claim_id"] for c in claims}
    if set(judgments) - {HPS, QUALITY} != expected:
        raise ValueError(f"Incomplete or unexpected judgments for {prompt['prompt_id']}")
    raw = {c["claim_id"]: raw_score(judgments[c["claim_id"]], c["category"]) for c in claims}
    gated = gate(claims, raw)
    by_kind = defaultdict(list)
    for c in claims:
        by_kind[c["category"]].append(gated[c["claim_id"]])

    parents = [s for s in by_kind["parent"] if s is not None]
    targets = by_kind["knowledge"]
    if len(targets) != len(prompt["target_concept_ids"]) or not targets:
        raise ValueError("Expected one Knowledge judgment per target")
    if prompt["task"] == "JC":
        if len(targets) != 2:
            raise ValueError("JC requires exactly two targets")
        knowledge = None if None in targets else fmean(targets)
        unit = tuple(sorted(prompt["target_concept_ids"]))
    else:
        knowledge = min((v for v in targets if v is not None), default=None)
        unit = (prompt["primary_concept_id"],)

    return {
        "prompt_id": prompt["prompt_id"],
        "task": prompt["task"],
        "unit": unit,
        "family": prompt["evaluation_family"],
        "Parent": min(parents, default=None),
        "Knowledge": knowledge,
        "Atomic": mean(s for k in ATOMS for s in by_kind[k]),
        **{name: mean(by_kind[k]) for name, k in COMPONENTS.items()},
        "Style": mean(by_kind["style"]),
        "HPSv3": raw_score(judgments[HPS], HPS) if HPS in judgments else None,
        "quality": raw_score(judgments[QUALITY], QUALITY) if QUALITY in judgments else None,
        "raw": raw,
        "gated": gated,
    }


def macro(samples: list[dict], metric: str) -> tuple[float | None, int]:
    groups = defaultdict(list)
    for sample in samples:
        if sample[metric] is not None:
            groups[tuple(sample["unit"])].append(sample[metric])
    if not groups:
        return None, 0
    scale = 1 if metric == "HPSv3" else 100
    return scale * fmean(fmean(values) for values in groups.values()), len(groups)


def aggregate(samples: list[dict]) -> dict:
    if not samples:
        raise ValueError("No scored prompts")
    if len({s["prompt_id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate prompt scores")
    tasks = {}
    for task in TASKS:
        rows = [s for s in samples if s["task"] == task]
        if rows:
            scores = {m: macro(rows, m) for m in METRICS}
            tasks[task] = {
                "images": len(rows),
                **{key: score for key, (score, _) in scores.items()},
                "units": {key: n for key, (_, n) in scores.items()},
            }

    overall, count = macro(samples, "Knowledge")
    composition = [s for s in samples if s["task"] in ("SC", "JC")]
    families = sorted({s["family"] for s in samples if s["family"] not in ("joint", "common")})
    return {
        "images": len(samples),
        "tasks": tasks,
        "Overall": overall,
        "knowledge_units": count,
        "composition_sc_jc": {m: macro(composition, m)[0] for m in COMPONENTS},
        "Style": macro(samples, "Style")[0],
        "HPSv3": macro(samples, "HPSv3")[0],
        "knowledge_by_family": {
            k: macro([s for s in samples if s["family"] == k], "Knowledge")[0]
            for k in families
        },
    }
