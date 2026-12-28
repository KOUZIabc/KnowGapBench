"""One independent conversation per visible requirement, using the en_v3 templates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from string import Template

from .data import Benchmark, QUALITY, TEMPLATES, eligible, reference_path
from .scoring import raw_score

GUIDANCE = json.loads((TEMPLATES / "guidance.json").read_text(encoding="utf-8"))
GENERATED_PIXELS = 768 * 28 * 28
REFERENCE_PIXELS = 512 * 28 * 28


@lru_cache(maxsize=None)
def template(name: str) -> Template:
    return Template((TEMPLATES / f"{name}.txt").read_text(encoding="utf-8").strip())


def _render(name: str, **values) -> str:
    def text(value):
        if isinstance(value, list):
            return "; ".join(str(t) for t in value) or "none"
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return str(value) if value else "none"

    return template(f"{name}.user").substitute({k: text(v) for k, v in values.items()})


@dataclass(frozen=True)
class Question:
    prompt_id: str
    claim_id: str
    category: str
    text: str
    image: Path
    reference: Path | None = None

    def messages(self) -> list[dict]:
        parts = []

        def add(label, path, budget):
            parts.extend([
                {"type": "text", "text": label},
                {"type": "image", "image": str(path), "min_pixels": 64 * 28 * 28,
                 "max_pixels": budget},
            ])

        if self.reference:
            add("Candidate reference image (potentially unreliable)", self.reference, REFERENCE_PIXELS)
        add("Evaluated image", self.image, GENERATED_PIXELS)
        parts.append({"type": "text", "text": self.text})
        return [{"role": "system", "content": template("judge.system").substitute()},
                {"role": "user", "content": parts}]


def build_questions(benchmark: Benchmark, prompt: dict, image: Path, references: Path):
    """Render English evidence only. The task label and other scores stay out of the conversation."""
    pid = prompt["prompt_id"]
    for claim in prompt["atomic_claims"]:
        kind = claim["category"]
        reference = None
        if kind in ("parent", "knowledge"):
            cid = prompt["target_concept_ids"][claim["target_index"]]
            card = benchmark.concepts[cid]
            name = card["canonical_name"]
            if kind == "parent":
                text = _render("parent", concept_name=name, parent_category=card["parent_category"])
            else:
                ref = benchmark.references[cid]
                if not eligible(ref) or ref["role"] != card["role"]:
                    raise ValueError(f"Ineligible reference for {cid}")
                reference = reference_path(references, ref)
                audit = ref["audit"]
                summary = {k: audit[k] for k in ("status", "confidence", "target_is_main_subject")}
                summary["reference_pixels_provided"] = True
                summary["usable_visual_evidence"] = audit["usable_visual_evidence"]
                text = _render(
                    "knowledge", concept_name=name, concept_id=card["wikidata_qid"] or cid,
                    benchmark_role=card["role"].lower(),
                    definition=card["definition"] or
                    "Not provided; use the concept identifier and reliable knowledge.",
                    aliases=card["aliases"], visible_anchors=card["visible_anchors"],
                    confusable_with=card["confusable_with"],
                    wikidata_context={"facts": card["one_hop_facts"]},
                    category_guidance=GUIDANCE[prompt["evaluation_family"]],
                    reference_audit=summary,
                )
        elif kind == "style":
            text = _render("style", style_requirement=claim["criterion"])
        elif kind == "object_presence":
            text = _render("object", question=claim["question"], criterion=claim["criterion"],
                           wikidata_context=claim.get("object_context"))
        elif kind in ("attribute_binding", "relation", "count"):
            name = "atom" if kind == "count" else "composition_atom"
            text = _render(name, question=claim["question"], criterion=claim["criterion"])
        else:
            raise ValueError(f"Unknown claim category {kind}")
        yield Question(pid, claim["claim_id"], kind, text, image, reference)
    yield Question(pid, QUALITY, "quality", _render("quality"), image)


def parse_reply(text: str, category: str) -> dict:
    """Accept JSON inside a code fence or after a reasoning block. Reject invalid ratings."""
    text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```"):
        text = text.removeprefix("```").removeprefix("json").removesuffix("```").strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the judge")
    raw_score(value, category)
    confidence = value.get("confidence")
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError("Invalid judge confidence")
    result = {
        "status": value["status"],
        "score": value["score"] if value["status"] == "scored" else None,
        "confidence": confidence,
        "evidence": str(value.get("evidence") or ""),
    }
    if category == "knowledge":
        use = value.get("reference_use")
        if use not in ("used", "partial", "ignored", "none"):
            raise ValueError("Invalid reference_use")
        result["reference_use"] = use
    return result
