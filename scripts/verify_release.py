#!/usr/bin/env python3
"""Offline integrity and privacy checks for a clean release checkout."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image

from knowgapbench.archive import MANIFEST, VERSION
from knowgapbench.data import BENCHMARKS, Benchmark, eligible, file_hash, reference_path
from knowgapbench.judge import GUIDANCE, build_questions
from scripts.download_generations import MANIFEST as GENERATIONS

CJK = re.compile(
    r"[\u2e80-\u303f\u3040-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    r"\uac00-\ud7af\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef\U00020000-\U000323af]"
)
FORBIDDEN = re.compile(
    r"/(?:mnt|home)/|(?<![a-z0-9.])/(?:opt|users|root)/|(?<![a-z0-9])s[k]-|[a-z]:\\(?:users|windows)\\"
    r"|(?:api[_-]?key|token|password|authorization|secret|signature)=[^&\s]+"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|https?://(?:localhost|[^/\s]*(?:\.internal|\.local))\b",
    re.I,
)
IP = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RELATIONS = {
    "located to the left of": 47, "located to the right of": 50,
    "located above": 57, "positioned below": 38, "positioned in front of": 51,
    "located behind": 60, "located next to": 46, "located near": 64, "distant from": 53,
}
EXPECTED = {
    "knowgapbench": ({"CR": 973, "CI": 976, "SC": 1149, "JC": 600}, 3286, 2086, 18762),
    "commonconceptbench": ({"CR": 300, "CI": 350, "SC": 350}, 632, 463, 5793),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_text(text, name):
    require(not CJK.search(text), f"Disallowed Unicode in {name}")
    require(not FORBIDDEN.search(text), f"Restricted path or credential in {name}")
    for match in IP.finditer(text):
        # The release also contains a bibliographic clade designation.
        if text[max(0, match.start() - 6):match.start()] != "clade ":
            require(match.group() == "127.0.0.1", f"Unexpected network address in {name}")


def check_asset(path, relative):
    """Check binary site assets without interpreting compressed bytes as Unicode."""
    if path.suffix == ".woff2":
        header = path.read_bytes()[:48]
        require(len(header) == 48 and header[:4] == b"wOF2", f"Invalid font: {relative}")
        require(int.from_bytes(header[8:12], "big") == path.stat().st_size,
                f"Incomplete font: {relative}")
        require(not any(header[28:48]), f"Unexpected extended font metadata: {relative}")
    else:
        with Image.open(path) as image:
            require(image.format == {".webp": "WEBP", ".jpg": "JPEG"}[path.suffix],
                    f"Unexpected image type: {relative}")
            require(not image.getexif() and not set(image.info) & {"exif", "xmp", "comment", "icc_profile"},
                    f"Unexpected image metadata: {relative}")
            image.load()


def check_manifest(data):
    release = json.loads(MANIFEST.read_text(encoding="utf-8"))
    require(release["version"] == VERSION and
            sum(p["bytes"] for p in release["parts"]) == release["bytes"],
            "Invalid reference manifest")
    for i, part in enumerate(release["parts"]):
        require(part["name"] == f"{release['archive']}.part-{i:02d}" and
                0 < part["bytes"] <= 1_850_000_000 and re.fullmatch("[0-9a-f]{64}", part["sha256"]),
                "Invalid release part")
    inventory = {ref["sha256"]: ref["bytes"] for ref in data.references.values()}
    require(release["benchmarks"][data.name] == {
        "entries": len(data.references), "images": len(inventory), "bytes": sum(inventory.values())
    }, "Reference manifest and index disagree")


def check_files(root):
    sizes = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(p in {".git", "__pycache__", ".pytest_cache", ".venv"} for p in relative.parts):
            continue
        require(not path.is_symlink(), f"Symlink in release: {relative}")
        if path.is_dir():
            continue
        audit_text(str(relative), relative)
        sizes[str(relative)] = path.stat().st_size
        if relative.parts[:2] == ("docs", "assets") and path.suffix in {".webp", ".jpg", ".woff2"}:
            check_asset(path, relative)
            continue
        content = path.read_text(encoding="utf-8")
        require("\0" not in content, f"Binary file: {relative}")
        audit_text(content, relative)
        if path.suffix in {".json", ".jsonl"}:
            lines = content.splitlines() if path.suffix == ".jsonl" else [content]
            for line in lines:
                row = json.loads(line)
                if "\\u" in line or "\\/" in line:
                    audit_text(json.dumps(row, ensure_ascii=False), relative)
    require(sum(sizes.values()) < 50 * 1024**2, "Unexpected release size. Check for bundled assets")
    digest_lines = (root / "benchmarks/checksums.sha256").read_text().splitlines()
    targets = {p for p in sizes if p.endswith(".jsonl") or
               (p.startswith("knowgapbench/prompts/") and p.endswith((".txt", ".json")))}
    found = set()
    for line in digest_lines:
        digest, name = line.split("  ", maxsplit=1)
        require(name in targets and name not in found, f"Unexpected checksum entry {name}")
        require(file_hash(root / name) == digest, f"Checksum mismatch for {name}")
        found.add(name)
    require(targets == found and len(targets) == 15, "Incomplete dataset or template checksums")
    return sizes


def check_published_models():
    """Keep the score explorer, gallery credits and installer in sync."""
    def site_data(name):
        script = (ROOT / "docs/data" / f"{name}.js").read_text(encoding="utf-8")
        return json.loads(script.split(f"const {name} = ", 1)[1].strip().removesuffix(";"))

    runs = json.loads(GENERATIONS.read_text(encoding="utf-8"))["archives"]
    models = site_data("models")
    require(Counter(m["type"] for m in models) == {"hosted": 5, "open": 6},
            "Unexpected model coverage")
    published = {a["path"]: a for a in runs if a["benchmark"] == "knowgapbench"}
    require({f"generations/knowgapbench/{m['archive']}" for m in models} == published.keys(),
            "Explorer and installer list different model archives")
    for model in models:
        run = published[f"generations/knowgapbench/{model['archive']}"]
        require((model["images"], model["bytes"]) == (run["image_count"], run["bytes"]),
                f"Archive details disagree for {model['name']}")
    ids = {model["galleryId"] for model in models}
    require(len(ids) == len(models), "Duplicate gallery identifier")
    credits = set()
    for example in site_data("examples"):
        for output in example["outputs"]:
            credits.add(output["model"])
            asset = f"{example['slug']}-{output['model']}.webp"
            require((ROOT / "docs/assets/examples" / asset).is_file(), f"Missing preview {asset}")
    require(credits == ids, "Gallery credits and explorer models disagree")


def check_claims(row, data):
    pid = row["prompt_id"]
    targets = row["target_concept_ids"]
    claims = {c["claim_id"]: c for c in row["atomic_claims"]}
    require(len(claims) == len(row["atomic_claims"]), f"Duplicate claim in {pid}")
    parents = {}
    identities = {}
    for key, c in claims.items():
        require(c["question"] and c["criterion"], f"Empty criterion or question in {pid}")
        kind = c["category"]
        if kind in {"parent", "knowledge"}:
            idx = c["target_index"]
            bucket = parents if kind == "parent" else identities
            require(idx not in bucket and 0 <= idx < len(targets), f"Invalid target in {pid}")
            bucket[idx] = key
        if kind in {"relation", "attribute_binding"}:
            deps = c["dependencies"]
            require(len(deps) == len(set(deps)) == (2 if kind == "relation" else 1),
                    f"Invalid participant count in {pid}")
            require(all(claims[k]["category"] in {"parent", "object_presence"} for k in deps),
                    f"Invalid participant gate in {pid}")
        elif kind != "knowledge":
            require(not c["dependencies"], f"Unexpected prerequisite in {pid}")
    require(len(identities) == len(targets), f"Missing target in {pid}")
    for i, cid in enumerate(targets):
        entity = data.concepts[cid]["role"] == "Entity"
        require((i in parents) == entity, f"Incorrect Parent assignment in {pid}")
        expected = [parents[i]] if entity else []
        require(claims[identities[i]]["dependencies"] == expected, f"Incorrect identity gate in {pid}")


def check_dataset(data):
    check_manifest(data)
    expected, concepts, primary_count, calls = EXPECTED[data.name]
    main = data.name == BENCHMARKS[0]
    require(Counter(r["task"] for r in data.prompts.values()) == expected, "Task counts changed")
    targets = {cid for r in data.prompts.values() for cid in r["target_concept_ids"]}
    require(len(targets) == concepts and targets == data.concepts.keys() == data.references.keys(),
            "Concept, target and reference inventories differ")
    families = {c["evaluation_family"] for c in data.concepts.values()}
    require(families == (set(GUIDANCE) - {"joint", "common"} if main else {"common"}),
            "Unexpected evaluation families")
    for cid, card in data.concepts.items():
        ref = data.references[cid]
        require(ref["canonical_name"] == card["canonical_name"] and ref["role"] == card["role"],
                f"Reference identity mismatch for {cid}")
        require(card["role"] in {"Entity", "Work", "Activity", "Scene", "Style"}, f"Bad role for {cid}")
        require(card["role"] != "Entity" or card["parent_category"], f"Missing Parent for {cid}")
        require(card["wikidata_qid"] is None or re.fullmatch(r"Q\d+", card["wikidata_qid"]),
                f"Malformed QID for {cid}")
        require(eligible(ref) and min(ref["bytes"], ref["width"], ref["height"]) > 0,
                f"Ineligible reference for {cid}")
        reference_path(Path("."), ref)
        url = urlsplit(ref["source_url"])
        require(url.scheme in ("http", "https") and url.hostname and not url.username and not url.port,
                f"Invalid source for {cid}")
        require(not FORBIDDEN.search(unquote(url.query)), f"Sensitive query for {cid}")
    primary = set()
    paired = set()
    relations = Counter()
    num_calls = 0
    for pid, row in data.prompts.items():
        ids = row["target_concept_ids"]
        require(re.fullmatch("[a-z0-9-]+", pid) and row["prompt"].strip(), f"Invalid prompt {pid}")
        require(len(set(ids)) == len(ids) > 0, f"Invalid targets in {pid}")
        if row["task"] == "JC":
            require(main and len(ids) == 2 and row["primary_concept_id"] is None
                    and not paired.intersection(ids) and row["evaluation_family"] == "joint",
                    f"Invalid pair in {pid}")
            paired.update(ids)
        else:
            require((not main or len(ids) == 1) and row["primary_concept_id"] == ids[0]
                    and row["evaluation_family"] == data.concepts[ids[0]]["evaluation_family"],
                    f"Invalid primary in {pid}")
            primary.add(ids[0])
        check_claims(row, data)
        for claim in row["atomic_claims"]:
            if main and claim["category"] == "relation":
                relations[claim["question"].split('"')[2].strip()] += 1
        for q in build_questions(data, row, Path("image.png"), Path("references")):
            require(bool(q.reference) == (q.category == "knowledge"), f"Evidence leak in {pid}")
            num_calls += 1
    require(len(primary) == primary_count and not primary.intersection(paired), "Primary concept mismatch")
    require(num_calls == calls, "Unexpected number of judge calls")
    if main:
        require(relations == RELATIONS and len(paired) == 1200, "Pair or spatial relation mismatch")
    else:
        units = [len({r["primary_concept_id"] for r in data.select(t)}) for t in expected]
        require(units == [300, 326, 275], "CommonConceptBench averaging units changed")
    print(f"{data.name}: {len(data.prompts):,} prompts, {concepts:,} concepts, "
          f"{primary_count:,} primary concepts, {calls:,} judgments")


def main():
    sizes = check_files(ROOT)
    check_published_models()
    for name in BENCHMARKS:
        check_dataset(Benchmark.load(name))
    print("Text, asset metadata and credential checks passed.")
    for name, size in sizes.items():
        print(f"{size:>10,} bytes  {name}")
    print(f"Verified {len(sizes)} files, {sum(sizes.values()):,} bytes in total", flush=True)
    subprocess.run(["du", "-sh", "."], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
