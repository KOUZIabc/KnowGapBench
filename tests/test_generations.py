"""Verify model selection, authenticated bytes and safe generation installation."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

import pytest

from knowgapbench import archive
from knowgapbench.data import Benchmark, TASK_NAMES
from scripts import download_generations as installer


def test_release_inventory(knowledge, common):
    release = json.loads(installer.MANIFEST.read_text())["archives"]
    assert len(release) == len({a["path"] for a in release}) == 15
    for data, models, total in [(knowledge, 11, 39877), (common, 4, 3860)]:
        runs = [a for a in release if a["benchmark"] == data.name]
        assert len(runs) == len({a["model"] for a in runs}) == models
        assert sum(a["image_count"] for a in runs) == total
        for a in runs:
            assert a["path"] == f"generations/{data.name}/{Path(a['path']).stem}.tar"
            assert a["image_count"] == a["prompt_count"] <= len(data.prompts) == a["benchmark_prompt_count"]
            assert a["bytes"] > 0 and len(bytes.fromhex(a["sha256"])) == 32


@pytest.mark.parametrize("benchmark,slug,name,count", [
    ("knowgapbench", "boogu-image", "Boogu-Image", 3698),
    ("knowgapbench", "sensenova-u1.5", "SenseNova-U1.5", 3698),
    ("commonconceptbench", "sensenova-u1.5", "SenseNova-U1.5", 956),
])
def test_published_run(benchmark, slug, name, count):
    archives = json.loads(installer.MANIFEST.read_text())["archives"]
    run = next(a for a in archives if a["path"] == f"generations/{benchmark}/{slug}.tar")
    assert (run["model"], run["image_count"]) == (name, count)


def test_model_must_have_evaluated_run(capsys):
    with pytest.raises(SystemExit):
        installer.main(["--benchmark", "commonconceptbench", "--model", "z-image"])
    assert "Available models for commonconceptbench" in capsys.readouterr().err


@pytest.mark.parametrize("problem", [None, "hash", "path", "duplicate", "prompt", "missing"])
def test_install(tiny, monkeypatch, problem):
    data, row, _, folder = tiny
    pid = row["prompt_id"]
    image = (folder / f"{pid}.png").read_bytes()
    image_name = f"example/{pid}.png"
    item = {
        "prompt_id": pid, "model": "Example", "prompt": row["prompt"],
        "task": TASK_NAMES[row["task"]], "image_relpath": image_name,
        "bytes": len(image), "sha256": sha256(image).hexdigest(),
    }
    if problem == "prompt":
        item["prompt"] = "Different prompt"
    entries = [("example/../outside" if problem == "path" else image_name, image)]
    if problem == "duplicate":
        entries *= 2
    if problem != "missing":
        entries.append(("example/manifest.jsonl", json.dumps(item).encode()))
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, content in entries:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, BytesIO(content))
    payload = buf.getvalue()
    record = {
        "benchmark": data.name, "model": "Example", "image_count": 1,
        "path": f"generations/{data.name}/example.tar", "bytes": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }
    manifest = folder / "inventory.json"
    manifest.write_text(json.dumps({"archives": [record]}))
    monkeypatch.setattr(installer, "MANIFEST", manifest)
    monkeypatch.setattr(Benchmark, "load", lambda name: data)

    def transfer(url, partial, size, timeout):
        assert url == f"{archive.HF_BASE}/{record['path']}"
        partial.write_bytes(b"x" * size if problem == "hash" else payload)

    monkeypatch.setattr(archive, "_transfer", transfer)
    output = folder / "images"
    args = ["--model", "example", "--output-dir", str(output)]
    dest = output / data.name / "example"
    assert installer.main(args) == int(bool(problem))
    assert not (dest.parent / "outside").exists()
    if problem:
        assert not dest.exists()
    else:
        assert (dest / f"{pid}.png").read_bytes() == image
        assert json.loads((dest / "manifest.jsonl").read_text()) == item
        assert installer.main(args) == 1
