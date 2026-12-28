"""Exercise the release installer against an HTTP server and a split in-memory tar."""

from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import tarfile
from threading import Thread

import pytest

from knowgapbench import archive
from knowgapbench.data import BENCHMARKS, Benchmark, reference_path
from scripts.download_references import main, parse_args


def bundle(entries):
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as output:
        for key, content in entries:
            member = tarfile.TarInfo(key)
            if content is None:
                member.type = tarfile.SYMTYPE
                member.linkname = "../outside"
                output.addfile(member)
            else:
                member.size = len(content)
                output.addfile(member, BytesIO(content))
    raw = buf.getvalue()
    # Cut through a file body and a tar header, not just between members.
    pieces = [raw[:520], raw[520:1200], raw[1200:]]
    assets = {f"images.tar.part-{i:02d}": part for i, part in enumerate(pieces)}
    manifest = {
        "version": archive.VERSION, "sha256": sha256(raw).hexdigest(), "bytes": len(raw),
        "parts": [{"name": key, "sha256": sha256(value).hexdigest(), "bytes": len(value)}
                  for key, value in assets.items()],
    }
    return assets, manifest


@contextmanager
def server(assets, support_ranges=True):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            name = self.path.split("/")[-1]
            value = assets[name]
            header = self.headers.get("Range")
            calls.append((name, header))
            if header and support_ranges:
                start = int(header[6:-1])
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(value) - 1}/{len(value)}")
                value = value[start:]
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(value)))
            self.end_headers()
            self.wfile.write(value)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = Thread(target=http.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}", calls
        finally:
            http.shutdown()
            thread.join()


@pytest.fixture
def libraries(tiny, monkeypatch):
    data, row, ref, folder = tiny
    primary = reference_path(folder, ref).read_bytes()
    secondary = next(folder.glob("kgb*.png")).read_bytes()
    primary_id, = row["target_concept_ids"]
    datasets, entries = {}, {}
    for name, payload in zip(BENCHMARKS, (primary, secondary)):
        record = {**ref, "sha256": sha256(payload).hexdigest(), "bytes": len(payload)}
        targets = [primary_id, "alias"] if name == BENCHMARKS[0] else [primary_id]
        prompt = dict(row, target_concept_ids=targets)
        datasets[name] = Benchmark(name, {"prompt": prompt}, data.concepts,
                                   dict.fromkeys(targets, record), "fixture")
        entries[reference_path(Path(name), record).as_posix()] = payload
    monkeypatch.setattr(Benchmark, "load", lambda name, root: datasets[name])
    monkeypatch.setattr(archive, "MANIFEST", folder / "manifest.json")
    return entries, folder / "references"


@pytest.mark.parametrize("ranges", [True, False])
def test_default_pull_resume_deduplication_and_offline_verification(libraries, monkeypatch, capsys, ranges):
    entries, root = libraries
    assets, manifest = bundle(entries.items())
    archive.MANIFEST.write_text(json.dumps(manifest))
    cache = root / ".download"
    cache.mkdir(parents=True)
    first, second, third = assets
    (cache / first).write_bytes(assets[first])
    (cache / (second + ".partial")).write_bytes(assets[second][:56])
    monkeypatch.chdir(root.parent)
    with server(assets, ranges) as (url, calls):
        monkeypatch.setitem(archive.REFERENCE_SOURCES, "hf", url)
        assert main([]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report == {"benchmark": "all", "references": 2, "entries": 3, "verified": 2, "installed": 2}
        assert calls == [(second, "bytes=56-"), (third, None)]
        assert not list(cache.iterdir())
        for key, content in entries.items():
            assert (root / key).read_bytes() == content
        assert main([]) == main(["--verify-only"]) == 0 and len(calls) == 2
        (root / next(iter(entries))).write_bytes(b"damaged")
        assert main(["--verify-only"]) == 1 and len(calls) == 2
        assert main(["--output-dir", str(root)]) == 0
        assert json.loads(capsys.readouterr().out.splitlines()[-1])["installed"] == 1


def test_invalid_part_rejected_before_extraction(libraries, monkeypatch):
    entries, root = libraries
    assets, manifest = bundle(entries.items())
    archive.MANIFEST.write_text(json.dumps(manifest))
    first = next(iter(assets))
    assets[first] = b"x" * len(assets[first])
    with server(assets) as (url, calls):
        monkeypatch.setitem(archive.REFERENCE_SOURCES, "hf", url)
        assert main(["--output-dir", str(root)]) == 1
        assert len(calls) == 1
        assert not list(root.rglob("*.png")) and not list(root.rglob("*.partial"))


@pytest.mark.parametrize("problem", ["path", "link", "duplicate", "missing", "image", "archive"])
def test_bad_archive_or_member_is_rejected(libraries, problem, capsys):
    entries, root = libraries
    items = list(entries.items())
    key, value = items[0]
    if problem == "path":
        items[0] = ("../outside", value)
    elif problem == "link":
        items[0] = (key, None)
    elif problem == "duplicate":
        items.append(items[0])
    elif problem == "missing":
        items.pop()
    elif problem == "image":
        items[0] = (key, b"x" * len(value))
    assets, manifest = bundle(items)
    if problem == "archive":
        manifest["sha256"] = "0" * 64
    archive.MANIFEST.write_text(json.dumps(manifest))
    cache = root.parent / "parts"
    cache.mkdir()
    for name, payload in assets.items():
        (cache / name).write_bytes(payload)
    assert main(["--output-dir", str(root), "--parts-dir", str(cache)]) == 1
    error = capsys.readouterr().err
    assert "SHA-256" in error if problem in ("archive", "image") else "archive" in error.lower()
    assert not (root.parent / "outside").exists()
    assert not list(root.rglob("*.partial"))
    if problem == "image":
        assert not (root / key).exists()


@pytest.mark.parametrize("source", ["hf", "github"])
def test_reference_source(libraries, monkeypatch, source):
    entries, root = libraries
    assets, manifest = bundle(entries.items())
    archive.MANIFEST.write_text(json.dumps(manifest))
    urls = []

    def transfer(url, partial, size, timeout):
        urls.append(url)
        partial.write_bytes(assets[url.split("/")[-1]])

    monkeypatch.setattr(archive, "_transfer", transfer)
    assert main(["--source", source, "--output-dir", str(root)]) == 0
    base = {
        "hf": "https://huggingface.co/datasets/kouzi789/KnowGapBench/resolve/main/references",
        "github": "https://github.com/KOUZIabc/KnowGapBench/releases/download/v1.0.0",
    }[source]
    assert urls == [f"{base}/{name}" for name in assets]


@pytest.mark.parametrize("mode", ["--verify-only", "--from-source-urls", "--mirror-base=https://example.org"])
def test_reference_source_requires_archive_mode(mode):
    with pytest.raises(SystemExit):
        parse_args(["--source", "hf", mode])
