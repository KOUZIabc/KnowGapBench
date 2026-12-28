from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
import sys
from threading import Thread

import pytest

from knowgapbench.backends import ChatServer, judge_call
from knowgapbench.cli import main, parse_args
from knowgapbench.data import Benchmark, reference_path
from knowgapbench.evaluation import evaluate, score_file
from knowgapbench.judge import build_questions
from knowgapbench.references import download, restore
from scripts.download_references import main as download_main


@pytest.fixture
def endpoint():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), payload))
            answer = {"status": "scored", "score": 4, "confidence": 0.98,
                      "reference_use": "used", "evidence": "Visible"}
            body = {"choices": [{"message": {"content": json.dumps(answer)}}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", calls
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("command", [[], ["evaluate"], ["score"]])
def test_module_help(command):
    result = subprocess.run([sys.executable, "-m", "knowgapbench", *command, "--help"],
                            check=True, text=True, capture_output=True)
    assert "usage: knowgapbench" in result.stdout and not result.stderr


@pytest.mark.parametrize("name,count", [("knowgapbench", 18762), ("commonconceptbench", 5793)])
def test_dry_run_needs_no_assets(name, count, capsys, tmp_path):
    path = tmp_path / "unused.jsonl"
    assert main(["evaluate", "--benchmark", name, "--output", str(path), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["questions"] == count
    assert not path.exists()


@pytest.mark.parametrize("name,code", [
    ("Concept Realization", "CR"),
    ("Contextual Integration", "CI"),
    ("Structured Composition", "SC"),
    ("Joint Concept Composition", "JC"),
])
def test_full_task_names(name, code):
    for selector in (name, code):
        assert parse_args(["evaluate", "--dry-run", "--task", selector]).task == code
    with pytest.raises(SystemExit):
        parse_args(["evaluate", "--task", "unknown"])


def test_config_precedence_and_validation(tmp_path):
    args = parse_args(["evaluate", "--config", "configs/api.yaml", "--concurrency", "7"])
    assert args.concurrency == 7
    args = parse_args(["evaluate", "--config", "configs/local.json", "--dry-run"])
    assert args.backend == "local" and args.local_engine == "server"
    wrong = tmp_path / "settings.yaml"
    wrong.write_text("model: test\nunknown: 1\n")
    with pytest.raises(ValueError, match="Unknown configuration"):
        parse_args(["evaluate", "--config", str(wrong)])
    with pytest.raises(ValueError, match="distinct"):
        parse_args(["score", "--input", "scores", "--output", "scores"])


def arguments(folder, *flags):
    return ["evaluate", "--images", str(folder), "--references", str(folder), "--output",
            str(folder / "answers.jsonl"), "--max-retries", "0", *flags]


@pytest.mark.parametrize("backend", ["api", "local"])
def test_round_trip_and_cache(backend, endpoint, tiny, monkeypatch, capsys):
    url, calls = endpoint
    data, prompt, ref, folder = tiny
    monkeypatch.setenv("OPENAI_API_KEY", "example-credential")
    monkeypatch.setattr(Benchmark, "load", lambda *a: data)
    flags = ["--api-base", url] if backend == "api" else ["--local-url", url]
    args = arguments(folder, "--backend", backend, *flags)
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["Overall"] == 100 and len(calls) == 4
    assert [sum(p["type"] == "image_url" for p in body["messages"][1]["content"])
            for _, _, body in calls].count(2) == 1
    for path, auth, body in calls:
        assert path == "/v1/chat/completions"
        assert auth == ("Bearer example-credential" if backend == "api" else None)
        parts = body["messages"][1]["content"]
        assert body["temperature"] == 0
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    answers = folder / "answers.jsonl"
    assert "example-credential" not in answers.read_text()
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["new_judgments"] == 0
    assert len(calls) == 4
    summary = folder / "summary.json"
    samples = folder / "samples.jsonl"
    assert main(["score", "--input", str(answers), "--output", str(summary),
                 "--samples-output", str(samples)]) == 0
    assert json.loads(summary.read_text())["knowledge_units"] == 1
    assert json.loads(samples.read_text())["gated"]["concept:knowledge"] == 1

    lines = answers.read_text().splitlines()
    answers.write_text("\n".join(lines[:3]) + '\n{"partial":')
    assert main(args) == 0
    assert len(calls) == 5
    assert len(answers.read_text().splitlines()) == 4
    with pytest.raises(ValueError, match="Judge configuration"):
        evaluate(data, parse_args([*args, "--model", "another"]))
    (folder / f"{prompt['prompt_id']}.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="image changed"):
        evaluate(data, parse_args(args))


def test_cache_cannot_mix_images_or_incomplete_claims(tiny):
    data, row, ref, folder = tiny
    first = {"prompt_id": row["prompt_id"], "claim_id": "concept:parent",
             "benchmark_sha256": data.digest, "judge_sha256": "a", "image_sha256": "b",
             "score": 3, "status": "scored"}
    path = folder / "cache.jsonl"
    path.write_text(json.dumps(first) + "\n")
    with pytest.raises(ValueError, match="Incomplete"):
        score_file(data, path)
    path.write_text((json.dumps(first) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        score_file(data, path)
    path.write_text(json.dumps({**first, "benchmark_sha256": "other"}) + "\n")
    with pytest.raises(ValueError, match="different benchmark"):
        score_file(data, path)


def test_missing_or_invalid_reference_is_a_hard_error(tiny):
    data, row, ref, folder = tiny
    reference_path(folder, ref).write_bytes(b"modified pixels")
    with pytest.raises(ValueError, match="invalid reference"):
        evaluate(data, parse_args(arguments(folder, "--backend", "local")))


def test_bad_reply_retries_before_caching(tiny, monkeypatch):
    data, row, _, folder = tiny
    q = next(build_questions(data, row, folder / "input.png", folder))
    responses = iter(["{}", '{"score":3,"status":"scored","confidence":0.9}'])
    monkeypatch.setattr("knowgapbench.backends.time.sleep", lambda _: None)
    assert judge_call(lambda _: next(responses), q, 1)["score"] == 3
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        judge_call(lambda _: "invalid", q, 1)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ChatServer(parse_args(["evaluate", "--api-base", "https://api.example.org/v1"]))


def test_reference_restore_and_integrity(tiny, monkeypatch):
    data, _, ref, folder = tiny
    monkeypatch.setattr(Benchmark, "load", lambda *a: data)
    assert download_main(["--verify-only", "--output", str(folder)]) == 0
    path = reference_path(folder, ref)
    assert restore(path.read_bytes(), ref) == path.read_bytes()
    assert download(ref, folder, 3, verify_only=True) == "verified"
    path.write_bytes(b"changed")
    assert download_main(["--verify-only", "--output", str(folder)]) == 1
    with pytest.raises(ValueError, match="SHA-256"):
        restore(next(folder.glob("kgb*.png")).read_bytes(), ref)


def test_download_from_mirror_normalizes_bytes(tiny, monkeypatch):
    from io import BytesIO
    from PIL import Image
    import requests

    _, _, ref, folder = tiny
    path = reference_path(folder, ref)
    pixels = path.read_bytes()
    path.unlink()
    buf = BytesIO()
    Image.new("RGBA", (8, 6), "orange").save(buf, "PNG")

    def get(url, **kwargs):
        assert url == "https://example.org/images/" + path.name
        response = requests.Response()
        response.status_code = 200
        response._content = buf.getvalue()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests, "get", get)
    assert download(ref, folder, 3, mirror_base="https://example.org/images") == "downloaded"
    assert path.read_bytes() == pixels
