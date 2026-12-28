from io import BytesIO
from hashlib import sha256

from PIL import Image
import pytest

from knowgapbench.data import Benchmark, reference_path


@pytest.fixture(scope="session")
def knowledge():
    return Benchmark.load("knowgapbench")


@pytest.fixture(scope="session")
def common():
    return Benchmark.load("commonconceptbench")


def png(color):
    data = BytesIO()
    Image.new("RGB", (8, 6), color).save(data, "PNG")
    return data.getvalue()


@pytest.fixture
def tiny(knowledge, tmp_path):
    """Exercise the evaluator using two synthetic solid colors and one release record."""
    prompt = next(iter(knowledge.prompts.values()))
    pid = prompt["prompt_id"]
    cid, = prompt["target_concept_ids"]
    image = png("navy")
    reference = png("orange")
    ref = {**knowledge.references[cid], "bytes": len(reference), "format": "PNG",
           "sha256": sha256(reference).hexdigest(), "width": 8, "height": 6}
    data = Benchmark("knowgapbench", {pid: prompt}, {cid: knowledge.concepts[cid]},
                     {cid: ref}, "fixture")
    (tmp_path / f"{pid}.png").write_bytes(image)
    reference_path(tmp_path, ref).write_bytes(reference)
    return data, prompt, ref, tmp_path
