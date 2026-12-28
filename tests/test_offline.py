from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from knowgapbench.backends import OfflineJudge, Preference
from knowgapbench.cli import parse_args
from knowgapbench.judge import build_questions


@pytest.fixture
def processor(monkeypatch):
    class Batch(dict):
        def to(self, device):
            return self

    class Processor:
        image_processor = SimpleNamespace(patch_size=14)

        @classmethod
        def from_pretrained(cls, path, local_files_only):
            assert local_files_only
            return cls()

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return messages[-1]["content"][-1]["text"]

        def __call__(self, text, images, return_tensors):
            assert len(images) == 2 and return_tensors == "pt"
            return Batch(input_ids=SimpleNamespace(shape=(1, 3)))

        def batch_decode(self, tokens, **kwargs):
            return ["answer"]

    def process(messages, image_patch_size):
        assert image_patch_size == 14
        return [p["image"] for p in messages[1]["content"] if p["type"] == "image"], None

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", SimpleNamespace(process_vision_info=process))
    module = SimpleNamespace(AutoProcessor=Processor)
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module


def setup(tiny, engine, size):
    data, prompt, _, folder = tiny
    (folder / "config.json").write_text("{}")
    args = parse_args(["evaluate", "--backend", "local", "--local-engine", engine,
                       "--model-path", str(folder), "--tensor-parallel-size", str(size)])
    image = folder / f"{prompt['prompt_id']}.png"
    question = next(q for q in build_questions(data, prompt, image, folder) if q.category == "knowledge")
    return OfflineJudge(args), question


def test_vllm_adapter(processor, tiny, monkeypatch):
    class Runner:
        def __init__(self, model, tensor_parallel_size, limit_mm_per_prompt):
            assert tensor_parallel_size == 2
            assert limit_mm_per_prompt["image"] == 2

        def generate(self, requests, sampling, use_tqdm):
            assert sampling.temperature == 0
            assert len(requests[0]["multi_modal_data"]["image"]) == 2
            return [SimpleNamespace(outputs=[SimpleNamespace(text="answer")])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Runner, SamplingParams=SimpleNamespace))
    runner, question = setup(tiny, "vllm", 2)
    assert runner(question) == "answer"


@pytest.mark.parametrize("size", [1, 2])
def test_transformers_adapter(processor, tiny, monkeypatch, size):
    class Output:
        def __getitem__(self, key):
            assert key[1].start == 3
            return [42]

    class Model:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert kwargs["local_files_only"]
            assert kwargs.get("tp_plan") == ("auto" if size == 2 else None)
            return cls()

        def eval(self):
            return self

        def to(self, device):
            assert device == "cpu"

        def generate(self, **kwargs):
            assert not kwargs["do_sample"]
            return Output()

    processor.AutoModelForImageTextToText = Model
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, set_device=lambda x: None),
        distributed=SimpleNamespace(is_initialized=lambda: True, destroy_process_group=lambda: None),
        inference_mode=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("WORLD_SIZE", str(size))
    monkeypatch.setenv("LOCAL_RANK", "0")
    runner, question = setup(tiny, "transformers", size)
    assert runner(question) == "answer"
    runner.close()


def test_optional_preference_retains_native_score(tiny, monkeypatch):
    class Reward:
        def __init__(self, device):
            assert device == "cuda"

        def reward(self, *, prompts, image_paths):
            assert len(prompts) == len(image_paths) == 1
            return [self]

        def detach(self):
            return self

        float = cpu = detach

        def reshape(self, n):
            return self

        def tolist(self):
            return [12.75, 0.1]

    monkeypatch.setitem(sys.modules, "hpsv3", SimpleNamespace(HPSv3RewardInferencer=Reward))
    _, prompt, _, folder = tiny
    args = parse_args(["evaluate", "--backend", "local", "--with-hpsv3"])
    assert Preference(args)(prompt["prompt"], folder / "img.png")["score"] == 12.75
