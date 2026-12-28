"""OpenAI-compatible chat, local Qwen inference and optional HPSv3."""

from __future__ import annotations

import base64
from functools import lru_cache
import io
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

from PIL import Image
import requests

from .data import HPS
from .judge import Question, parse_reply
from .scoring import raw_score


@lru_cache(maxsize=16)
def _encoded_image(path: str, max_pixels: int, modified: int) -> str:
    with Image.open(path) as image:
        if image.width * image.height > max_pixels:
            scale = math.sqrt(max_pixels / (image.width * image.height))
            resampling = getattr(Image, "Resampling", Image)
            image.thumbnail(tuple(max(1, int(x * scale)) for x in image.size), resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            content, mime = buffer.getvalue(), "image/png"
        else:
            content, mime = Path(path).read_bytes(), Image.MIME[image.format]
    return f"data:{mime};base64," + base64.b64encode(content).decode("ascii")


def api_messages(question: Question) -> list[dict]:
    messages = question.messages()
    parts = messages[1]["content"]
    for i, part in enumerate(parts):
        if part["type"] == "image":
            path = Path(part["image"])
            url = _encoded_image(str(path), part["max_pixels"], path.stat().st_mtime_ns)
            parts[i] = {"type": "image_url", "image_url": {"url": url}}
    return messages


class ChatServer:
    def __init__(self, args):
        api = args.backend == "api"
        base = args.api_base if api else args.local_url
        parts = urlsplit(base)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
                or parts.query or parts.fragment):
            raise ValueError("Provide a base URL without credentials, query parameters or fragments")
        self.endpoint = base.rstrip("/") + "/chat/completions"
        self.model = args.model
        self.timeout = args.timeout
        self.headers = {}
        # Never forward a cloud credential to a local endpoint by default.
        key_env = args.api_key_env or ("OPENAI_API_KEY" if api else None)
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise ValueError(f"Set the {key_env} environment variable")
            self.headers["Authorization"] = f"Bearer {key}"

    def __call__(self, question: Question) -> str:
        payload = {"model": self.model, "messages": api_messages(question),
                   "temperature": 0, "max_tokens": 768}
        with requests.post(self.endpoint, headers=self.headers, json=payload,
                           timeout=self.timeout, allow_redirects=False) as response:
            if response.status_code != 200:
                if response.status_code in (408, 429) or response.status_code >= 500:
                    raise requests.HTTPError(f"Transient status {response.status_code}")
                raise RuntimeError(f"Judge endpoint returned HTTP {response.status_code}")
            try:
                content = response.json()["choices"][0]["message"]["content"]
            except (IndexError, KeyError, TypeError) as exc:
                raise ValueError("Expected a chat completion response") from exc
            if not isinstance(content, str):
                raise ValueError("The judge response must be text")
            return content


class OfflineJudge:
    """Use the same chat template and Qwen image budgets for both offline engines."""

    def __init__(self, args):
        if not args.model_path or not (args.model_path / "config.json").is_file():
            raise ValueError("Provide a local snapshot containing config.json via --model-path")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.engine = args.local_engine
        self.tp = args.tensor_parallel_size
        self.distributed = False
        model = str(args.model_path.resolve())
        try:
            from qwen_vl_utils import process_vision_info
            from transformers import AutoProcessor

            self.vision = process_vision_info
            self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
            if self.engine == "vllm":
                from vllm import LLM, SamplingParams

                self.runner = LLM(model=model, tensor_parallel_size=self.tp,
                                  limit_mm_per_prompt={"image": 2})
                self.sampling = SamplingParams(temperature=0.0, max_tokens=768)
            else:
                self._load_transformers(model)
        except ImportError as exc:
            raise RuntimeError(f"Install the {self.engine} extra for direct inference") from exc

    def _load_transformers(self, model: str):
        import torch
        from transformers import AutoModelForImageTextToText

        self.torch = torch
        options = {"local_files_only": True, "dtype": "auto"}
        if self.tp > 1:
            if int(os.environ.get("WORLD_SIZE", "1")) != self.tp:
                raise ValueError("Run one torchrun process per tensor parallel rank")
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(backend="nccl")
            self.distributed = True
            options["tp_plan"] = "auto"
        self.runner = AutoModelForImageTextToText.from_pretrained(model, **options).eval()
        if not self.distributed:
            self.runner.to("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, question: Question) -> str:
        messages = question.messages()
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        images, _ = self.vision(
            messages, image_patch_size=getattr(self.processor.image_processor, "patch_size", 14)
        )
        if self.engine == "vllm":
            request = {"prompt": prompt, "multi_modal_data": {"image": images}}
            results = self.runner.generate([request], self.sampling, use_tqdm=False)
            return results[0].outputs[0].text
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt")
        inputs = inputs.to(self.runner.device)
        with self.torch.inference_mode():
            output = self.runner.generate(**inputs, max_new_tokens=768, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]

    def close(self):
        if self.distributed:
            self.torch.distributed.destroy_process_group()


def judge_call(backend, question: Question, retries: int) -> dict:
    """Retry transport and output errors. A failed call never becomes a zero."""
    for attempt in range(retries + 1):
        try:
            return parse_reply(backend(question), question.category)
        except (requests.RequestException, ValueError) as exc:
            if attempt == retries:
                reason = type(exc).__name__ if isinstance(exc, requests.RequestException) else str(exc)
                raise RuntimeError(
                    f"{question.prompt_id} / {question.claim_id} failed after {attempt + 1} attempts"
                    f" ({reason})"
                ) from None
            time.sleep(min(2 ** attempt, 15))


class Preference:
    def __init__(self, args):
        try:
            from hpsv3 import HPSv3RewardInferencer
        except ImportError as exc:
            raise RuntimeError("Install the HPSv3 package and its model dependencies separately") from exc
        options = {"device": "cuda"}
        if args.hps_config:
            options["config_path"] = str(args.hps_config)
        if args.hps_checkpoint:
            options["checkpoint_path"] = str(args.hps_checkpoint)
        self.model = HPSv3RewardInferencer(**options)

    def __call__(self, prompt: str, image: Path) -> dict:
        reward = self.model.reward(prompts=[prompt], image_paths=[str(image)])[0]
        score = reward.detach().float().cpu().reshape(-1).tolist()[0]
        row = {"status": "scored", "score": float(score)}
        raw_score(row, HPS)
        return row
