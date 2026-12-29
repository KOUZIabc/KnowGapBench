<div align="center">
  
# From Knowledge Gaps to Better Generation: Auditing and Completing World Knowledge in Text-to-Image Training Data

[![ICLR 2027 Accepted](https://img.shields.io/badge/ICLR%202027-Accepted-216e57)](#citation)
![Paper · Coming Soon](https://img.shields.io/badge/Paper-Coming%20Soon-5c6968)
[![Project Page](https://img.shields.io/badge/Project-Page-335caa)](https://kouziabc.github.io/KnowGapBench/)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-ffd21e)](https://huggingface.co/datasets/kouzi789/KnowGapBench)
[![Code License MIT](https://img.shields.io/badge/Code%20License-MIT-486581)](LICENSE)
[![Benchmark License](https://img.shields.io/badge/Benchmark%20License-See%20notice-765622)](benchmarks/LICENSE.md)

[Project Page](https://kouziabc.github.io/KnowGapBench/) · [Hugging Face Dataset](https://huggingface.co/datasets/kouzi789/KnowGapBench) · [GitHub Repository](https://github.com/KOUZIabc/KnowGapBench) · [Quickstart](#quickstart) · [Results](#selected-results) · [Citation](#citation)

</div>

**Accepted at ICLR 2027.**

<div align="center">
  <a href="https://kouziabc.github.io/KnowGapBench/#references"><img width="24%" alt="Indian paradise flycatcher with a blue eye-ring" src="docs/assets/examples/flycatcher-0.webp"> <img width="24%" alt="A different bird with a brown head and dark eye stripe" src="docs/assets/examples/flycatcher-3.webp"> <img width="24%" alt="Green Bank Observatory with a large radio telescope" src="docs/assets/examples/green-bank-0.webp"> <img width="24%" alt="A generic observatory with an enclosed dome" src="docs/assets/examples/green-bank-5.webp"></a>
</div>

*Which details give the concept away?* The first pair tests the identity of the Indian paradise flycatcher. The second tests Green Bank Observatory. In each pair, only the first generation preserves the identifying features. [Compare each pair with the audited reference](https://kouziabc.github.io/KnowGapBench/#references).

Can a generator draw the requested species of bird? Can it also put the bird on the correct side of a second object? **Knowledge** measures the first ability. **Atomic** measures the second. A plausible bird with the wrong identity can still satisfy a spatial relation. A missing bird cannot.

[**KnowGapBench**](benchmarks/knowgapbench/) tests **3,286 underrepresented concepts** in **3,698 prompts**. [**CommonConceptBench**](benchmarks/commonconceptbench/) provides **1,000 English prompts** covering **632 familiar concepts**. This release includes the English generation prompts, concept cards, individual evaluation requirements, reference audit decisions, and a shared evaluation package.

| Task | What changes in the prompt | KnowGapBench | CommonConceptBench |
| --- | --- | ---: | ---: |
| Concept Realization | Realize one target with minimal extra constraints | 973 | 300 |
| Contextual Integration | Depict the target in context | 976 | 350 |
| Structured Composition | Test coexistence, attribute binding, or a directed relation | 1,149 | 350 |
| Joint Concept Composition | Compose two target entities together | 600 | — |
| **Total** | | **3,698** | **1,000** |

KnowGapBench tests 2,086 individual targets across its first three tasks. Joint Concept Composition adds 600 disjoint pairs. CommonConceptBench allows multiple familiar targets in Contextual Integration and Structured Composition. It groups images by **463 primary concepts**.

## Quickstart

### 1. Install and inspect the plan

Use Python 3.10 or newer. Run commands from the repository root.

```bash
git clone https://github.com/KOUZIabc/KnowGapBench.git
cd KnowGapBench
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
knowgapbench evaluate --dry-run
knowgapbench evaluate --benchmark commonconceptbench --dry-run
```

The two plans contain 18,762 and 5,793 independent judge calls, respectively, including a visual quality diagnostic for each image. Dry runs render every question without reading image pixels, loading a model, or contacting a service. The examples below evaluate the first two prompts after installing the reference library.

### 2. Choose generated images

#### Generate your own images

Pass **only the `prompt` text** to the generator. Keep the concept cards, reference images, and evaluation questions private to the evaluator. The following example exports two generation inputs.

```bash
python - <<'PY'
import json
from itertools import islice
from pathlib import Path

name = "knowgapbench"
out = Path("images") / name
out.mkdir(parents=True, exist_ok=True)
with open(f"benchmarks/{name}/benchmark.jsonl", encoding="utf-8") as prompts:
    for line in islice(prompts, 2):
        row = json.loads(line)
        print(json.dumps({"prompt": row["prompt"], "output": str(out / (row["prompt_id"] + ".png"))}))
PY
```

Save each generated image under its exact `prompt_id`. Use one of `.png`, `.jpg`, `.jpeg`, or `.webp` per ID. Use separate image directories and judgment files for distinct generators or runs.

```text
images/
  knowgapbench/
    <prompt_id>.png
  commonconceptbench/
    <prompt_id>.png
references/
  knowgapbench/
  commonconceptbench/
outputs/
  knowgapbench/
    judgments.jsonl
```

The default evaluation requires every selected image. Use `--allow-missing-images` to exclude failed generations and report the number skipped. Select a single task with `--task "Structured Composition"` during evaluation. The evaluator applies `--limit` after task selection.

#### Evaluate published generations

[Hugging Face](https://huggingface.co/datasets/kouzi789/KnowGapBench) hosts **43,737 evaluated generations** across 15 archives. KnowGapBench includes **39,877 images from 11 models** (5 hosted and 6 open-weight). CommonConceptBench includes **3,860 images from 4 models**. Each model archive includes the PNG images and an English `manifest.jsonl` with prompt IDs, model, prompt text, task, relative paths, byte counts and SHA-256 hashes. We matched the records to English prompts by ID and exact text.

| Model slug | KnowGapBench images | CommonConceptBench images |
| --- | ---: | ---: |
| `gpt-image-2` | [3,596](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/gpt-image-2.tar) | [941](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/commonconceptbench/gpt-image-2.tar) |
| `gemini-3.1-flash` | [3,654](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/gemini-3.1-flash.tar) | [974](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/commonconceptbench/gemini-3.1-flash.tar) |
| `seedream-5.0` | [3,675](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/seedream-5.0.tar) | [989](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/commonconceptbench/seedream-5.0.tar) |
| `flux.2-pro` | [3,111](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/flux.2-pro.tar) | — |
| `qwen-image-2.0-pro` | [3,654](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/qwen-image-2.0-pro.tar) | — |
| `hunyuanimage-3.0-instruct` | [3,698](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/hunyuanimage-3.0-instruct.tar) | — |
| `boogu-image` | [3,698](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/boogu-image.tar) | — |
| `sensenova-u1.5` | [3,698](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/sensenova-u1.5.tar) | [956](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/commonconceptbench/sensenova-u1.5.tar) |
| `z-image` | [3,698](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/z-image.tar) | — |
| `qwen-image` | [3,698](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/qwen-image.tar) | — |
| `glm-image` | [3,697](https://huggingface.co/datasets/kouzi789/KnowGapBench/blob/main/generations/knowgapbench/glm-image.tar) | — |

Each image count links to its archive on Hugging Face. A dash means that no evaluated archive is available here. [Check archive sizes and hashes](knowgapbench/generations.manifest.json) and allow twice the selected archive size during installation. Choose a model slug from the table. Each command below installs one run.

```bash
python scripts/download_generations.py --model gpt-image-2
python scripts/download_generations.py --model boogu-image
python scripts/download_generations.py --model sensenova-u1.5
python scripts/download_generations.py --benchmark commonconceptbench --model sensenova-u1.5
```

The installer verifies the archive and each image before creating `images/<benchmark>/<model>/`. The last command installs the 956 available SenseNova-U1.5 outputs for the 1,000 English CommonConceptBench prompts. Rerun interrupted transfers to resume, or pass `--archive-dir` to keep or reuse an archive for that benchmark.

After installing the references in step 3 and starting the local judge in step 4, evaluate the published run. Some prompts have no evaluated output. Use `--allow-missing-images` to score the available subset and report coverage.

```bash
knowgapbench evaluate --backend local --local-url http://127.0.0.1:8000/v1 \
  --benchmark knowgapbench --images images/knowgapbench/gpt-image-2 \
  --allow-missing-images --output outputs/knowgapbench/gpt-image-2/judgments.jsonl
```

### 3. Install the reference images

```bash
python scripts/download_references.py --source hf
```

This command installs both libraries under `references/knowgapbench/` and `references/commonconceptbench/`. The default source is [Hugging Face](https://huggingface.co/datasets/kouzi789/KnowGapBench/tree/main/references). Use `--source github` to fetch the same five parts from the [v1.0.0 release](https://github.com/KOUZIabc/KnowGapBench/releases/tag/v1.0.0). Allow 16 GB of free space during installation. The installer prints progress, resumes interrupted transfers on rerun and removes its temporary parts after success.

The two indexes cover 3,918 concepts. KnowGapBench uses 3,262 distinct images (6.05 GB) for 3,286 concepts. CommonConceptBench uses 632 images (1.41 GB). The repository includes the indexes and 25 small reference previews for the project page. Evaluation requires the full, byte-verified images.

The installer checks the parts and reassembled stream against the [release manifest](knowgapbench/knowgapbench-references-v1.0.0.manifest.json). It writes only indexed files, named by SHA-256, and checks each image against its benchmark index. A second run reuses verified files. To verify both libraries offline, run the following command.

```bash
python scripts/download_references.py --verify-only
```

- Set `--output-dir` to change the parent directory. Point `knowgapbench evaluate --references` to the corresponding benchmark subdirectory.
- Use `--parts-dir` to keep the parts or reuse manually downloaded parts. A complete, verified set works offline.
- To install only a subset, add `--benchmark knowgapbench --limit 2`. Archive mode still downloads the full set of parts. A task or limit without a benchmark selects KnowGapBench.
- For individual source downloads, use the fallback below. Public files may change or disappear. Only exact matches are accepted. An authorized mirror can also be supplied with `--mirror-base` in place of `--from-source-urls`, with files named `<sha256>.png` or `<sha256>.jpg` according to the index.

```bash
python scripts/download_references.py --from-source-urls --benchmark knowgapbench --limit 2
```

### 4. Choose one evaluation backend

The paper uses **Qwen3.8-27B** with the frozen English `en_v3` image judgments. Use the model name exposed by your service or the path to a compatible local checkpoint. Report any change of judge alongside your scores.

#### API

Set `VLM_API_BASE` to the provider's OpenAI-compatible base URL ending in `/v1`. Put the credential in `OPENAI_API_KEY` or name another environment variable with `--api-key-env`. The service receives the generated images and, for Knowledge, verified reference pixels. Check that your data usage terms permit this.

```bash
knowgapbench evaluate --backend api --benchmark knowgapbench \
  --api-base "$VLM_API_BASE" --api-key-env OPENAI_API_KEY \
  --model Qwen/Qwen3.8-27B --concurrency 4 --max-retries 3 --timeout 180 \
  --images images/knowgapbench --references references/knowgapbench \
  --output outputs/knowgapbench/judgments.jsonl --limit 2
```

#### Local server

Use an existing multimodal chat completions endpoint, including vLLM, SGLang, LMDeploy, or Ollama with OpenAI compatibility. To start a server, install your chosen runtime in its serving environment and run **one** of the following commands.

```bash
bash scripts/serve_local_judge.sh vllm Qwen/Qwen3.8-27B 2
# Alternatively, for an SGLang installation
bash scripts/serve_local_judge.sh sglang Qwen/Qwen3.8-27B 2
```

In another terminal, run the evaluator. Local mode sends no cloud credential by default. Set `--api-key-env` explicitly for a protected local service.

```bash
knowgapbench evaluate --backend local --local-engine server \
  --local-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-27B \
  --benchmark knowgapbench --limit 2
```

#### Direct offline inference

Provision dependencies and a complete model snapshot before going offline. Each of the following examples runs without an HTTP server. Use a runtime version that supports your checkpoint and GPU. Change the parallel size to match your hardware.

```bash
python -m pip install -e '.[vllm]'
knowgapbench evaluate --backend local --local-engine vllm \
  --model-path models/Qwen3.8-27B --tensor-parallel-size 2 --limit 2
```

```bash
python -m pip install -e '.[transformers]'
knowgapbench evaluate --backend local --local-engine transformers \
  --model-path models/Qwen3.8-27B --tensor-parallel-size 1 --limit 2
```

For Transformers, sizes above one launch a local `torchrun` group and require a model with a [native tensor parallel plan](https://huggingface.co/docs/transformers/en/perf_infer_gpu_multi). HTTP concurrency applies only to server calls.

#### Configuration and resuming

Both commands accept a flat JSON or YAML file through `--config`. Keys correspond to option names with underscores. Explicit flags override the file. [API YAML](configs/api.yaml) uses an example base URL. [Local JSON](configs/local.json) targets the loopback server.

```bash
knowgapbench evaluate --config configs/local.json --benchmark commonconceptbench --dry-run
```

Each completed conversation is flushed to a JSONL cache. Resume with the same command. Reusing a cache with a different benchmark, prompt template, judge configuration, or image is rejected. Use a fresh `--output` for a different run. For a full evaluation, generate all images and remove `--limit 2` from the evaluator.

#### Optional HPSv3

Install the HPSv3 inference package and its model weights separately. Add `--with-hpsv3` to `evaluate` and, when needed, supply `--hps-config` and `--hps-checkpoint`. The hook calls `HPSv3RewardInferencer.reward` on the prompt and generated image. It reports the first reward component on its native scale. The quality diagnostic is a separate VLM judgment.

### 5. Aggregate scores

```bash
knowgapbench score --benchmark knowgapbench \
  --input outputs/knowgapbench/judgments.jsonl \
  --output outputs/knowgapbench/summary.json \
  --samples-output outputs/knowgapbench/samples.jsonl
```

The summary covers all complete images in the supplied cache, including any previously resumed subset. Check `images`, `benchmark_size`, and each metric's unit count before comparing runs. The sample file exposes individual raw and gated scores.

## Evaluation protocol

Each call receives a single requirement in its own conversation. Only Knowledge receives reference pixels. The released `en_v2` audit decisions require `matched` or `partial` status, confidence of at least 0.70, main-subject confirmation, and a compatible Parent for entities.

1. **Normalize.** Divide each 0–4 judgment by four. Object Presence, Attribute Binding, Relation, and explicit count judgments accept only 0 or 4.
2. **Gate.** Each score is the minimum of its raw value and all gated prerequisites. Entity Knowledge depends on Parent. Each attribute or directed relation depends on the presence of its participants, using Parent for targets and Object Presence for auxiliaries. An unavailable prerequisite propagates to its dependents. Observed and gated zeros remain in the averages.
3. **Score each image.** Parent takes the minimum available target Parent. Joint Concept Composition averages both gated Knowledge ratings and needs both to be available. CommonConceptBench takes the minimum available target Knowledge rating. Atomic averages applicable gated compositional claims. Unavailable measurements, including `not_judgeable`, are excluded. Style measures the global condition.
4. **Pool.** Within each task, average images for the same concept or concept pair. Give each available unit equal weight and multiply by 100. **Overall** repeats this calculation on all unrounded Knowledge records pooled across tasks. It uses up to 2,686 KnowGapBench units or 463 CommonConceptBench primary concepts. The latter contribute 300, 326, and 275 units in Concept Realization, Contextual Integration, and Structured Composition, respectively.

Composition component scores pool Structured Composition and Joint Concept Composition records. The ten Knowledge families cover individual KnowGapBench targets. The pair task is reported separately. HPSv3 retains its native scale and has no effect on Overall.

## Data schema

Each benchmark directory contains three UTF-8 JSONL files. Join records using `concept_id`. Identifiers are opaque strings. Preserve them even when a Wikidata identifier is unavailable.

| File | Contents |
| --- | --- |
| `benchmark.jsonl` | `prompt_id`, `task`, English `prompt`, ordered `target_concept_ids`, `primary_concept_id`, `evaluation_family`, and `atomic_claims` |
| `concepts.jsonl` | `concept_id`, nullable `wikidata_qid`, `canonical_name`, aliases, role, parent and fine categories, hierarchy labels, evaluation family, definition, visible anchors, confusable concepts, and English one-hop facts |
| `reference_index.jsonl` | Concept identity, `source_url`, `sha256`, `bytes`, image dimensions and format, plus the frozen `audit` and its usable visual evidence |

Roles are Entity, Work, Activity, Scene, and Style. The exported hierarchy records named paths available at target selection. Recreating the overlapping hierarchy plots in Appendix D requires the full graph. The ten evaluation families govern the semantic breakdown. Empty card fields preserve missing source annotations. Audited visual evidence lives in the reference index. Forty-three KnowGapBench concepts have no supplied Wikidata QID.

Each claim has a unique `claim_id` within its prompt, a category, a question, a criterion, and prerequisite IDs in `dependencies`. A zero-based `target_index` links identity and Parent checks to the ordered targets. Directed relations preserve both participant order and wording. Joint Concept Composition has no primary concept.

## Selected results

The [visual score explorer](https://kouziabc.github.io/KnowGapBench/#leaderboard) and the tables below cover **11 of the 13 models evaluated in the paper**. Both tables follow the Overall Knowledge ranking, with 5 hosted models followed by 6 open-weight models. HunyuanImage-3.0 denotes the Instruct variant. Higher scores are better. Values are rounded for display.

### Knowledge

| Model | Concept Realization | Contextual Integration | Structured Composition | Joint Concept Composition | **Overall** |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-Image-2 | **61.9** | **59.6** | **50.7** | **44.5** | **53.9** |
| Gemini 3.1 Flash | 57.5 | 53.7 | 42.4 | 42.2 | 49.6 |
| Seedream 5.0 | 46.5 | 41.4 | 32.1 | 32.9 | 38.8 |
| FLUX.2 Pro | 42.7 | 35.7 | 27.8 | 29.6 | 35.1 |
| Qwen-Image-2.0-Pro | 40.6 | 35.2 | 26.5 | 28.0 | 33.9 |
| HunyuanImage-3.0 | 34.9 | 29.7 | 24.0 | 22.4 | 28.1 |
| Boogu-Image | 29.8 | 24.8 | 19.0 | 19.0 | 24.3 |
| SenseNova-U1.5 | 27.8 | 23.6 | 17.9 | 17.3 | 22.8 |
| Z-Image | 26.8 | 24.6 | 19.0 | 14.0 | 21.6 |
| Qwen-Image | 27.5 | 24.0 | 17.7 | 16.1 | 21.5 |
| GLM-Image | 20.9 | 15.5 | 12.8 | 11.2 | 15.3 |

On the same 453 entity prompts in Concept Realization, GPT-Image-2 scores 89.8 for Parent and 56.6 for Knowledge. The 33.2-point gap measures the difference between recognizing a broad category and depicting a specific identity. Its Knowledge score across all roles in this task is 61.9.

### Composition, style and preference

The two Atomic columns measure compliance with compositional requirements. HPSv3 uses its native scale.

| Model | Structured Composition (Atomic) | Joint Concept Composition (Atomic) | Style | HPSv3 |
| --- | ---: | ---: | ---: | ---: |
| GPT-Image-2 | **63.0** | **66.5** | **80.8** | 11.9090 |
| Gemini 3.1 Flash | 50.5 | 58.1 | 76.3 | **12.8017** |
| Seedream 5.0 | 52.3 | 62.1 | 71.6 | 10.6754 |
| FLUX.2 Pro | 46.2 | 58.0 | 69.6 | 10.8213 |
| Qwen-Image-2.0-Pro | 47.1 | 55.4 | 68.2 | 11.1057 |
| HunyuanImage-3.0 | 41.1 | 48.1 | 65.3 | 10.6191 |
| Boogu-Image | 39.2 | 43.4 | 74.3 | 11.1790 |
| SenseNova-U1.5 | 37.6 | 45.6 | 68.3 | 10.8016 |
| Z-Image | 35.0 | 38.1 | 69.5 | 10.2169 |
| Qwen-Image | 38.9 | 41.8 | 63.7 | 10.4342 |
| GLM-Image | 26.4 | 27.2 | 50.9 | 12.3503 |

## Verification

```bash
python -m pip install -e '.[test]'
pytest -q
python scripts/verify_release.py
```

The offline audit checks the release text, project page assets, dataset and template checksums, task counts, concept inventories, reference eligibility, dependency graphs, spatial relations, and rendered question counts. It also lists file sizes. Run it in a clean checkout before adding images or local results.

## Data usage and licensing

The evaluation code is available under the [MIT License](LICENSE). Review the [benchmark data notice](benchmarks/LICENSE.md) before downloading, sharing, or redistributing material. Reference images and project page previews remain subject to their respective source terms. Check the applicable model and provider terms before reusing generated outputs. The fonts in the project page include their own licenses. For a correction or removal request, open a [repository issue](https://github.com/KOUZIabc/KnowGapBench/issues) with the relevant prompt or concept ID.

## Citation

BibTeX citation will be added upon official paper release (Coming Soon).
