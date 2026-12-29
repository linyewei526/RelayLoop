# RelayLoop: Relaying the Loop Across GPUs for Speculative Decoding of Looped Transformers

[Project page](https://relayloop.github.io/) · [Installation](#installation) · [Usage](#usage) · [Citation](#citation)

RelayLoop splits a looped transformer's recurrent computation across two GPUs. While one GPU finishes verifying a block, the other drafts the next block and starts verifying it. The GPUs can exchange roles as soon as the next block is ready. RelayLoop uses existing DFlash2 weights and requires no additional training.

Across four configurations of VarLoop and Dory, RelayLoop achieves **3.61–4.80×** the decode throughput of autoregressive decoding (AR) and **1.41–1.50×** that of DFlash2 with one request. With 2–16 concurrent requests, it reaches **3.00–4.52×** AR and **1.04–1.39×** DFlash2 with two data-parallel replicas of each baseline.

### VarLoop · Loop 3 · Early 1

<details open>
<summary><strong>C = 1</strong> · 263.25 decode tok/s · <strong>3.61×</strong></summary>

![VarLoop · Loop 3 · Early 1, C = 1. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-3-1-c1.png)

</details>

<details>
<summary><strong>C = 2</strong> · 436.01 decode tok/s · <strong>3.00×</strong></summary>

![VarLoop · Loop 3 · Early 1, C = 2. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-3-1-c2.png)

</details>

<details>
<summary><strong>C = 4</strong> · 707.09 decode tok/s · <strong>3.13×</strong></summary>

![VarLoop · Loop 3 · Early 1, C = 4. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-3-1-c4.png)

</details>

<details>
<summary><strong>C = 8</strong> · 1,116.82 decode tok/s · <strong>3.10×</strong></summary>

![VarLoop · Loop 3 · Early 1, C = 8. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-3-1-c8.png)

</details>

<details>
<summary><strong>C = 16</strong> · 1,648.23 decode tok/s · <strong>3.04×</strong></summary>

![VarLoop · Loop 3 · Early 1, C = 16. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-3-1-c16.png)

</details>

### VarLoop · Loop 5 · Early 2

<details>
<summary><strong>C = 1</strong> · 189.65 decode tok/s · <strong>3.99×</strong></summary>

![VarLoop · Loop 5 · Early 2, C = 1. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-5-2-c1.png)

</details>

<details>
<summary><strong>C = 2</strong> · 321.25 decode tok/s · <strong>3.38×</strong></summary>

![VarLoop · Loop 5 · Early 2, C = 2. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-5-2-c2.png)

</details>

<details>
<summary><strong>C = 4</strong> · 522.14 decode tok/s · <strong>3.55×</strong></summary>

![VarLoop · Loop 5 · Early 2, C = 4. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-5-2-c4.png)

</details>

<details>
<summary><strong>C = 8</strong> · 829.97 decode tok/s · <strong>3.52×</strong></summary>

![VarLoop · Loop 5 · Early 2, C = 8. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-5-2-c8.png)

</details>

<details>
<summary><strong>C = 16</strong> · 1,253.58 decode tok/s · <strong>3.51×</strong></summary>

![VarLoop · Loop 5 · Early 2, C = 16. Full-concurrency decode speedup over AR across six benchmarks.](assets/varloop-5-2-c16.png)

</details>

### Dory 1.0-4B · Loop 4 · Early 1

<details>
<summary><strong>C = 1</strong> · 248.44 decode tok/s · <strong>4.80×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 1, C = 1. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-1-c1.png)

</details>

<details>
<summary><strong>C = 2</strong> · 459.06 decode tok/s · <strong>4.43×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 1, C = 2. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-1-c2.png)

</details>

<details>
<summary><strong>C = 4</strong> · 828.04 decode tok/s · <strong>4.16×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 1, C = 4. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-1-c4.png)

</details>

<details>
<summary><strong>C = 8</strong> · 1,512.88 decode tok/s · <strong>3.92×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 1, C = 8. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-1-c8.png)

</details>

<details>
<summary><strong>C = 16</strong> · 2,324.72 decode tok/s · <strong>3.37×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 1, C = 16. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-1-c16.png)

</details>

### Dory 1.0-4B · Loop 4 · Early 2

<details>
<summary><strong>C = 1</strong> · 245.81 decode tok/s · <strong>4.75×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 2, C = 1. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-2-c1.png)

</details>

<details>
<summary><strong>C = 2</strong> · 467.31 decode tok/s · <strong>4.52×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 2, C = 2. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-2-c2.png)

</details>

<details>
<summary><strong>C = 4</strong> · 849.95 decode tok/s · <strong>4.27×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 2, C = 4. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-2-c4.png)

</details>

<details>
<summary><strong>C = 8</strong> · 1,512.19 decode tok/s · <strong>3.92×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 2, C = 8. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-2-c8.png)

</details>

<details>
<summary><strong>C = 16</strong> · 2,305.33 decode tok/s · <strong>3.34×</strong></summary>

![Dory 1.0-4B · Loop 4 · Early 2, C = 16. Full-concurrency decode speedup over AR across six benchmarks.](assets/dory-4-2-c16.png)

</details>

The charts show full-concurrency decode throughput on A100 and A800 GPUs. We average throughput and per-benchmark speedups equally over six benchmarks. Each speedup uses the AR measurement from the same evaluation. LoopSpec and 2DSD retain their earlier measurements with the standalone tree runners. AR, DFlash2, SSD and RelayLoop use the vLLM V1 execution backend.

## Installation

Use Linux x86-64 with Python 3.11, an NVIDIA driver compatible with the installed PyTorch build, and a C/C++ compiler. The two-GPU runs use peer-to-peer GPU transfers. We tested on 80 GB A100 and A800 GPUs with NVLink. Smaller GPUs may run out of memory at high concurrency.

```bash
git clone https://github.com/linyewei526/RelayLoop.git
cd RelayLoop
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

### Model and data paths

Choose one configuration per run. The two numbers specify the total number of loops and the early verification depth. Without `--config`, the runner uses `varloop-3-1`.

| Configuration | Target model | Draft model |
| --- | --- | --- |
| `varloop-3-1`, `varloop-5-2` | [TML-d24-VarLoop](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | [VarLoop DFlash2](https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter) |
| `dory-4-1`, `dory-4-2` | [NVIDIA Dory 1.0-4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | [Dory DFlash2](https://huggingface.co/minseo25/2dsd-dory1.0-4b-dflash2-drafter) |

Download complete local snapshots including the tokenizer, chat template, generation config and learned mask. We use blocks of eight positions (an anchor and seven proposals), including with Dory's 16-position checkpoint. AR and LoopSpec can omit `--draft-path`. LoopSpec uses its own early predictions and depends only on the total loop count. More models are coming soon.

Point `--dataset-path` at a directory with the following relative paths. Only the selected datasets need to exist. The runner reads all files matching each pattern in sorted order.

| Benchmark | Flag value | Relative path | Prompts |
| --- | --- | --- | ---: |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | `gsm8k` | `gsm8k/main/test-*.parquet` | 1,319 |
| [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | `math500` | `MATH-500/test.jsonl` | 500 |
| [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025) | `aime25` | `aime_2025/data/train-*.parquet` | 30 |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | `humaneval` | `openai_humaneval/openai_humaneval/test-*.parquet` | 164 |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | `mbpp` | `mbpp/full/test-*.parquet` | 500 |
| [MT-Bench](https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts) | `mt-bench` | `mt_bench_prompts/data/train-*.parquet` | 80 |

For AIME 2025 the reader expects one `problem` string per row. MT-Bench uses the first turn. The benchmark measures inference throughput using greedy decoding with a maximum of 1,024 new tokens per request and early stopping at EOS. Greedy outputs can differ across batch shapes and GPU configurations. Use `--save-tokens` to inspect sequences separately.

## Usage

Set these three variables to your local directories. All examples use the root-level `eval.sh` entry point.

```bash
TARGET=/path/to/TML-d24-varloop-research
DRAFT=/path/to/2dsd-inkling-2-mini-varloop-dflash2-drafter
DATA=/path/to/datasets
paths=(--model-path "$TARGET" --draft-path "$DRAFT" --dataset-path "$DATA")
```

| Method | One GPU | Two GPUs |
| --- | --- | --- |
| AR | `ar` | `ar-dp2` |
| LoopSpec | `loopspec` | `loopspec-dp2` |
| DFlash2 | `dflash2` | `dflash2-dp2` |
| 2DSD | `2dsd` | `2dsd-dp2` |
| SSD | — | `ssd` |
| RelayLoop | — | `relayloop` |

`--gpus` takes physical indices from `nvidia-smi`. Single-GPU methods use the first index. Concurrency is the **total** number of active requests. At C = 8, a DP2 method runs four requests on each GPU. SSD and RelayLoop cooperate on the same request pool and also support C = 1. RelayLoop always uses asynchronous scheduling, conditional switching and adaptive pruning.

### One experiment

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --methods relayloop --concurrency 8 --benchmarks gsm8k
```

For five VarLoop passes, add `--config varloop-5-2`. To run Dory with early verification after Loop 2, select the matching snapshots.

```bash
bash eval.sh --config dory-4-2 --gpus 0,1 \
  --model-path /path/to/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --draft-path /path/to/2dsd-dory1.0-4b-dflash2-drafter \
  --dataset-path "$DATA" --methods relayloop --concurrency 8 --benchmarks gsm8k
```

For a short run, append `--sample-limit 16 --max-new-tokens 64`. This uses the first 16 prompts of each selected benchmark. Use `--plan-only` to inspect the requested combinations without loading the models.

### Selected methods, concurrency levels and benchmarks

Each selection is a comma-separated list. Omitting an option runs all valid values along that axis. For example, the second command sweeps all five concurrency levels.

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ar-dp2,loopspec-dp2,dflash2-dp2,relayloop --concurrency 2,4,8,16 --benchmarks gsm8k,math500
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ssd,relayloop --benchmarks humaneval,mbpp
```

To reproduce the plotted method selection for one configuration, use single-GPU baselines at C = 1 and DP2 at higher concurrency.

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ar,loopspec,dflash2,2dsd,ssd,relayloop --concurrency 1
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ar-dp2,loopspec-dp2,dflash2-dp2,2dsd-dp2,ssd,relayloop --concurrency 2,4,8,16
```

### Throughput metrics

One run measures both rates. The terminal, worker logs and `report.md` show both. Model loading and warm-up are excluded.

- **Total tok/s** counts all generated tokens, including the first token of each request, over elapsed time from the first prefill through the last completion. This includes refills.
- **Full-concurrency decode tok/s** counts committed decode tokens over time spent decoding with all C request slots occupied. This excludes prefill, the first token, refill time and the underfilled tail. A request rebuilding a draft still occupies its slot. DP2 counts tokens from both GPUs over their shared wall-clock interval.

A dash means a result is pending. `N/A` means no full-concurrency interval was measured, for example when fewer than C prompts were provided. Use a new output directory for runs started with a different backend or release.

### Full sweep and resume

The default sweep covers all six benchmarks and C = 1, 2, 4, 8, 16. It skips DP2 at C = 1, for **276 valid combinations per configuration**. Each completed combination updates both throughput tables in `report.md`. If interrupted, resume from the run directory to skip completed combinations. An unfinished combination starts again at its first prompt.

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --output-dir runs/full
# After an interruption
bash eval.sh "${paths[@]}" --gpus 0,1 --resume runs/full
```

Without `--output-dir`, the runner creates a timestamped directory under `runs/`. Resume uses the saved selections and tokenized inputs. Keep the same GPU order, model files and input paths. Use a fresh run directory after changing weights or code. Add `--save-tokens` to save generated token IDs for inspection. Benchmark inputs and optional outputs stay in the run directory.

The first run compiles kernels and captures CUDA Graphs automatically. Runs with the same configuration and capacity reuse one engine across benchmarks. The compiler cache persists under `~/.cache/relayloop` by default and can grow to several GB. Set `--cache-dir /path/to/cache` to use another disk. New processes capture their own CUDA Graphs. Removing the cache between runs only requires a new compilation.

### Optional vLLM backend

The [standalone patch](patches/README.md) adds a dedicated offline RelayLoop backend to vLLM 0.30.0. The evaluation commands above already include this backend and work with the unmodified vLLM package.

## Citation

```bibtex
@misc{relayloop2026,
  title  = {RelayLoop: Relaying the Loop Across GPUs for Speculative Decoding of Looped Transformers},
  author = {Wei, Linye and Liang, Yihao and Li, Meng},
  year   = {2026},
  url    = {https://relayloop.github.io/}
}
```

## Acknowledgements

We thank [Thinking Machines Lab](https://huggingface.co/thinkingmachines) for VarLoop, [NVIDIA](https://huggingface.co/nvidia) for Dory, the [LoopSpec](https://github.com/kaist-flexml-lab/loopspec) authors for their work on self-speculative decoding, the [2DSD](https://github.com/SqueezeAILab/2DSD/tree/235daccf8ead396d6cb88238ad41793cac4b9d8b) authors for their implementation and DFlash2 checkpoints, and the [vLLM](https://github.com/vllm-project/vllm), [PyTorch](https://pytorch.org/) and [Triton](https://github.com/triton-lang/triton) teams for the inference and compiler tools.

## Contact

If you have any questions, please contact us via email [lywei25@stu.pku.edu.cn](mailto:lywei25@stu.pku.edu.cn) or [yihaoliang.dev@gmail.com](mailto:yihaoliang.dev@gmail.com).
