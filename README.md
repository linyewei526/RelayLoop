# RelayLoop: Relaying the Loop Across GPUs for Speculative Decoding of Looped Transformers

[Project page](https://relayloop.github.io/) · [Installation](#installation) · [Usage](#usage) · [Citation](#citation)

RelayLoop overlaps verification of the current block with drafting and early execution of the next block on a second GPU. At the end of Loop 1, the producer checks whether the previous block's final verification is ready. If verification is still running, the producer starts Loop 2 locally and the GPUs exchange roles. Otherwise, the verifier takes the ready requests and the producer keeps drafting.

Pre-verification also estimates how many positions to carry forward. RelayLoop packs shorter prefixes when that estimate arrives in time for Loop 3 or the post-loop layers. If it arrives too late, verification runs at full width. Only the full-depth target can commit tokens.

This release supports **TML-d24-varloop-research** with **three loops** and its **DFlash2** drafter. Each speculative block contains an anchor and seven proposals. More models are coming soon.

## Results

### Speedup over AR (DP=2) on two A100s

Each row shows RelayLoop’s **full-concurrency decode throughput** and **speedup over AR**. We average each metric equally across six benchmarks. Expand a row for the per-benchmark results or [open the interactive chart](https://relayloop.github.io/#fig-speedup).

With one request, AR, DFlash2 and 2DSD use one GPU. At higher concurrency, each runs two data-parallel replicas. SSD and RelayLoop use both GPUs at every concurrency.

<details>
<summary><strong>C = 1</strong> · 263.49 decode tok/s · <strong>3.58×</strong></summary>

![Decode speedup over AR across six benchmarks at C = 1](assets/multi-c1.png)

</details>

<details>
<summary><strong>C = 2</strong> · 434.18 decode tok/s · <strong>2.95×</strong></summary>

![Decode speedup over AR across six benchmarks at C = 2](assets/multi-c2.png)

</details>

<details>
<summary><strong>C = 4</strong> · 707.69 decode tok/s · <strong>3.11×</strong></summary>

![Decode speedup over AR across six benchmarks at C = 4](assets/multi-c4.png)

</details>

<details>
<summary><strong>C = 8</strong> · 1,126.14 decode tok/s · <strong>3.10×</strong></summary>

![Decode speedup over AR across six benchmarks at C = 8](assets/multi-c8.png)

</details>

<details open>
<summary><strong>C = 16</strong> · 1,663.63 decode tok/s · <strong>3.05×</strong></summary>

![Decode speedup over AR across six benchmarks at C = 16](assets/multi-c16.png)

</details>

## Installation

Use Linux x86-64 with Python 3.11, an NVIDIA driver compatible with the installed PyTorch build, and a C/C++ compiler. The two-GPU runs use peer-to-peer GPU transfers. We tested two A100 SXM4 80 GB GPUs with NVLink. Smaller GPUs may run out of memory at high concurrency.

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

Download the [VarLoop target](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) and the [DFlash2 drafter](https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter) as complete local snapshots. Keep the tokenizer, chat template, generation config and the drafter's learned mask with the weights. AR-only runs can omit `--draft-path`.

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
| DFlash2 | `dflash2` | `dflash2-dp2` |
| 2DSD | `2dsd` | `2dsd-dp2` |
| SSD | — | `ssd` |
| RelayLoop | — | `relayloop` |

`--gpus` takes physical indices from `nvidia-smi`. Single-GPU methods use the first index. Concurrency is the **total** number of active requests. At C = 8, a DP2 method runs four requests on each GPU. SSD and RelayLoop cooperate on the same request pool and also support C = 1. RelayLoop always uses asynchronous scheduling, conditional switching and adaptive pruning.

### One experiment

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --methods relayloop --concurrency 8 --benchmarks gsm8k
```

For a short run, append `--sample-limit 16 --max-new-tokens 64`. This uses the first 16 prompts of each selected benchmark. Use `--plan-only` to inspect the requested combinations without loading the models.

### Selected methods, concurrency levels and benchmarks

Each selection is a comma-separated list. Omitting an option runs all valid values along that axis. For example, the second command sweeps all five concurrency levels.

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ar-dp2,dflash2-dp2,relayloop --concurrency 2,4,8,16 --benchmarks gsm8k,math500
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ssd,relayloop --benchmarks humaneval,mbpp
```

To run the two comparisons shown above, use these selections.

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ar,dflash2,2dsd,ssd,relayloop --concurrency 1
bash eval.sh "${paths[@]}" --gpus 0,1 --methods ar-dp2,dflash2-dp2,2dsd-dp2,ssd,relayloop --concurrency 16
```

### Throughput metrics

One run measures both rates. The terminal, worker logs and `report.md` show both. Model loading and warm-up are excluded.

- **Total tok/s** counts all generated tokens, including the first token of each request, over elapsed time from the first prefill through the last completion. This includes refills.
- **Full-concurrency decode tok/s** counts committed decode tokens over time spent decoding with all C request slots occupied. This excludes prefill, the first token, refill time and the underfilled tail. A request rebuilding a draft still occupies its slot. DP2 counts tokens from both GPUs over their shared wall-clock interval.

A dash means a result is pending. `N/A` means no full-concurrency interval was measured, for example when fewer than C prompts were provided. Resuming older total-only runs preserves their results and leaves their decode rates unavailable. Use a new output directory to measure both rates for those cells.

### Full sweep and resume

The default sweep covers all six benchmarks and C = 1, 2, 4, 8, 16. It skips DP2 at C = 1, for **222 valid combinations**. Each completed combination updates both throughput tables in `report.md`. If interrupted, resume from the run directory to skip completed combinations. An unfinished combination starts again at its first prompt.

```bash
bash eval.sh "${paths[@]}" --gpus 0,1 --output-dir runs/full
# After an interruption
bash eval.sh "${paths[@]}" --gpus 0,1 --resume runs/full
```

Without `--output-dir`, the runner creates a timestamped directory under `runs/`. Resume uses the saved selections and tokenized inputs. Keep the same GPU order, model files and input paths. Use a fresh run directory after changing weights or code. Add `--save-tokens` to save generated token IDs for inspection. Benchmark inputs and optional outputs stay in the run directory.

The first run compiles kernels and captures CUDA Graphs automatically. Runs with the same configuration and capacity reuse one engine across benchmarks. The compiler cache persists under `~/.cache/relayloop` by default and can grow to several GB. Set `--cache-dir /path/to/cache` to use another disk. New processes capture their own CUDA Graphs. Removing the cache between runs only requires a new compilation.

## Citation

```bibtex
@misc{relayloop2026,
  title  = {RelayLoop: Relaying the Loop Across GPUs for Speculative Decoding of Looped Transformers},
  author = {Wei, Linye and Liang, Yihao},
  year   = {2026},
  url    = {https://relayloop.github.io/}
}
```

## Acknowledgements

We thank [Thinking Machines Lab](https://huggingface.co/thinkingmachines) for VarLoop, the [2DSD authors](https://github.com/SqueezeAILab/2DSD/tree/235daccf8ead396d6cb88238ad41793cac4b9d8b) for their implementation and DFlash2 checkpoint, and the [vLLM](https://github.com/vllm-project/vllm), [PyTorch](https://pytorch.org/) and [Triton](https://github.com/triton-lang/triton) teams for the inference and compiler tools.

## Contact

If you have any questions, please contact us via email [lywei25@stu.pku.edu.cn](mailto:lywei25@stu.pku.edu.cn) or [yihaoliang.dev@gmail.com](mailto:yihaoliang.dev@gmail.com).
