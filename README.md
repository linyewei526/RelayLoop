# RelayLoop: Relaying the Loop Across GPUs for Speculative Decoding of Looped Transformers

[Project page](https://relayloop.github.io/) · [Installation](#installation) · [Usage](#usage) · [Citation](#citation)

RelayLoop overlaps verification of the current block with drafting and early execution of the next block on a second GPU. At the end of Loop 1, the producer checks whether the previous block's final verification is ready. If verification is still running, the producer starts Loop 2 locally and the GPUs exchange roles. Otherwise, the verifier takes the ready requests and the producer keeps drafting.

Pre-verification also estimates how many positions to carry forward. RelayLoop packs shorter prefixes when that estimate arrives in time for Loop 3 or the post-loop layers. If it arrives too late, verification runs at full width. Only the full-depth target can commit tokens.

This release supports **TML-d24-varloop-research** with **three loops** and its **DFlash2** drafter. Each speculative block contains an anchor and seven proposals. More models are coming soon.

## Results

We measured total output tokens per second on NVIDIA A100 80 GB GPUs. Timing includes prefill, rolling refill and the final requests draining. Model loading and warm-up are excluded. Each benchmark has equal weight. The average speedup is the mean of the six per-benchmark ratios.

### Single-Concurrency Performance

At C = 1, AR, DFlash2 and 2DSD use one GPU each. SSD and RelayLoop use two. RelayLoop averages **250.08 tok/s**, or **3.44×** the throughput of single-GPU AR.

![Throughput and speedup at concurrency 1 across the six benchmarks](assets/single-concurrency.png)

### Multi-Concurrency Performance

All methods use two A100s. AR, DFlash2 and 2DSD split requests between two independent replicas (DP2). SSD and RelayLoop use both GPUs to process each request.

Expand a row to see all six benchmarks. Each row shows RelayLoop’s average total throughput and speedup over AR + DP2.

<details>
<summary><strong>C = 2</strong> · 397.83 tok/s · <strong>2.78×</strong></summary>

![Speedup over AR + DP2 across six benchmarks at 2 concurrent requests](assets/multi-c2.png)

</details>

<details>
<summary><strong>C = 4</strong> · 607.50 tok/s · <strong>2.86×</strong></summary>

![Speedup over AR + DP2 across six benchmarks at 4 concurrent requests](assets/multi-c4.png)

</details>

<details>
<summary><strong>C = 8</strong> · 886.85 tok/s · <strong>2.78×</strong></summary>

![Speedup over AR + DP2 across six benchmarks at 8 concurrent requests](assets/multi-c8.png)

</details>

<details open>
<summary><strong>C = 16</strong> · 1,161.87 tok/s · <strong>2.60×</strong></summary>

![Speedup over AR + DP2 across six benchmarks at 16 concurrent requests](assets/multi-c16.png)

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

For AIME 2025 the reader expects one `problem` string per row. MT-Bench uses the first turn. The benchmark measures inference throughput using greedy decoding with a maximum of 1,024 new tokens per request and early stopping at EOS. The report shows total tok/s only. Greedy outputs can differ across batch shapes and GPU configurations. Use `--save-tokens` to inspect sequences separately.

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

### Full sweep and resume

The default sweep covers all six benchmarks and C = 1, 2, 4, 8, 16. It skips DP2 at C = 1, for **222 valid combinations**. Each completed combination updates `report.md` with total tok/s. If interrupted, resume from the run directory to skip completed combinations. An unfinished combination starts again at its first prompt.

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
