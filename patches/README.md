# RelayLoop execution backend for vLLM 0.30.0

This optional patch adds an offline, two-GPU backend under `vllm/relayloop/`. The [evaluation package](../README.md#usage) already includes the backend. Apply this patch only to run RelayLoop from a vLLM source checkout without installing the evaluation package.

The V1 scheduler manages admission, request completion and KV block ownership. A dedicated executor loads both model replicas and handles per-loop cache layout, CUDA Graph replay, asynchronous verification, conditional switching and pruning. Each live request reserves a contiguous slab. This path supports local greedy generation with two peer-connected GPUs. It does not register a speculative method with `vllm serve` or change the default model runner.

## Apply

Use the v0.30.0 source release and matching compiled extensions. Run the following commands in a fresh checkout. Set `PATCH` to the absolute path of the downloaded patch.

```bash
PATCH=/path/to/relayloop-vllm-0.30.0.patch
git clone --branch v0.30.0 --depth 1 https://github.com/vllm-project/vllm.git
cd vllm
test "$(git rev-parse HEAD)" = ced6857afa0ea7b2e3f0846a62e1394e90f15607
git apply --check "$PATCH"
git apply "$PATCH"
```

Install this checkout in an isolated environment following the [vLLM source installation instructions](https://docs.vllm.ai/en/v0.30.0/getting_started/installation/gpu/). Use the [tested dependency versions](../requirements.txt). Verify that the Python interpreter sees the patched checkout.

```bash
python -m vllm.relayloop --help
```

## Generate

Each input line is a JSON object with an optional unique `id` and either a `prompt` or a list of token IDs in `ids`. The runner applies the target tokenizer's chat template to prompts. Token IDs bypass formatting. Each output line contains the request ID, generated token IDs and decoded text, in input order. Choose a new output file for each run.

```bash
printf '%s\n' '{"id":"example","prompt":"What is 37 times 12?"}' > prompts.jsonl
CUDA_VISIBLE_DEVICES=0,1 python -m vllm.relayloop \
  --config varloop-3-1 \
  --model-path /path/to/TML-d24-varloop-research \
  --draft-path /path/to/2dsd-inkling-2-mini-varloop-dflash2-drafter \
  --input prompts.jsonl --output generations.jsonl \
  --concurrency 1 --max-new-tokens 128
```

Select `varloop-3-1`, `varloop-5-2`, `dory-4-1` or `dory-4-2` and the matching [model snapshots](../README.md#model-and-data-paths). Concurrency can be 1, 2, 4, 8 or 16. Use one configuration per process. The first invocation compiles kernels and captures stage graphs.

To remove an unmodified patch from the checkout, run `git apply -R "$PATCH"`.
