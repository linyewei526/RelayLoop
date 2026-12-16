"""Read the six benchmark splits in order and apply the local model chat template."""

import json

FILES = {
    "gsm8k": "gsm8k/main/test-*.parquet",
    "math500": "MATH-500/test.jsonl",
    "aime25": "aime_2025/data/train-*.parquet",
    "humaneval": "openai_humaneval/openai_humaneval/test-*.parquet",
    "mbpp": "mbpp/full/test-*.parquet",
    "mt-bench": "mt_bench_prompts/data/train-*.parquet",
}


def message(b, r):
    if b == "gsm8k":
        return r["question"] + "\nPlease reason step by step, and put your final answer after '####'."
    if b in ("math500", "aime25"):
        return r["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    if b == "humaneval":
        return (
            "Complete the following Python function. Return the full function in a code block.\n\n```python\n"
            + r["prompt"]
            + "```"
        )
    if b == "mbpp":
        return "Write a Python solution.\n\n" + r["text"] + "\n\n" + "\n".join(r["test_list"])
    return r["prompt"][0]


def build(benches, out, target, data):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    out.mkdir(parents=True, exist_ok=True)
    for b in benches:
        dest = out / (b + ".json")
        rows = []
        keys = set()
        files = sorted(data.glob(FILES[b]))
        if not files:
            raise FileNotFoundError(FILES[b])
        for file in files:

            def add(rec, i):
                key = next(
                    (
                        str(rec[x])
                        for x in ("question_id", "prompt_id", "task_id", "unique_id", "problem_idx")
                        if x in rec
                    ),
                    str(len(rows)),
                )
                if key in keys:
                    raise ValueError((b, key, file))
                keys.add(key)
                ids = tokenizer.apply_chat_template(
                    [dict(role="user", content=message(b, rec))],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
                rows.append(
                    dict(id=f"{b}:{key}", ids=list(ids), file=file.relative_to(data).as_posix(), row=i)
                )

            if file.suffix == ".parquet":
                for i, rec in enumerate(pq.read_table(file).to_pylist()):
                    add(rec, i)
            else:
                with file.open() as fp:
                    for i, line in enumerate(fp):
                        if line.strip():
                            add(json.loads(line), i)
        if not rows:
            raise ValueError(f"Empty dataset: {b}")
        raw = json.dumps(rows, separators=(",", ":")).encode()
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(dest)
