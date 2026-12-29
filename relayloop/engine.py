"""vLLM V1 offline engine. One graph-compatible contiguous slab per live request."""

import json
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import torch
import vllm
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.model_executor.model_loader import get_model, register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.abstract import Executor
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request


@dataclass
class LoopConfig:
    model: str
    max_model_len: int
    passes: int
    early: int
    uses_mrope = False
    is_encoder_decoder = False
    is_mm_encoder_only = False
    is_multimodal_model = False
    is_diffusion = False
    skip_tokenizer_init = True
    enable_return_routed_experts = False
    return_sampling_mask = False
    runner_type = "generate"
    dtype = torch.bfloat16
    tokenizer_mode = "auto"
    revision = tokenizer_revision = multimodal_config = pooler_config = None
    trust_remote_code = enforce_eager = False
    quantization_config = quantization = None
    seed = 0
    logits_processors = None

    def __post_init__(self):
        raw = json.loads((Path(self.model) / "config.json").read_bytes())
        self.arch = raw["architectures"][0]
        self.text = raw.get("text_config", raw)
        self.tokenizer = self.model
        self.served_model_name = self.arch
        self.vocab_size = self.text["vocab_size"]

    def get_vocab_size(self):
        return self.vocab_size


class PipelineScheduler(Scheduler):
    """The worker verifies its draft locally. Keep only the accepted KV prefix."""

    def update_from_output(self, plan, result):
        fresh = {r.req_id for r in plan.scheduled_new_reqs}
        for rid, n in plan.num_scheduled_tokens.items():
            size = len(result.sampled_token_ids[result.req_id_to_index[rid]])
            r = self.requests[rid]
            if rid in fresh:
                assert n == r.num_prompt_tokens and size == 1
            else:
                # A rebuild may have no terminal logits yet. Re-issue its anchor.
                assert n == 1 and 0 <= size <= 16
                r.num_computed_tokens += size - 1
                assert r.num_computed_tokens == r.num_tokens + size - 1
        return super().update_from_output(plan, result)


@register_model_loader("relayloop")
class LoopLoader(BaseModelLoader):
    """Local-only loader. The split runners pack their own layer/visit banks."""

    def download_model(self, model_config):
        if not Path(model_config.model).is_dir():
            raise FileNotFoundError(model_config.model)

    def load_weights(self, model, model_config):
        model.prepare(model_config)

    def load_model(self, *, vllm_config, model_config, prefix=""):
        self.download_model(model_config)
        model = vllm_config.runner_factory()
        if hasattr(model, "prepare"):
            self.load_weights(model, model_config)
        return model


class PipelineExecutor(Executor):
    def _init_executor(self):
        self.runner = get_model(vllm_config=self.vllm_config)
        self.slots = {}
        self.prefill = False
        self.decode_steps = 0
        self.admitted = 0
        self.pair = getattr(self.runner, "method", "") == "relayloop"
        self.last_ticks = 0
        self.calls = 0

    def check_health(self):
        pass

    def collective_rpc(self, *a, **k):
        raise NotImplementedError("offline only")

    def execute_model(self, plan, non_block=False):
        assert not plan.preempted_req_ids
        for rid in plan.finished_req_ids:
            self.slots.pop(rid, None)
        jobs = []
        for r in plan.scheduled_new_reqs:
            ((block,),) = r.block_ids
            slot = block - 1  # block 0 is the null block
            assert 0 <= slot < self.scheduler_config.max_num_seqs and slot not in self.slots.values()
            self.slots[r.req_id] = slot
            jobs.append((slot, dict(id=r.req_id, ids=r.prompt_token_ids)))
        self.prefill = bool(jobs)
        ids = list(plan.num_scheduled_tokens)
        if jobs:
            self.admitted += len(jobs)
            change = self.runner.prefill(jobs)
        elif ids:
            self.calls += 1
            assert self.slots.keys() == plan.num_scheduled_tokens.keys()
            change = self.runner.decode(self.slots.values())
            self.last_ticks = 1
            # One relay round uses two ticks. Yield immediately on any boundary
            # so no completed request occupies a slot during the next tick.
            if self.pair and not self.runner.finished:
                more = self.runner.decode(self.slots.values())
                for slot, ts in more.items():
                    if slot in change:
                        change[slot].extend(ts)
                    else:
                        change[slot] = ts
                self.last_ticks += 1
            self.decode_steps += self.last_ticks
        else:
            change = {}
        out = ModelRunnerOutput(
            req_ids=ids,
            req_id_to_index={s: i for i, s in enumerate(ids)},
            sampled_token_ids=[change.get(self.slots[s], []) for s in ids],
        )
        if not non_block:
            return out
        f = Future()
        f.set_result(out)
        return f


class LoopRuntime(VllmConfig):
    @property
    def use_v2_model_runner(self):
        return False


class LoopCore(EngineCore):
    def _initialize_kv_caches(self, cfg):
        # Block 0 is vLLM's reserved null block. The runner internally subdivides
        # each allocated slab according to its attention and recurrent layout.
        c = cfg.model_config
        spec = FullAttentionSpec(
            block_size=c.max_model_len,
            num_kv_heads=c.text["num_key_value_heads"],
            head_size=c.text["head_dim"],
            dtype=c.dtype,
        )
        cfg.cache_config.num_gpu_blocks = cfg.scheduler_config.max_num_seqs + 1
        names = [
            "loop." + str(i) for i in range(16 + 20 * c.passes if c.passes == 4 else 12 + 12 * c.passes)
        ]
        return KVCacheConfig(
            num_blocks=cfg.cache_config.num_gpu_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec)],
        )


def create(n, cap, passes, early, factory):
    if vllm.__version__.split("+")[0] != "0.30.0":
        raise RuntimeError(f"This backend requires vLLM 0.30.0, found {vllm.__version__}")
    from .config import TARGET

    sched = SchedulerConfig.default_factory(
        max_model_len=cap,
        max_num_seqs=n,
        max_num_batched_tokens=n * cap,
        enable_chunked_prefill=False,
        async_scheduling=False,
        scheduler_cls=PipelineScheduler,
    )
    cfg = LoopRuntime(scheduler_config=sched, cache_config=CacheConfig(enable_prefix_caching=False))
    cfg.model_config = LoopConfig(str(TARGET), cap, passes, early)
    cfg.cache_config.block_size = cap
    cfg.load_config.load_format = "relayloop"
    cfg.runner_factory = factory
    return LoopCore(cfg, PipelineExecutor, False)


def add(core, rows, limit, eos):
    params = SamplingParams(temperature=0, max_tokens=limit, stop_token_ids=list(eos), detokenize=False)
    for r in rows:
        core.add_request(Request(str(r["id"]), r["ids"], params, None))
