# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
# Modified by RelayLoop for standalone batched inference with configurable loop depth.
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .looped_dflash import LoopedDFlashAdapter


def _states(hidden):
    """Stands in for the logits callable of an adapter whose heads read the slots' backbone states."""
    return hidden


@dataclass
class _DFlash2:
    """speculators' DFlash-2 parts of an export: the grouped dynamic causal convolutions around every layer's
    attention and MLP, and the candidate selector."""

    taps: int  # rows a convolution reads: a row and the taps - 1 before it in its block
    group: int  # channels sharing one dynamic kernel
    top_k: int  # candidates of a slot: the head's best tokens
    convs: tuple  # per layer, for (attention, MLP): (static kernels [2, taps, H], projection)
    predecessor: torch.Tensor  # [V, r] selector codebook of the token before a slot
    successor: torch.Tensor  # [V, r] selector codebook of a candidate
    projection: torch.Tensor  # [r, H] FP32, of a slot's backbone state
    native: bool  # the convolution and the walk as single kernels

    @classmethod
    def load(cls, weights, settings, layers, hidden_size, device, dtype, native):
        """From an export's tensors and its loopedtf_drafter.dflash2 settings."""
        taps, group = int(settings["conv_kernel_size"]), int(settings["conv_group_size"])
        get = lambda name: weights[name].detach().to(device=device, dtype=dtype).contiguous()
        convs = tuple(
            tuple(
                (
                    get(f"layers.{i}.{part}_conv.base_kernel"),
                    get(f"layers.{i}.{part}_conv.kernel_projection.weight"),
                )
                for part in ("attention", "mlp")
            )
            for i in range(layers)
        )
        parts = cls(
            taps,
            group,
            int(settings["selector_top_k"]),
            convs,
            get("candidate_selector.predecessor_codebook"),
            get("candidate_selector.successor_codebook"),
            get("candidate_selector.hidden_projection.weight").float(),
            native,
        )
        shapes = ((2, taps, hidden_size), (2 * taps * (hidden_size // group), hidden_size))
        rank = settings["selector_rank"]
        if (
            hidden_size % group
            or any(
                tuple(x.shape) != shape
                for conv in convs
                for part in conv
                for x, shape in zip(part, shapes)
            )
            or parts.predecessor.shape != parts.successor.shape
            or parts.predecessor.shape[1] != rank
            or tuple(parts.projection.shape) != (rank, hidden_size)
            or parts.top_k > parts.successor.shape[0]
        ):
            raise ValueError("Unsupported DFlash-2 export")
        return parts

    def prepare(self, layer, part, x, slots):
        """Before a layer's attention (part 0) or MLP (part 1): its input rows [n, H], convolved, and the
        dynamic kernels of both sides, which ``finish`` reads. ``slots`` [n] is each row's place in its
        block: a row reads itself and the rows before it in the block."""
        base, projection = self.convs[layer][part]
        kernels = F.linear(x, projection)
        return self._conv(x, kernels, base[0], slots, 0), kernels

    def finish(self, layer, part, x, kernels, slots):
        """After that sublayer: its output rows [n, H], convolved with the kernels of ``prepare``."""
        return self._conv(x, kernels, self.convs[layer][part][0][1], slots, 1)

    def _conv(self, x, kernels, base, slots, side):
        if self.native:
            from .looped_dflash_ops import grouped_conv

            return grouped_conv(x, kernels, base, slots, side, self.group)
        rows = x.shape[0]
        grouped = x.view(rows, -1, self.group)
        delta = kernels.view(rows, 2, self.taps, -1)[:, side]
        out = torch.zeros_like(grouped)
        for tap in range(
            self.taps
        ):  # speculators' grouped_dynamic_conv, with the blocks' own boundaries
            shifted = torch.cat((grouped.new_zeros(tap, *grouped.shape[1:]), grouped))[:rows]
            coefficient = base[tap].view(1, -1, self.group) + delta[:, tap, :, None]
            out = out + shifted * coefficient * (slots >= tap).view(-1, 1, 1)
        return out.view(rows, -1)

    def candidates(self, logits, hidden):
        """Of slots with the head's logits [n, V] and backbone states [n, H]: the logits [n, K] and token IDs
        [n, K] of each slot's candidates, best first, and the projection [n, r] of its state. FP32, as the
        selector was trained."""
        values, ids = logits.topk(self.top_k, dim=-1)
        return values.float(), ids, F.linear(hidden.float(), self.projection)

    def walk(self, values, ids, projected, heads, scores=False):
        """The selector over B blocks of S slots (``candidates`` as [B, S, ...]), left to right: a slot's
        token is its candidate with the best logit plus transition score from the token before it, which is
        ``heads`` [B] for the first slot. Returns the tokens [B, S] and, with ``scores``, every slot's
        corrected candidate logits [B, S, K]."""
        if self.native and not scores:
            from .looped_dflash_ops import candidate_walk

            return candidate_walk(values, ids, projected, self.predecessor, self.successor, heads), None
        previous, tokens, corrected = heads, [], []
        for slot in range(ids.shape[1]):
            context = self.predecessor[previous].float() * projected[:, slot]
            corrected.append(
                values[:, slot] + (self.successor[ids[:, slot]].float() * context[:, None]).sum(-1)
            )
            previous = ids[:, slot].gather(1, corrected[-1].argmax(-1, keepdim=True))[:, 0]
            tokens.append(previous)
        return torch.stack(tokens, 1), torch.stack(corrected, 1) if scores else None


class ContextDFlashAdapter(LoopedDFlashAdapter):
    def __init__(self, config, weights, *args, **kwargs):
        super().__init__(config, weights, *args, **kwargs)
        self.dflash2 = _DFlash2.load(
            weights,
            config["loopedtf_drafter"]["dflash2"],
            self.num_layers,
            self.hidden_size,
            self.device,
            self.dtype,
            self.native,
        )
        self.readout, self.lm_head = self.lm_head, _states

    def _finish_residual(self, layer, part, update, kernels, slots, hidden, weight):
        """DFlash-2: the residual stream ``hidden`` plus a sublayer's output after its convolution, and the RMS
        norm of the sum with ``weight`` (of the next sublayer's input, or of the output). One kernel natively,
        with the arithmetic of the separate ones."""
        two = self.dflash2
        if two.native:
            from .looped_dflash_ops import grouped_conv_add_rms_norm

            return grouped_conv_add_rms_norm(
                update, kernels, two.convs[layer][part][0][1], slots, two.group, hidden, weight, self.eps
            )
        hidden = hidden + two.finish(layer, part, update, kernels, slots)
        return hidden, self._rms(hidden, weight)

    def _dflash2_slots(self, hidden, heads, scores=False):
        """The selector over blocks' backbone states [B, S, H] and the tokens before them [B]: the drafted
        tokens [B, S], the candidates [B, S, K] and, with ``scores``, their corrected logits."""
        two = self.dflash2
        count, slots = hidden.shape[:2]
        flat = hidden.reshape(count * slots, -1)
        values, ids, projected = (
            x.view(count, slots, -1) for x in two.candidates(self.readout(flat), flat)
        )
        tokens, corrected = two.walk(values, ids, projected, heads, scores)
        return tokens, ids, corrected
