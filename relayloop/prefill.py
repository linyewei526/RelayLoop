"""Home-GPU prefill and selective cache transfer shared by the counterflow schedule and directional controls."""

import torch

from .graphs import pad_chunk


def forward(engine, features, prompt, req, split):
    from .config import configure

    configure()
    chunks = []
    for offset in range(0, len(prompt), 256):
        ids, pos, n = pad_chunk(prompt[offset : offset + 256].to(engine.dev), offset)
        state = engine.prelude(ids, pos, req=req, feat_layers=features.pre)
        for d in range(engine.c.passes):
            state = engine.core_multi([state], feat_layers=features.core)[0]
            if d + 1 == split:
                engine.coda_multi([state], False)
        h, logits, cf = engine.coda_multi([state], True, feat_layers=features.coda)
        chunks.append((features.gather(state, cf, h, d=engine.c.passes), n))
    return logits[n - 1].argmax(), chunks


def migrate(src, dst, vis, src_req, dst_req, p, compact=False):
    ids_src = torch.as_tensor(vis, device=src.dev, dtype=torch.long) + src_req * src.nv_req
    ids_dst = torch.as_tensor(vis, device=dst.dev, dtype=torch.long) + dst_req * dst.nv_req
    total = 0
    for name in ("K", "V", "kpre", "vpre", "apre", "mpre"):
        start = max(0, p - (src.c.k_conv - 1)) if compact and name not in ("K", "V") else 0
        source = getattr(src, name)
        target = getattr(dst, name)
        length = source.shape[1]
        for lo, hi in [
            (start, min(p, start + length - start % length)),
            (min(p, start + length - start % length), p),
        ]:
            if lo == hi:
                continue
            sl = slice(lo % length, lo % length + hi - lo)
            value = source[:, sl].index_select(0, ids_src)
            target[:, sl].index_copy_(0, ids_dst, value.to(dst.dev, non_blocking=True))
        total += value.numel() * value.element_size()
    return total


"""Compact host handoff when several simultaneous admissions belong to one DP owner."""
