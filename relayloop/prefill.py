"""Home-GPU prefill and selective cache transfer shared by the counterflow schedule and directional controls."""

import copy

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


def ar_prefill(eng, prompt, r):
    for i in range(0, len(prompt), 256):
        ids, p, n = pad_chunk(prompt[i : i + 256], i)
        state = eng.prelude(ids, p, req=r)
        for _ in range(3):
            state = eng.core_multi([state])[0]
        logits = eng.coda_multi([state], True)[1]
    return int(logits[n - 1].argmax())


def build(eng, sd, prompt, cap, scratch):
    if scratch is None:
        scratch = copy.copy(eng)
        scratch.nreq = 1
        scratch.shadow = False
        scratch.alloc(cap)
    size = len(prompt)
    if sd is None:
        token = ar_prefill(scratch, prompt, 0)
        chunks = []
    else:
        head, chunks = forward(scratch, sd.fx, prompt, 0, 0)
        token = int(head)
    history = {}
    for name in ("K", "V", "kpre", "vpre", "apre", "mpre"):
        buf = getattr(scratch, name)[: len(scratch.c.visits())]
        start = 0 if name in ("K", "V") else max(0, size - (eng.c.k_conv - 1))
        ix = torch.arange(start, size, device=eng.dev) % buf.shape[1]
        history[name] = (start, buf.index_select(1, ix).cpu())
    return scratch, dict(token=token, chunks=[(f.cpu(), n) for f, n in chunks], history=history)


def install(eng, sd, r, packet):
    base = r * eng.nv_req
    for name, (start, x) in packet["history"].items():
        buf = getattr(eng, name)[base : base + len(x)]
        pos = torch.arange(start, start + x.shape[1], device=eng.dev) % buf.shape[1]
        buf.index_copy_(1, pos, x.to(eng.dev))
    if sd is not None:
        offset = 0
        for f, n in packet["chunks"]:
            sd.ctx.write_req(f.to(eng.dev), torch.arange(offset, offset + len(f), device=eng.dev), r)
            offset += n
    return packet["token"]
