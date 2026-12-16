import torch

from .draft import FastContextMulti, FastDrafterMulti, Features
from .graphs import pad_chunk


def _sl(x, r, k):
    return x[r * k : (r + 1) * k]


class PlainMulti:
    """Plain block SD for n requests batched on one GPU (the DP baseline per GPU)."""

    def __init__(self, eng, dr, k=8, nreq=1, max_len=4096, S=8):
        self.eng, self.dr, self.c, self.k, self.n = eng, dr, eng.c, k, nreq
        eng.nreq, eng.shadow = nreq, False
        eng.alloc(max_len)
        self.fx = Features(dr, eng.c)
        dr.head, dr.embed = eng.W["head"], eng.embed
        self.ctx = FastContextMulti(dr, max_len, nreq)
        self.gd = FastDrafterMulti(dr, self.ctx, S=S)
        dev = eng.dev
        Fd = dr.w["fc.weight"].shape[1]
        self.ids = torch.zeros(nreq, k, dtype=torch.long, device=dev)
        self.pos = torch.zeros(nreq, k, dtype=torch.long, device=dev)
        self.fin = torch.zeros(nreq, k, dtype=torch.long, device=dev)
        self.feats = torch.zeros(nreq, k, Fd, dtype=torch.bfloat16, device=dev)
        self.ar = torch.arange(k, device=dev)
        self.hb = torch.zeros(nreq, dtype=torch.long).pin_memory()
        self.hp = torch.zeros(nreq, dtype=torch.long).pin_memory()
        self.graphs = {}

    def _verify(self):
        e, n, k = self.eng, self.n, self.k
        sts = e.prelude_multi(
            [(self.ids[r], self.pos[r], False, r) for r in range(n)], feat_layers=self.fx.pre
        )
        for _ in range(self.c.passes):
            sts = e.core_multi(sts, feat_layers=self.fx.core)
        hn, logits, cf = e.coda_multi(sts, True, feat_layers=self.fx.coda)
        self.fin.copy_(logits.argmax(-1).view(n, k))
        for r in range(n):
            self.feats[r].copy_(
                self.fx.gather(sts[r], {l: _sl(x, r, k) for l, x in cf.items()}, _sl(hn, r, k))
            )

    @torch.no_grad()
    def prefill(self, prompt, r):
        e = self.eng
        for s in range(0, prompt.shape[0], 256):
            ids, pos, nr = pad_chunk(prompt[s : s + 256], s)
            st = e.prelude(ids, pos, feat_layers=self.fx.pre, req=r)
            for _ in range(self.c.passes):
                st = e.core_multi([st], feat_layers=self.fx.core)[0]
            hn, logits, cf = e.coda_multi([st], True, feat_layers=self.fx.coda)
            self.ctx.write_req(self.fx.gather(st, cf, hn), pos, r)
            last = logits[nr - 1]
        return int(last.argmax())
