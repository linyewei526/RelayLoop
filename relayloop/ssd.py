"""Two-GPU SSD. The validator runs all three passes, sending Loop 1 back for pre-verification."""

import ast
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from time import perf_counter

import torch

from .attention import CacheEngine
from .config import DRAFT, TARGET, clipped, eos_ids
from .draft import DFlash2, FastContextMulti, FastDrafterMulti, Features
from .graphs import Stage as Graph
from .model import load_raw
from .prefill import forward, migrate
from .transport import pack_bank, promote


class Side:
    """One GPU's engine + static block-state buffers."""

    def __init__(self, eng, k, dev):
        self.eng, self.k, self.dev = eng, k, torch.device(dev)
        H = eng.c.H
        z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device=self.dev)
        self.ids, self.pos = z(k, dt=torch.long), z(k, dt=torch.long)
        self.preh, self.preb, self.h1, self.b1, self.b2 = (z(k, H) for _ in range(5))


def state1(side, feat, req):
    return dict(
        pos=side.pos,
        n=side.k,
        pre_h=side.preh,
        pre_blocks=[side.preb],
        h=side.h1,
        blocks=[side.preb, side.b1, side.b2],
        pas=1,
        feat=feat,
        req=req,
    )


def _sl(x, r, k):
    return x[r * k : (r + 1) * k]


class LoopSplitMulti:
    def __init__(self, engA, engB, drB, k=8, nreq=2, max_len=4096):
        self.k, self.n, self.R = k, nreq, engA.c.passes
        self.cA = engA.c
        engA.nreq, engA.shadow = nreq, False
        with torch.cuda.device(0):
            engA.alloc(max_len)
        engB.shadow, engB.nreq = True, nreq
        with torch.cuda.device(1):
            engB.alloc(max_len)
        self.eA, self.eB = engA, engB
        self.fx = Features(drB, engB.c)
        drB.head, drB.embed = engB.W["head"], engB.embed
        H, Fd = engA.c.H, drB.w["fc.weight"].shape[1]
        zA = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device="cuda:0")
        zB = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device="cuda:1")
        n = nreq
        self.A = [Side(engA, k, "cuda:0") for _ in range(n)]
        self.B = [Side(engB, k, "cuda:1") for _ in range(n)]
        self.Y = [Side(engB, k, "cuda:1") for _ in range(n)]
        with torch.cuda.device(1):
            self.ctx = FastContextMulti(drB, max_len, n)
            self.gd = FastDrafterMulti(drB, self.ctx, S=k)
        mk = (
            lambda z, core: ({l: z(k, H) for l in self.fx.pre} | {(l, 1): z(k, H) for l in self.fx.core})
            if core
            else {l: z(k, H) for l in self.fx.pre}
        )
        self.tapX = [mk(zB, True) for _ in range(n)]
        self.tapY = [mk(zB, True) for _ in range(n)]
        self.preTapA = [mk(zA, False) for _ in range(n)]
        self.fin = zA(n, k, dt=torch.long)  # A's verified argmax per request
        self.idsA = zA(n, k, dt=torch.long)  # the verified blocks' tokens (one host read)
        self.featR_A = zA(n, k, Fd)
        self.featR_B = zB(n, k, Fd)
        self.pred = zB(n, 2, dt=torch.long)  # B's predicted (cut, anchor) per request
        self.ctx_pos = zB(n, k, dt=torch.long)
        self.posB = zB(n, k, dt=torch.long)  # X positions on B, gathered for the context write
        self.graphs = {}

    def _gB_fresh(self, rs):
        """Fresh blocks for the requests in rs (their bonus / p set by the host). The batched drafter runs for every
        request with no span: the others draft at their predicted next anchor (= their verified one, they hit), which
        only writes drafter-context rows past their committed prefix; their drafts are discarded."""
        k, gd = self.k, self.gd
        gd.span_n.zero_()
        drafts = gd.run()
        ar_k = torch.arange(k, device=drafts.device)
        items = [
            (torch.cat([gd.bonus[r].view(1), drafts[r, : k - 1]]), gd.p[r] + ar_k, False, r) for r in rs
        ]
        self._blocks_B(items, list(rs))

    # SSD launches this verification group after rebuilding missed lookaheads.
    # GPU A already sent Loop 1 to GPU B, which can now pre-verify and draft.
    def _gA_sub(self, S):
        e, R, k = self.eA, self.R, self.k
        sts = [state1(self.A[r], dict(self.preTapA[r]), r) for r in S]
        for _ in range(R - 1):
            sts = e.core_multi(sts, feat_layers=self.fx.core)
        hn, logits, cf = e.coda_multi(sts, True, feat_layers=self.fx.coda)
        arg = logits.argmax(-1)
        for i, r in enumerate(S):
            self.fin[r].copy_(_sl(arg, i, k))
            self.idsA[r].copy_(self.A[r].ids)
            self.featR_A[r].copy_(
                self.fx.gather(sts[i], {l: _sl(x, i, k) for l, x in cf.items()}, _sl(hn, i, k), d=R)
            )

    def _gB_step(self, S):
        e, k, n, gd = self.eB, self.k, self.n, self.gd
        [r for r in range(n) if r not in S]
        gd.span_n.zero_()  # M: fresh blocks (bonus / p set by the host)
        if S:
            stX = [state1(self.B[r], dict(self.tapX[r]), r) for r in S]
            hn, logits, cf = e.coda_multi(stX, True, feat_layers=self.fx.coda)
            a = logits.argmax(-1)
            for i, r in enumerate(S):
                ar = _sl(a, i, k)
                m = (self.B[r].ids[1:] == ar[: k - 1]).to(torch.long)
                jr = m.cumprod(0).sum()
                anchor = ar.gather(0, jr.view(1))[0]
                self.pred[r, 0].copy_(jr)
                self.pred[r, 1].copy_(anchor)
                gd.span_feats[r, :k].copy_(
                    self.fx.gather(stX[i], {l: _sl(x, i, k) for l, x in cf.items()}, _sl(hn, i, k), d=1)
                )
                gd.span_n[r].copy_(jr + 1)
                gd.bonus[r].copy_(anchor)
                gd.p[r].copy_(self.B[r].pos[0] + jr + 1)
        drafts = gd.run()
        ar_k = torch.arange(k, device=drafts.device)
        items = [
            (torch.cat([gd.bonus[r].view(1), drafts[r, : k - 1]]), gd.p[r] + ar_k, r in S, r)
            for r in range(n)
        ]
        self._blocks_B(items, list(range(n)))

    def _graph(self, name, fn, dev):
        if name not in self.graphs:
            with torch.cuda.device(dev):
                self.graphs[name] = Graph(fn)
        return self.graphs[name]


FIELDS = ("ids", "pos", "preh", "preb", "h1", "b1", "b2")


class Bank:
    def __init__(self, sides, taps):
        self.side = {k: torch.stack([getattr(s, k) for s in sides]) for k in FIELDS}
        self.tap = {k: torch.stack([t[k] for t in taps]) for k in taps[0]}
        for i, (side, features) in enumerate(zip(sides, taps)):
            for k, v in self.side.items():
                setattr(side, k, v[i])
            for k, v in self.tap.items():
                features[k] = v[i]

    def unpack(self, which, k):
        vals = {tag: v.index_select(0, which) for tag, v in self.side.items()}
        taps = {tag: v.index_select(0, which) for tag, v in self.tap.items()}
        states = [
            dict(
                req=which[i],
                pos=vals["pos"][i],
                n=k,
                pre_h=vals["preh"][i],
                pre_blocks=[vals["preb"][i]],
                h=vals["h1"][i],
                blocks=[vals["preb"][i], vals["b1"][i], vals["b2"][i]],
                pas=1,
                feat={key: x[i] for key, x in taps.items()},
            )
            for i in range(len(which))
        ]
        return states, vals["ids"]


class CardinalSplit(LoopSplitMulti):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.capacity = kw["max_len"]
        self.bank_a = Bank(self.A, self.preTapA)
        self.bank_b = Bank(self.B, self.tapX)
        self.bank_y = Bank(self.Y, self.tapY)
        self.width_graphs = {}
        self.index_values = {}
        self.launches = {}

    def verify(self, ix):
        e = self.eA
        st, ids = self.bank_a.unpack(ix, self.k)
        for _ in range(self.R - 1):
            st = e.core_multi(st, feat_layers=self.fx.core)
        hidden, logits, features = e.coda_multi(st, True, feat_layers=self.fx.coda)
        self.fin.index_copy_(0, ix, logits.argmax(-1).view(len(ix), self.k))
        self.idsA.index_copy_(0, ix, ids)
        values = []
        for i, state in enumerate(st):
            sl = slice(i * self.k, (i + 1) * self.k)
            values.append(
                self.fx.gather(state, {l: x[sl] for l, x in features.items()}, hidden[sl], d=self.R)
            )
        self.featR_A.index_copy_(0, ix, torch.stack(values))

    def look(self, ix, shadow):
        e = self.eB
        gd = self.gd
        k = self.k
        gd.span_n.zero_()
        states, ids = self.bank_b.unpack(ix, k)
        h, logits, cf = e.coda_multi(states, True, feat_layers=self.fx.coda)
        answers = logits.argmax(-1).view(len(ix), k)
        cuts = (ids[:, 1:] == answers[:, :-1]).long().cumprod(1).sum(1)
        anchors = answers.gather(1, cuts[:, None])[:, 0]
        self.pred.index_copy_(0, ix, torch.stack((cuts, anchors), 1))
        features = []
        for i, state in enumerate(states):
            sl = slice(i * k, (i + 1) * k)
            features.append(self.fx.gather(state, {l: x[sl] for l, x in cf.items()}, h[sl], d=1))
        gd.span_feats[:, :k].index_copy_(0, ix, torch.stack(features))
        gd.span_n.index_copy_(0, ix, cuts + 1)
        gd.bonus.index_copy_(0, ix, anchors)
        gd.p.index_copy_(0, ix, torch.stack([st["pos"][0] for st in states]) + cuts + 1)
        drafts = gd.run()
        offsets = torch.arange(k, device=drafts.device)
        items = [
            (torch.cat((gd.bonus[r].view(1), drafts[r, : k - 1])), gd.p[r] + offsets, shadow[r], r)
            for r in range(self.n)
        ]
        self._blocks_B(items, list(range(self.n)))

    def _graph(self, name, fn, dev):
        key = next((p for p in ("Asub", "Bstep", "fresh") if name.startswith(p)), None)
        if key is None:
            return super()._graph(name, fn, dev)
        members = ast.literal_eval(name[len(key) :])
        w = len(members)
        if w in (0, self.n):
            return super()._graph(name, fn, dev)
        if name in self.launches:
            return self.launches[name]
        with torch.cuda.device(dev):
            device = f"cuda:{dev}"
            group = (key, w)
            if group not in self.width_graphs:
                ix = torch.arange(w, device=device)
                shadow = torch.arange(self.n, device=device) < w if key == "Bstep" else None
                if key == "Bstep":
                    body = lambda: self.look(ix, shadow)
                elif key == "Asub":
                    body = lambda: self.verify(ix)
                else:
                    body = lambda: self.recover(ix)
                self.width_graphs[group] = (Graph(body), ix, shadow)
            graph, ix, shadow = self.width_graphs[group]
            if (dev, members) not in self.index_values:
                self.index_values[dev, members] = (
                    torch.tensor(members, device=device, dtype=torch.long),
                    torch.tensor([r in members for r in range(self.n)], device=device),
                )
            src, mask = self.index_values[dev, members]

        def launch():
            ix.copy_(src)
            if shadow is not None:
                shadow.copy_(mask)
            graph()

        self.launches[name] = launch
        return launch


class Transport:
    def setup_transport(self):
        self.pa = pack_bank(self.bank_a, self.A, self.preTapA, self.fx.pre)
        self.pb = pack_bank(self.bank_b, self.B, self.tapX, self.fx.pre)
        self.py = pack_bank(self.bank_y, self.Y, self.tapY, self.fx.pre)
        self.host_verdict = torch.empty((2, self.n, self.k), dtype=torch.long, pin_memory=True)
        self.host_pred = torch.empty((self.n, 2), dtype=torch.long, pin_memory=True)
        self.done_a = torch.cuda.Event()
        self.done_b = torch.cuda.Event()

    def read_verdict(self, ready):
        if not ready:
            with torch.cuda.device(1):
                self.done_b.record()
            self.done_b.synchronize()
            return (), (), ()
        with torch.cuda.device(1):
            self.host_pred.copy_(self.pred, non_blocking=True)
            self.done_b.record()
        self.done_a.synchronize()
        self.done_b.synchronize()
        return self.host_verdict[0].tolist(), self.host_verdict[1].tolist(), self.host_pred.tolist()


"""Cache graph programs by cardinality, and compact lane maps by actual use."""


class Lookup:
    def __init__(self, fn):
        self.lookup = lru_cache(maxsize=384)(fn)

    def __getitem__(self, s):
        return self.lookup(s)

    def get(self, s):
        return self.lookup(s) if s else None


def member_masks(lanes):
    return Lookup(lambda s: torch.tensor([r in s for r in lanes], device="cuda:1", dtype=torch.bool))


def lazy_graphs(engine):
    def group(key, dev, prebuilt):
        def lookup(s):
            if s in prebuilt:
                return prebuilt[s]
            graph, indices, mask = engine.width_graphs[key, len(s)]
            members = torch.tensor(s, device=f"cuda:{dev}", dtype=torch.long)
            active = (
                torch.tensor([r in s for r in engine.all], device=f"cuda:{dev}")
                if mask is not None
                else None
            )

            def run():
                indices.copy_(members)
                if active is not None:
                    mask.copy_(active)
                return graph()

            return run

        return Lookup(lookup)

    return group("Asub", 0, engine.GA), group("fresh", 1, engine.GF), group("Bstep", 1, engine.GB)


EOS = eos_ids()
"""Rolling R=3,s=1. Host decisions use only final target tokens and cut/anchor equality."""


def sync():
    for device in (0, 1):
        torch.cuda.synchronize(device)


def build(c, cap):
    engines = []
    for d in (0, 1):
        dev = f"cuda:{d}"
        with torch.cuda.device(d):
            cfg, w = load_raw(str(TARGET), device=dev, experts="marlin", passes=3)
            engines.append(CacheEngine(cfg, w, device=dev, max_len=cap))
    with torch.cuda.device(1):
        dr = DFlash2(str(DRAFT), device="cuda:1")
    assert dr.bs == 8 and not dr.v1 and dr.loopedtf["target_loops"] == 3
    return SSD(*engines, dr, k=8, nreq=c, max_len=cap)


class Split(Transport, CardinalSplit):
    def prepare(self):
        n, k = self.n, self.k
        self.setup_transport()
        self.all = tuple(range(n))
        self.pool = ThreadPoolExecutor(2)
        self.GA = {}
        self.GB = {}
        self.GF = {}
        for r in self.all:
            for side in (self.A[r], self.B[r], self.Y[r]):
                side.pos.copy_(torch.arange(64, 64 + k, device=side.dev))
            self.ctx_pos[r].copy_(self.Y[r].pos)
        self.gd.p.fill_(64)
        self.gd.bonus.fill_(1003)
        for w in range(n + 1):
            if w % 4 == 0 or w == n:
                print(f"Capturing SSD graphs {w}/{n}", flush=True)
            for s in (self.all[:w],):
                if s:
                    self.GA[s] = self._graph(f"Asub{s}", lambda s=s: self._gA_sub(s), 0)
                    self.GF[s] = self._graph(f"fresh{s}", lambda s=s: self._gB_fresh(s), 1)
                self.GB[s] = self._graph(f"Bstep{s}", lambda s=s: self._gB_step(s), 1)
        self.Gctx = self._graph("ctxw", lambda: self.ctx.write_multi(self.featR_B, self.ctx_pos), 1)
        with torch.cuda.device(1):
            self.hits_mask = torch.ones(n, device="cuda:1", dtype=torch.bool)
            self.hit_masks = member_masks(self.all)
            self.commit_graph = self._graph(
                "promote",
                lambda: promote(self.eB, self.bank_y.side["pos"], self.hits_mask, self.prefix_visits()),
                1,
            )
        self.GA, self.GF, self.GB = lazy_graphs(self)
        sync()

    def commit(self, hits):
        if hits:
            self.hits_mask.copy_(self.hit_masks[tuple(sorted(hits))])
            self.commit_graph()

    def admit(self, jobs):
        assignments = [jobs[::2], jobs[1::2]]

        def work(d, items):
            eng = (self.eA, self.eB)[d]
            with torch.cuda.device(d), torch.inference_mode():
                rows = []
                for r, job in items:
                    inp = torch.tensor(job["ids"], device=eng.dev)
                    anchor, chunks = forward(eng, self.fx, inp, r, 1)
                    rows.append((r, len(inp), int(anchor), chunks))
                torch.cuda.synchronize(d)
                return rows

        futures = [(d, self.pool.submit(work, d, g)) for d, g in enumerate(assignments) if g]
        out = {}
        for d, future in futures:
            for r, p, anchor, chunks in future.result():
                c = self.cA
                cut = self.prefix_visits()
                if d == 0:
                    visits = list(range(cut)) + [c.coda_visit(l, 1) for l in range(c.ce, c.L)]
                    migrate(self.eA, self.eB, visits, r, r, p, True)
                else:
                    visits = list(range(cut, c.cs + self.R * c.ncore)) + [
                        c.coda_visit(l, self.R) for l in range(c.ce, c.L)
                    ]
                    migrate(self.eB, self.eA, visits, r, r, p, True)
                with torch.cuda.device(1):
                    offset = 0
                    for feat, size in chunks:
                        # Keep upstream's padded projection shape for numerical comparability.
                        feat = feat.to("cuda:1")
                        pos = torch.arange(offset, offset + len(feat), device="cuda:1")
                        self.ctx.write_req(feat, pos, r)
                        offset += size
                    assert offset == p
                    self.ctx_pos[r].copy_(torch.arange(p, p + self.k, device="cuda:1"))
                    self.gd.bonus[r].fill_(anchor)
                    self.gd.p[r].fill_(p)
                out[r] = (p, anchor)
        sync()
        return out, [len(z) for z in assignments]

    def bench(self, rows, limit):
        n = self.n
        full_tokens = 0
        full_seconds = 0.0
        allrows = set(self.all)
        records = {}
        active = {}
        pos = {}
        last = {}
        next_job = 0
        ready = set()
        previous_hits = set()
        first = True
        while active or next_job < len(rows):
            free = sorted(allrows - set(active))
            additions = list(zip(free, rows[next_job:]))
            if additions:
                # Prior tick is drained and charged before any prefill work starts.
                installed, homes = self.admit(additions)
                for r, job in additions:
                    pos[r], last[r] = installed[r]
                    rec = dict(id=job["id"], tokens=[last[r]])
                    records[job["id"]] = rec
                    if last[r] not in EOS and limit > 1:
                        active[r] = rec
                    ready.discard(r)
                    previous_hits.discard(r)
                next_job += len(additions)
            if not active or (len(active) < n and next_job < len(rows)):
                continue
            live = set(active)
            physical = live
            start = perf_counter()
            count = 0
            if first:
                with torch.cuda.device(1):
                    self.GF[self.all]()
                ready = set(physical)
                previous_hits = set()
                first = False
            s = tuple(sorted(ready & physical))
            fresh = tuple(sorted(physical - set(s)))
            if fresh:
                with torch.cuda.device(1):
                    self.Gctx()
                    self.commit(previous_hits)
                    self.GF[fresh]()
            s = tuple(sorted(physical))
            self._ship_sub(s, self.GA.get(s))
            with torch.cuda.device(1):
                if not fresh:
                    self.Gctx()
                    self.commit(previous_hits)
                self.GB[s]()
            final, ids, pred = self.read_verdict(s)
            hits = set()
            finished = []
            for r in s:
                vals = ids[r]
                f = final[r]
                m = next((j for j in range(self.k - 1) if vals[j + 1] != f[j]), self.k - 1)
                token = f[m]
                hit = pred[r] == [m, token]
                if r in active:
                    rec = active[r]
                    assert vals[0] == rec["tokens"][-1], (r, rec["id"], vals[0], rec["tokens"][-1])
                    committed = clipped(vals[1 : m + 1] + [token], limit - len(rec["tokens"]), EOS)
                    rec["tokens"].extend(committed)
                    count += len(committed)
                    if len(rec["tokens"]) == limit or committed[-1] in EOS:
                        finished.append(r)
                pos[r] += m + 1
                last[r] = token
                if hit:
                    hits.add(r)
                else:
                    self.gd.p[r].fill_(pos[r])
                    self.gd.bonus[r].fill_(last[r])
            with torch.cuda.device(1):
                self.featR_B.copy_(self.featR_A, non_blocking=True)
                for r in s:
                    self.ctx_pos[r].copy_(self.B[r].pos)
            # Never allow an old owner's deferred commit to overwrite a newly admitted prefix.
            for r in finished:
                del active[r]
            keep = set(active)
            ready = hits & keep
            previous_hits = hits & keep
            # Ensure wall intervals do not leave uncharged GPU work before admissions or end.
            if finished or not active:
                sync()
            # live is the set at step entry, before completed requests were removed.
            if len(live) == n:
                full_seconds += perf_counter() - start
                full_tokens += count
            if not active:
                ready.clear()
                previous_hits.clear()
                first = True
        return dict(requests=list(records.values()), full_tokens=full_tokens, full_seconds=full_seconds)


class SSD(Split):
    def prefix_visits(self):
        return self.cA.cs

    def _blocks_B(self, items, rs):
        states = self.eB.prelude_multi(items, feat_layers=self.fx.pre)
        for st, it, r in zip(states, items, rs):
            side = self.Y[r]
            side.ids.copy_(it[0])
            side.pos.copy_(it[1])
            side.preh.copy_(st["pre_h"])
            side.preb.copy_(st["pre_blocks"][0])
            for l in self.fx.pre:
                self.tapY[r][l].copy_(st["feat"][l])

    def recover(self, ix):
        gd = self.gd
        gd.span_n.zero_()
        drafts = gd.run().index_select(0, ix)
        ids = torch.cat((gd.bonus.index_select(0, ix)[:, None], drafts), 1)
        pos = gd.p.index_select(0, ix)[:, None] + torch.arange(self.k, device=ix.device)
        st = self.eB.prelude_multi(
            [(ids[i], pos[i], False, ix[i]) for i in range(len(ix))], feat_layers=self.fx.pre
        )
        bank = self.bank_y
        for name, v in (
            ("ids", ids),
            ("pos", pos),
            ("preh", torch.stack([s["pre_h"] for s in st])),
            ("preb", torch.stack([s["pre_blocks"][0] for s in st])),
        ):
            bank.side[name].index_copy_(0, ix, v)
        for l in self.fx.pre:
            bank.tap[l].index_copy_(0, ix, torch.stack([s["feat"][l] for s in st]))

    def prepare(self):
        super().prepare()
        with torch.cuda.device(0):
            self.out_core = {l: torch.zeros_like(self.bank_a.side["h1"]) for l in self.fx.core}
            self.pass1 = {}
            for width in range(1, self.n + 1):
                ix = torch.arange(width, device="cuda:0")
                self.pass1[width] = (ix, Graph(lambda ix=ix: self.first(ix)))

    def first(self, ix):
        bank = self.bank_a
        states, _ = bank.unpack(ix, self.k)
        for s in states:
            s.update(h=s["pre_h"], blocks=list(s["pre_blocks"]), pas=0, shadow=False)
        states = self.eA.core_multi(states, feat_layers=self.fx.core)
        for name, values in (
            ("h1", [s["h"] for s in states]),
            ("b1", [s["blocks"][1] for s in states]),
            ("b2", [s["blocks"][2] for s in states]),
        ):
            bank.side[name].index_copy_(0, ix, torch.stack(values))
        for l in self.fx.core:
            self.out_core[l].index_copy_(0, ix, torch.stack([s["feat"][l, 1] for s in states]))

    def _ship_sub(self, ready, graph):
        if not ready:
            return
        with torch.cuda.device(1):
            for dst, src in zip(self.pb, self.py):
                if dst is not None:
                    dst.copy_(src, non_blocking=True)
        with torch.cuda.device(0):
            for dst, src in zip(self.pa, self.pb):
                if dst is not None:
                    dst.copy_(src, non_blocking=True)
            ix, g = self.pass1[len(ready)]
            ix.copy_(torch.tensor(ready))
            g()
        with torch.cuda.device(1):
            for k in ("h1", "b1", "b2"):
                self.bank_b.side[k].copy_(self.bank_a.side[k], non_blocking=True)
            for l in self.fx.core:
                self.bank_b.tap[l, 1].copy_(self.out_core[l], non_blocking=True)
        with torch.cuda.device(0):
            graph()
            self.host_verdict[0].copy_(self.fin, non_blocking=True)
            self.host_verdict[1].copy_(self.idsA, non_blocking=True)
            self.done_a.record()
