"""2DSD Stage 2b. A request owns one tree, with GPU calls combined across trees."""

import torch

from .backend import TreeEngine as TreeEngine
from .looped_2d_finalized import FinalizedTreeExecutor as Tree


class Adapter:
    input_format = "loop-context"

    def reset(self):
        pass


class Session:
    def __init__(self, lane, ids, limit, stoppers):
        self.lane = lane
        self.exec = Tree(lane, Adapter(), stage="stage2b", k=8, d1=1, d2=2, keep_per_call=False)
        self.gen = self.exec._generate(ids, limit, stoppers, None)
        self.result = None
        self.advance(None)

    def advance(self, result):
        try:
            self.event = self.gen.send(result)
        except StopIteration as stop:
            self.result = stop.value
            self.event = ("done",)
            self.exec._reset_candidates()
            self.exec.prefix_features = None


def step(engine, sessions):
    """One real target tick per local request. Combine all pending draft leaves before it."""
    pending = [s for s in sessions if s.event[0] == "draft"]
    if pending:
        rows = [(s.lane, req) for s in pending for req in s.event[1]]
        result = engine.fast.draw(engine, rows)
        off = 0
        for s in pending:
            n = len(s.event[1])
            s.advance(result[off : off + n])
            off += n
    assert all(s.event[0] == "target" for s in sessions)
    items = [(s.lane, *s.event[1:]) for s in sessions]
    predictions = engine.a.fused(items)
    begin = 0
    for s, (lane, ids, loops) in zip(sessions, items):
        end = begin + len(ids)
        pred = predictions[begin:end]
        s.advance((list(range(len(ids))), torch.tensor(pred), None))
        begin = end
