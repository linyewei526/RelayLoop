"""2DSD Stage 2b. A request owns one tree, with GPU calls combined across trees."""

from ..config import S
from .looped_2d_finalized import FinalizedTreeExecutor as Tree


class Adapter:
    input_format = "loop-context"

    def reset(self):
        pass


class Session:
    def __init__(self, lane, ids, limit, stoppers):
        self.lane = lane
        self.exec = Tree(lane, Adapter(), stage="stage2b", k=8, d1=S, d2=S + 1, keep_per_call=False)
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

    @property
    def out(self):
        return self.exec.output

    @property
    def done(self):
        return self.result is not None
