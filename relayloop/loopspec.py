"""Greedy LoopSpec, Algorithm 1. One tree per live sequence; edges cost 1 or 2 ticks."""

from dataclasses import dataclass


@dataclass(slots=True)
class Node:
    slot: int
    token: int
    parent: object
    position: int
    depth: int = 0
    first: object = None
    prediction: object = None


class Tree:
    def __init__(self, index, row, first, limit, net):
        self.index = index
        self.row = row
        self.limit = limit
        self.eos = net.eos
        self.R = net.R
        self.out = [first]
        self.prefix_length = len(row["ids"])
        self.fixed, self.free = net.space(index)
        self.nodes = {}
        self.root = self.spawn(first, None)

    @property
    def done(self):
        return len(self.out) >= self.limit or self.out[-1] in self.eos

    def spawn(self, tok, parent):
        assert tok is not None
        slot = self.free.pop()
        pos = self.prefix_length if parent is None else self.nodes[parent].position + 1
        self.nodes[slot] = Node(slot, tok, parent, pos)
        return slot

    def advance(self):
        # Argmax distributions are point masses. q2 - q1 only has mass on a disagreement.
        root = self.nodes[self.root]
        for z in self.nodes.values():
            z.depth += 1
        commit = None
        if root.depth == self.R:
            tok = root.prediction
            self.out.append(tok)
            commit = (self.index, root.slot, self.prefix_length)
            self.prefix_length += 1
            if self.done:
                return commit
            # Parents are inserted before children. Prune before allocating new slots.
            keep = {}
            for slot, z in self.nodes.items():
                if z.parent == root.slot and z.token == tok:
                    z.parent = None
                    self.root = slot
                    keep[slot] = z
                elif z.parent in keep:
                    keep[slot] = z
                else:
                    self.free.append(slot)
            self.nodes = keep
            if not keep:
                self.root = self.spawn(tok, None)
                return commit
        for z in tuple(self.nodes.values()):
            if z.depth == 1:
                z.first = z.prediction
                self.spawn(z.first, z.slot)
            elif z.depth == 2 and z.first != z.prediction:
                self.spawn(z.prediction, z.slot)
        return commit


def step(net, active):
    group = [(l, z) for l in active.values() for z in l.nodes.values()]
    readouts = [pair for pair in group if pair[1].depth + 1 in (1, 2, net.R)]
    pred = net.forward_rows(group, readouts)
    for (_, z), tok in zip(readouts, pred, strict=True):
        z.prediction = tok
    moves = [m for l in active.values() if (m := l.advance()) is not None and not l.done]
    if moves:
        net.commit(moves)
