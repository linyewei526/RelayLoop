import torch


def pad_chunk(ids, s, mult=64):
    """Prefill chunk ids (positions s ..) padded to a multiple of `mult` rows by repeating the last token, so the
    compiled pieces see a handful of row counts instead of one per prompt length. The padded rows sit at positions
    after the prompt: nothing reads them before decoding overwrites them (attention and the short convs only look
    backwards, the drafter masks positions past the block). Returns (ids, pos, real row count)."""
    n = ids.shape[0]
    m = -(-n // mult) * mult
    if m > n:
        ids = torch.cat([ids, ids[-1:].expand(m - n)])
    return ids, torch.arange(s, s + m, device=ids.device), n


class Graph:
    """Capture fn() once (after warmup) and replay it."""

    def __init__(self, fn, warm=2):
        self.fn = fn
        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(warm):
                    fn()
            torch.cuda.current_stream().wait_stream(s)
            self.g = torch.cuda.CUDAGraph()
            # explicit capture stream on the current device: the default capture stream is created once, on
            # whichever device was current at first use
            with torch.cuda.graph(self.g, stream=s):
                self.out = fn()
        torch.cuda.synchronize()

    def __call__(self):
        self.g.replay()
        return self.out


"""Private scratch for serial width variants. Publication buffers live outside the graph."""

pools = {}


class Stage:
    def __init__(self, fn, warm=2):
        dev = torch.cuda.current_device()
        if dev not in pools:
            pools[dev] = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(warm):
                fn()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pools[dev], stream=stream):
            result = fn()
        if result is not None:
            raise RuntimeError("Stage graphs must publish into persistent buffers")
        stream.synchronize()

    def __call__(self):
        self.graph.replay()
