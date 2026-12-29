# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
# Modified by RelayLoop for standalone batched inference with configurable loop depth.
"""Worker-local target/drafter buffers and captured graphs for batch-one 2DSD."""

from contextlib import contextmanager


@contextmanager
def capture_graph(graph, device, *, stream=None, pool=None):
    """Restore the caller's stream even if PyTorch raises while ending a capture."""
    import torch

    with (
        torch.cuda.stream(torch.cuda.current_stream(device)),
        torch.cuda.graph(graph, stream=stream, pool=pool),
    ):
        yield
