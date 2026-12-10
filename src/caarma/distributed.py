"""Communication hooks for DDP training."""

from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook


def _resolve_bucket(destination, source):
    try:
        destination.set_result(source.value())
    except Exception as error:
        destination.set_exception(error)


class DeferredBucketAllReduce:
    """Start gradient reductions after the backward pass's SyncBatchNorm collectives.

    With a dynamic graph, a rank can finish an early gradient bucket while a peer is
    still computing SyncBatchNorm input gradients. Both use the default process group.
    Waiting for the last DDP bucket keeps their order consistent while using PyTorch's
    standard averaged reduction for every bucket.
    """

    def __init__(self):
        self.pending: list[tuple[dist.GradBucket, torch.futures.Future[torch.Tensor]]] = []

    @staticmethod
    def reduce(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
        if bucket.is_last():
            pending, state.pending = state.pending, []
            for ready_bucket, future in pending:
                allreduce_hook(None, ready_bucket).add_done_callback(partial(_resolve_bucket, future))
            return allreduce_hook(None, bucket)

        device = bucket.buffer().device
        result = torch.futures.Future(devices=[device] if device.type == "cuda" else None)
        state.pending.append((bucket, result))
        return result
