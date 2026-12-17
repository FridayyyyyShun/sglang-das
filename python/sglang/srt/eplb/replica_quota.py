"""Deterministic decode quotas for partially replicated fixed expert layouts.

Prepare one schedule per layer and source, outside graph capture. No host
routing, cross-source synchronization or counted padding during replay.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import Optional

import torch

_MAX_SLOTS = 512
_MAX_GROUPS = 96
_MAX_EDGES = 2 * _MAX_GROUPS
_WAVE = 64


def _schedule(layer: list[int], ep: int, logical: int, source: int):
    width = len(layer) // ep
    holders = [[] for _ in range(logical)]
    for slot, expert in enumerate(layer):
        if not isinstance(expert, int) or not 0 <= expert < logical:
            raise ValueError("Invalid logical expert ID in replica_quota layout")
        if holders[expert] and holders[expert][-1] // width == slot // width:
            raise ValueError("Duplicate logical expert on one EP rank")
        holders[expert].append(slot)
    if not all(holders):
        raise ValueError("Every logical expert must have a physical slot")

    # Slot -> group, group -> (edge start, length), edge -> physical slot.
    # Singletons keep their already chosen physical ID.
    groups = [-1] * _MAX_SLOTS
    bounds = [0] * _MAX_GROUPS
    edges = [-1] * _MAX_EDGES
    stages = defaultdict(list)
    busy_until = [0] * ep
    edge = 0
    multiple = sorted((h for h in holders if len(h) > 1), key=len)
    for group, copies in enumerate(multiple):
        copies.sort(key=lambda p: (p // width - source) % ep)
        # Only disjoint sets of ranks may run concurrently. The order
        # seen by each rank is still (copy count, logical ID).
        stage = max(busy_until[p // width] for p in copies)
        shift = (len(copies) - 1).bit_length()
        bounds[group] = (edge << 8) | len(copies)
        tasks = []
        for slot in copies:
            rank = slot // width
            busy_until[rank] = stage + 1
            edges[edge] = slot
            groups[slot] = group
            # Edge [0,191], group [0,95], rank [0,31], log2 span [1,5].
            tasks.append(edge | (group << 8) | (rank << 16) | (shift << 24))
            edge += 1
        stages[stage].append(tasks + [-1] * ((1 << shift) - len(tasks)))

    result = groups + bounds + edges
    for step in range(len(stages)):
        # Pack largest subgroups first to align shuffle boundaries.
        row = []
        for tasks in sorted(stages[step], key=len, reverse=True):
            row.extend(tasks)
        assert len(row) <= _WAVE
        result.extend(row + [-1] * (_WAVE - len(row)))
    return result


def make_replica_plan(
    mapping: torch.Tensor, ep: int, logical: int, source: int, device
):
    layers, physical = mapping.shape
    if (
        ep not in (8, 16, 32)
        or not 0 <= source < ep
        or logical <= 0
        or not layers
        or physical % ep
        or physical > _MAX_SLOTS
        or not 1 <= physical - logical <= _MAX_GROUPS
    ):
        raise ValueError(
            "replica_quota requires EP8/16/32, at most 512 physical slots, "
            "1 to 96 redundant slots and equal slots per rank"
        )
    plans = [_schedule(row, ep, logical, source) for row in mapping.tolist()]
    # A fixed stride makes a layer update safe for already captured graphs.
    # One stage or fewer per replicated expert, including all padding.
    stride = _MAX_SLOTS + _MAX_GROUPS + _MAX_EDGES + _MAX_GROUPS * _WAVE
    return torch.tensor(
        [p + [-1] * (stride - len(p)) for p in plans], dtype=torch.int32, device=device
    )


@lru_cache(maxsize=1)
def _module():
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "replica_quota",
        cuda_files=["moe/replica_quota.cuh"],
        cuda_wrappers=[("run", "ReplicaQuota::run")],
    )


def redistribute_replicas(
    ids: torch.Tensor,
    valid_rows: Optional[torch.Tensor],
    info,
    counts: Optional[torch.Tensor] = None,
) -> bool:
    """Remap valid physical IDs in place, returning whether counts were fused."""
    if (
        ids.ndim != 2
        or ids.shape[1] != 6
        or not 0 < ids.shape[0] <= 512
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_cuda
        or not ids.is_contiguous()
    ):
        return False
    if valid_rows is not None and (
        valid_rows.device != ids.device
        or valid_rows.dtype != torch.int32
        or valid_rows.numel() != 1
    ):
        raise ValueError("Expected a single device int32 valid-row count")
    record = (
        counts is not None
        and counts.dtype == torch.int32
        and counts.device == ids.device
        and counts.numel() == info.num_physical_experts
        and counts.is_contiguous()
    )
    plan = info.replica_plan
    _module().run(
        ids,
        plan,
        valid_rows.reshape(1) if valid_rows is not None else plan[:0],
        counts.view(-1) if record else plan[:0],
        info.num_physical_experts,
        info.near_group_size,
    )
    return record
