"""Balance local decode assignments over identical leading slots on every EP rank.

The fixed routes define a lower bound on the peak. Fill the lowest ranks up
to the highest affordable integer level, then spread the remainder in cyclic
source order. There is no inter-rank collective, including for empty inputs.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.eplb import NEAR_EP_SIZES
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.runtime_context import get_parallel


@triton.jit
def _redistribute_and_record(
    ids,
    valid_rows,
    hist_out,
    n,
    source,
    EP: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    LG: tl.constexpr,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_VALID: tl.constexpr,
    DO_HIST: tl.constexpr,
    COST: tl.constexpr = 0,
):
    i = tl.arange(0, BLOCK)
    pid = tl.load(ids + i, i < n, other=-1).to(tl.int32)
    valid = (i < n) & (pid >= 0) & (pid < EP * WIDTH)
    if HAS_VALID:
        valid = valid & ((i // K) < tl.load(valid_rows))
    hot = valid & ((pid % WIDTH) < H)
    cold = valid & (~hot)
    # Rotate destination rank order starting from source_rank to preserve locality & break ties evenly.
    r = tl.arange(0, EP)
    rank = (pid // WIDTH + EP - source) % EP
    hist = tl.histogram(tl.where(cold, rank, 0), EP)
    cnt = hist - tl.where(r == 0, tl.sum((~cold).to(tl.int32), 0), 0)
    total = tl.sum(valid.to(tl.int32), 0)
    # Add virtual load only while choosing quotas. Neither the tokens nor
    # the physical counts contain this cost. A flat fabric has no penalty.
    if EP > GROUP_SIZE and COST > 0:
        remote = ((r + source) % EP) // GROUP_SIZE != source // GROUP_SIZE
        # Normalize the remote penalty to 32 requests x 6 positions x top-6.
        penalty = (total * COST + 576) // 1152
        cnt += tl.where(remote, penalty, 0)
        total += (EP - GROUP_SIZE) * penalty
    lo = total * 0
    hi = total // EP + 1
    # At most 512 x 6 assignments per source, so ten bisections suffice.
    for _ in tl.static_range(10):
        mid = (lo + hi) // 2
        ok = tl.sum(tl.maximum(mid, cnt), 0) <= total
        lo = tl.where(ok, mid, lo)
        hi = tl.where(ok, hi, mid)
    filled = tl.maximum(cnt, lo)
    remaining = total - tl.sum(filled, 0)
    can_add = cnt <= lo
    extra = can_add & (tl.cumsum(can_add.to(tl.int32), 0) <= remaining)
    quota = filled - cnt + extra.to(tl.int32)
    end = tl.cumsum(quota, 0)
    pos = tl.cumsum(hot.to(tl.int32), 0) - 1
    dest = tl.full((BLOCK,), 0, tl.int32)
    for j in tl.static_range(LG):
        step = (EP // 2) >> j
        boundary = tl.gather(end, dest + step - 1, axis=0)
        dest += tl.where(pos >= boundary, step, 0)
    new_pid = ((dest + source) % EP) * WIDTH + (pid % WIDTH)
    tl.store(ids + i, new_pid, hot)
    if DO_HIST:
        final_pid = tl.where(hot, new_pid, pid)
        tl.atomic_add(hist_out + tl.where(valid, final_pid, 0), 1, valid, sem="relaxed")


def redistribute(
    ids: torch.Tensor,
    valid_rows: Optional[torch.Tensor],
    info: ExpertLocationDispatchInfo,
    counts: Optional[torch.Tensor] = None,
) -> bool:
    """Remap physical IDs in place. True means that counts were already recorded."""
    if getattr(info, "replica_plan", None) is not None:
        from sglang.srt.eplb.replica_quota import redistribute_replicas

        return redistribute_replicas(ids, valid_rows, info, counts)

    # Keep the static assignment for drafts, large prefill batches and empty ranks.
    if (
        not info.near_hot_slots
        or ids.ndim != 2
        or ids.shape[1] != 6
        or not 0 < ids.shape[0] <= 512
        or not ids.is_cuda
        or not ids.is_contiguous()
        or ids.dtype not in (torch.int32, torch.int64)
    ):
        return False

    ep = get_parallel().moe_ep_size
    group_size = info.near_group_size
    if (
        ep not in NEAR_EP_SIZES
        or info.num_physical_experts % ep
        or group_size <= 0
        or ep % group_size
    ):
        raise ValueError(
            f"Invalid near layout: EP={ep}, physical experts={info.num_physical_experts}, "
            f"locality group size={group_size}"
        )
    record_counts = (
        counts is not None
        and counts.device == ids.device
        and counts.dtype == torch.int32
        and counts.numel() == info.num_physical_experts
        and counts.is_contiguous()
    )
    _redistribute_and_record[(1,)](
        ids,
        ids if valid_rows is None else valid_rows,
        counts if record_counts else ids,
        ids.numel(),
        info.source_rank,
        EP=ep,
        GROUP_SIZE=group_size,
        LG=ep.bit_length() - 1,
        WIDTH=info.num_physical_experts // ep,
        H=info.near_hot_slots,
        K=6,
        BLOCK=max(64, triton.next_power_of_2(ids.numel())),
        HAS_VALID=valid_rows is not None,
        DO_HIST=record_counts,
        COST=70,
        num_warps=4 if ep == 8 else 1,
    )
    return record_counts


@triton.jit
def _count(ids, out, n, width: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    e = tl.load(ids + off, off < n, other=-1).to(tl.int32)
    tl.atomic_add(
        out + tl.where((e >= 0) & (e < width), e, 0),
        1,
        (e >= 0) & (e < width),
        sem="relaxed",
    )


def record(ids: torch.Tensor, out: torch.Tensor) -> None:
    """Count the final in-range physical IDs on the unfused recorder path."""
    if ids.numel():
        _count[(triton.cdiv(ids.numel(), 256),)](
            ids.contiguous(), out, ids.numel(), out.numel(), 256, num_warps=4
        )
