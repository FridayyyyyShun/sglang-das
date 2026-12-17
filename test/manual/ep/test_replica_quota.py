"""Compare HIP partial-replica dispatch to a serial, integer CPU reference."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.eplb.replica_quota import make_replica_plan, redistribute_replicas


def reference(layout, ep, source, ids, valid):
    width = len(layout) // ep
    holders = [[] for _ in range(max(layout) + 1)]
    positions = [[] for _ in holders]
    out = ids.flatten().tolist()
    for i in range(ep):
        start = (i + source) % ep * width
        for p in range(start, start + width):
            holders[layout[p]].append(p)
    for i, p in enumerate(out[: 6 * valid]):
        if 0 <= p < len(layout):
            positions[layout[p]].append(i)
    load = [0] * ep
    counts = [0] * len(layout)
    for _ in range(3):
        for e, copies in sorted(enumerate(holders), key=lambda x: len(x[1])):
            # Assign one pair at a time to the lightest available holder.
            for p in copies:
                load[p // width] -= counts[p]
                counts[p] = 0
            for _ in positions[e]:
                p = min(copies, key=lambda slot: load[slot // width])
                load[p // width] += 1
                counts[p] += 1
    for e, copies in enumerate(holders):
        indices = iter(positions[e])
        for p in copies:
            for _ in range(counts[p]):
                out[next(indices)] = p
    return torch.tensor(out).view_as(ids), torch.tensor(counts)


def test_bad_layouts():
    for bad in (
        [0, 1, 2, 3, 4, 5, 6, 7] * 2,
        [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        list(range(16)),
    ):
        with pytest.raises(ValueError):
            make_replica_plan(torch.tensor([bad]), 8, 15, 0, "cpu")


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="needs HCU"
)
@pytest.mark.parametrize(
    "ep,extra,hot", [(8, 64, 9), (16, 96, 2), (32, 96, 1), (32, 96, 0)]
)
@pytest.mark.parametrize("rows,valid", [(1, 1), (192, 0), (192, 173), (512, 512)])
def test_replicas(ep, extra, hot, rows, valid):
    size = 384 + extra
    width = size // ep
    gen = torch.Generator().manual_seed(512 + rows + ep)
    layout = []
    # Identical prefix, partially replicated tail, 384 distinct IDs.
    for rank in range(ep):
        layout.extend(range(hot))
        layout.extend(
            hot + (rank * (width - hot) + i) % (384 - hot) for i in range(width - hot)
        )
    for source in (0, ep // 2, ep - 1):
        plan = make_replica_plan(torch.tensor([layout]), ep, 384, source, "cuda")[0]
        info = SimpleNamespace(
            replica_plan=plan, num_physical_experts=size, near_group_size=ep
        )
        x = torch.randint(
            size,
            (rows, 6),
            generator=gen,
            dtype=torch.int32 if source == 0 else torch.int64,
        )
        x[:, 0] = 0
        x[::3, 1] = -1
        x[::5, 4] = size
        if source:
            x[::2, 2] = 2**32 + 1
        expected, count = reference(layout, ep, source, x, valid)
        ids = x.cuda()
        v = torch.tensor([valid], device="cuda", dtype=torch.int32)
        counts = torch.ones(size, device="cuda", dtype=torch.int32)
        assert redistribute_replicas(ids, v, info, counts)
        torch.testing.assert_close(ids.cpu().long(), expected, rtol=0, atol=0)
        torch.testing.assert_close(counts.cpu().long(), count + 1, rtol=0, atol=0)
        again = x.cuda()
        assert not redistribute_replicas(again, None if valid == rows else v, info)
        assert torch.equal(ids, again)


def test_two_launcher_nodes_one_fabric(monkeypatch):
    from sglang.srt.eplb import expert_location as location

    moe = SimpleNamespace(
        ep_static_dispatch_policy="replica_quota",
        ep_dispatch_algorithm="static",
        moe_a2a_backend="megamoe",
        ep_join_mode=None,
    )
    monkeypatch.setattr(location, "get_exec", lambda: SimpleNamespace(moe=moe))
    parallel = SimpleNamespace(ep_size=32, nnodes=2)
    monkeypatch.setattr(location, "get_parallel", lambda: parallel)
    monkeypatch.setenv("DG_MEGA_PEER_MEMORY", "fabric")
    monkeypatch.setenv("MEGAMOE_DCU_PEER_MEMORY", "fabric")
    monkeypatch.delenv("ROCSHMEM_IPC_MNVL", raising=False)
    assert not location._prefer_same_node_experts()
    layout = torch.arange(480).remainder(384)[None, :]
    choices = location._compute_logical_to_all_physical_map(layout, 384, 32, 17)
    metadata = location.ExpertLocationMetadata._init_raw(32, layout, choices, 17)
    assert metadata.near_hot_slots == 0
    assert metadata.near_group_size == 32
    assert metadata.replica_plan is not None
    static = metadata.logical_to_rank_dispatch_physical_map
    assert torch.equal(layout[0][static], torch.arange(384)[None, :])
    parallel.nnodes = 1
    flat = location.ExpertLocationMetadata._init_raw(32, layout, choices, 17)
    assert torch.equal(metadata.replica_plan, flat.replica_plan)
    assert torch.equal(static, flat.logical_to_rank_dispatch_physical_map)


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="needs HCU"
)
def test_captured_dynamic_lengths_and_fallbacks():
    # Partial copies across two launcher halves. Change lengths and inputs
    # without changing the graph or using host-side routing decisions.
    layout = [i % 384 for i in range(480)]
    info = SimpleNamespace(
        replica_plan=make_replica_plan(torch.tensor([layout]), 32, 384, 17, "cuda")[0],
        num_physical_experts=480,
        near_group_size=32,
    )
    for rows, k in [(0, 6), (160, 3), (513, 6)]:
        ref = torch.zeros(rows, k, dtype=torch.int32, device="cuda")
        ids = ref.clone()
        assert not redistribute_replicas(ids, None, info)
        assert torch.equal(ids, ref)
    ids = torch.zeros(192, 6, dtype=torch.int32, device="cuda")
    valid = torch.zeros(1, dtype=torch.int32, device="cuda")
    counts = torch.zeros(480, dtype=torch.int32, device="cuda")
    assert redistribute_replicas(ids, valid, info, counts)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        redistribute_replicas(ids, valid, info, counts)
    for n in (192, 0, 35, 190, 1):
        x = torch.randint(
            480, (192, 6), dtype=torch.int32, generator=torch.Generator().manual_seed(n)
        )
        x[:, 0] = 0
        x[::4, 1] = -1
        expected, c = reference(layout, 32, 17, x, n)
        ids.copy_(x)
        valid.fill_(n)
        counts.zero_()
        graph.replay()
        assert torch.equal(ids.cpu().long(), expected)
        assert torch.equal(counts.cpu().long(), c)


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="needs HCU"
)
def test_irregular_copy_counts():
    # Non-powers of two need inactive shuffle lanes to relay values.
    # Keep several distinct subgroup sizes in each schedule.
    ep = 32
    layout = list(range(384))
    rows = [layout[i * 12 : (i + 1) * 12] for i in range(32)]
    expert = 0
    for sizes in [(3, 5, 7, 9, 13), (11, 13, 9, 3), (17, 15, 3)]:
        start = 0
        for size in sizes:
            base_rank = (start + size + 3) % ep
            logical = base_rank * 12 + expert % 12
            for rank in range(start, start + size - 1):
                rows[rank].append(logical)
            start += size - 1
            expert += 1
        assert start == 32
    layout = sum(rows, [])
    gen = torch.Generator().manual_seed(306)
    for source in (0, 11, 29):
        plan = make_replica_plan(torch.tensor([layout]), ep, 384, source, "cuda")[0]
        info = SimpleNamespace(
            replica_plan=plan, num_physical_experts=480, near_group_size=ep
        )
        x = torch.randint(480, (192, 6), generator=gen, dtype=torch.int32)
        x[:, :4] = torch.randint(32, (192, 4), generator=gen) * 15 + torch.randint(
            12, 15, (192, 4), generator=gen
        )
        expected, c = reference(layout, ep, source, x, 192)
        ids = x.cuda()
        counts = torch.zeros(480, device="cuda", dtype=torch.int32)
        assert redistribute_replicas(ids, None, info, counts)
        assert torch.equal(ids.cpu().long(), expected)
        assert torch.equal(counts.cpu().long(), c)


@pytest.mark.parametrize("policy", ["quota", "near", "static"])
def test_capture_count_buffer(monkeypatch, policy):
    from sglang.srt.eplb import expert_distribution as dist

    obj = object.__new__(dist._ExpertDistributionRecorderReal)
    obj._expert_location_metadata = SimpleNamespace(
        replica_plan=object() if policy == "quota" else None,
        near_hot_slots=int(policy == "near"),
    )
    obj._current_debug_name = SimpleNamespace(value="unit")
    obj._accumulator = SimpleNamespace(get_single_pass_gatherer_key=lambda name: name)
    gatherer = object.__new__(dist._SelectExpertsSinglePassGatherer)
    gatherer._data = torch.arange(12).reshape(3, 4)
    obj._single_pass_gatherers = {"unit": gatherer}
    obj._disable_all = obj._recording = obj._record_current_pass = False
    capturing = prefill_only = False
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda: SimpleNamespace(is_current_stream_capturing=lambda: capturing),
    )
    monkeypatch.setattr(
        dist, "megamoe_prefill_only_recorder_enabled", lambda: prefill_only
    )
    assert obj.get_current_pass_count_buffer(1) is None
    capturing = True
    for obj._recording in (False, True):
        buf = obj.get_current_pass_count_buffer(1)
        if policy == "static":
            assert buf is None
        else:
            assert buf.data_ptr() == gatherer._data[1].data_ptr()
    prefill_only = True
    assert obj.get_current_pass_count_buffer(1) is None
    obj._record_current_pass = True
    assert (
        obj.get_current_pass_count_buffer(1).data_ptr() == gatherer._data[1].data_ptr()
    )
    with obj.disable_this_region():
        assert obj.get_current_pass_count_buffer(1) is None
    obj._single_pass_gatherers["unit"] = None
    assert obj.get_current_pass_count_buffer(1) is None
