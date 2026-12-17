# Partial-replica quotas for HCU MegaMoE

`replica_quota` is an opt-in dispatch policy for a fixed expert layout.
Each source rank can use every copy of a routed expert, including copies
present on only a subset of ranks. The router still selects the same
logical experts in the same Top-K order. Only physical slot IDs change.

## Using the policy

Pass the following options with your existing HCU MegaMoE arguments.
The example assumes 384 logical experts and EP32 with 15 slots per rank.

```sh
export SGLANG_HCU_MEGA_MOE_RUNTIME=deep_gemm
export DG_MEGA_PEER_MEMORY=fabric
# Append to the existing launch command on every rank
# --moe-a2a-backend megamoe --ep 32
# --ep-num-redundant-experts 96
# --ep-dispatch-algorithm static --ep-static-dispatch-policy replica_quota
# --init-expert-location /path/to/physical_layout.pt
```

Use a trusted layout with an integer `physical_to_logical_map` of shape
`[num_layers, num_logical_experts + ep_num_redundant_experts]`. The second
axis is in rank-major order. For every layer, all logical experts must
be represented and each rank may hold an expert at most once.
For example, save a validated placement with
`torch.save({"physical_to_logical_map": layout.cpu().long()}, path)`.
A replicated prefix is optional.

The policy supports HCU wave64, EP8/16/32, even rank widths, at most 512
physical slots and 1–96 extra slots per layer. Use a fixed placement without
`--enable-eplb`. The number of launcher nodes may exceed one when all ranks
are in the same flat fabric domain. Verify physical connectivity and the
runtime's peer-memory mode before launch. Multiple launcher nodes with
ordinary IPC are rejected. For single-node IPC keep the normal IPC setting.
The policy adds no new cross-rank collective. Remote accesses and
synchronization in MegaMoE still cost time.

The device kernel operates on contiguous int32/int64 Top-6 IDs with 1–512
rows, after static remapping, without fused shared slots. With a valid-row
count, only the active prefix is updated and counted. Unsupported ID shapes
such as Top-3 draft steps keep the initial static assignment. This is a
shape guard and can include small prefill batches. To disable the policy,
restart with `locality_fair` on the same layout.

## Algorithm

1. At initialization, build per-layer lists of replica holders. Order
   experts by increasing number of copies and then logical ID. Experts
   with disjoint holder sets can be processed concurrently while preserving
   the order at each destination. Rotate holder order by source rank.
2. For each invocation, count the valid single-copy load per destination
   and the demand per replicated expert. For each replicated expert, remove
   its previous assignment and water-fill its holders at an integer level.
   Assign the remainder in rotated holder order. Stop after three passes
   or when unchanged.
3. Find the stable ordinal of each occurrence in the flattened local ID
   tensor. Use inclusive quota prefixes to pick its physical slot. The
   destination histogram can be fused into this last step.

This is a local heuristic. A hot expert with too few holders can still
overload a rank. Compare the peak task count and the peak per-rank sum of
rounded-up GEMM tile counts, remote traffic, the routing kernel and service
latency on representative traffic. For correctness, compare logical IDs
elementwise and run the model with identical weights, scales and inputs.
See `test/manual/ep/test_replica_quota.py` for CPU-reference comparisons
and graph replay checks on a single device.

## Captured per-pass counters

For supported Top-6 shapes, both Near and replica quotas use the active
row count for fused per-pass histograms during graph replay, including
graphs captured outside a recording window. This matches the MegaMoE
preprocess mask. With 192 rows per source, Top-6 and 40 layers, 8 full
source ranks contribute 368640 pairs per pass. Each missing row removes
240 pairs. A graph of the same shape can therefore have different totals.
Other dispatch policies or fallback shapes may count padded IDs in the
ordinary hook. Compare counters on a matched set of active rows. Keep
the same placement throughout a per-pass dump and align all files by
global source rank and forward pass ID.
