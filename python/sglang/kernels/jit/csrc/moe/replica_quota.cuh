// Deterministic replica selection for HCU Top-6 decode, using one local CTA.
// The immutable schedule is built by srt/eplb/replica_quota.py.
#pragma once
#ifndef USE_ROCM
#error "replica_quota requires HIP wave64"
#endif
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>

namespace sglang {
namespace replica_quota {
constexpr int kSlots = 512;
constexpr int kGroups = 96;
constexpr int kEdges = 2 * kGroups;
constexpr int kHeader = kSlots + kGroups + kEdges;
constexpr int kThreads = 1024;
constexpr int kPairs = 512 * 6;

template <typename Id>
__global__ __launch_bounds__(kThreads) void route(Id* ids, const int* plan, const int* valid_rows,
                                                  int* counts, int slots, int width, int stages, int rows) {
  // One lane per scheduled copy. Within one stage each destination
  // participates at most once, so the quota update needs no atomics.
  __shared__ int load[32], mass[kGroups], quota[kEdges], group_of[kSlots];
  __shared__ int bounds[kGroups], owners[kEdges], offsets[kGroups][64];
  __shared__ uint16_t within[kPairs];
  int t = threadIdx.x;
  int lane = t % 64;
  int wave = t / 64;
  int n = 6 * (valid_rows ? max(0, min(rows, *valid_rows)) : rows);
  int chunks = (n + 63) / 64;
  for (int i = t; i < slots; i += kThreads) group_of[i] = plan[i];
  if (t < 32) load[t] = 0;
  if (t < kGroups) {
    mass[t] = 0;
    bounds[t] = plan[kSlots + t];
  }
  if (t < kEdges) {
    owners[t] = plan[kSlots + kGroups + t];
    quota[t] = 0;
  }
  for (int i = t; i < kGroups * 64; i += kThreads) offsets[i / 64][i % 64] = 0;
  __syncthreads();

  // Counting is commutative. The position of a pair, however, must not
  // depend on which lane wins an atomic. Count earlier equal keys in the
  // same 64-pair chunk, then add the exclusive prefix of earlier chunks.
  const uint64_t lower = (1ull << lane) - 1;
  for (int chunk = wave; chunk < chunks; chunk += kThreads / 64) {
    int i = chunk * 64 + lane;
    Id slot = i < n ? ids[i] : -1;
    bool valid = slot >= 0 && slot < slots;
    int g = valid ? group_of[slot] : -1;
    if (valid && g < 0) atomicAdd(&load[slot / width], 1);
    uint64_t eq = __ballot(g >= 0);
#pragma unroll
    for (int b = 0; b < 7; ++b) {
      bool bit = g & (1 << b);
      uint64_t ones = __ballot(bit);
      eq &= bit ? ones : ~ones;
    }
    if (g >= 0) {
      int earlier = __popcll(eq & lower);
      within[i] = earlier;
      if (earlier == 0) {
        int size = __popcll(eq);
        offsets[g][chunk] = size;
        atomicAdd(&mass[g], size);
      }
    }
  }
  __syncthreads();

  if (wave == 0) {
    // Removing an already overfull destination decreases the water level.
    // When none are overfull, use the integer quotient and issue the
    // remainder in source-rotated order. The final sum is exactly mass[g].
    // For 0<=a<=3072 and 1<=b<=32 the upward rounding error in
    // a * ceil(2^17 / b) / 2^17 is below 1/32, so the floor is exact.
    const int inverse = ((1 << 17) + lane) / (lane + 1);
    for (int pass = 0; pass < 3; ++pass) {
      bool changed = false;
      int pending = plan[kHeader + lane];
      for (int s = 0; s < stages; ++s) {
        int code = pending;
        pending = plan[kHeader + 64 * min(s + 1, stages - 1) + lane];
        if (!__ballot(code >= 0)) break;
        int edge = code >= 0 ? code & 255 : 0;
        int group = code >= 0 ? (code >> 8) & 255 : 0;
        int rank = code >= 0 ? (code >> 16) & 255 : 0;
        int span = code >= 0 ? 1 << (code >> 24) : 1;
        uint64_t subgroup = ((1ull << span) - 1) << (lane & -span);
        int old = code >= 0 ? quota[edge] : 0;
        int base = code >= 0 ? load[rank] - old : 0;
        int amount = code >= 0 ? mass[group] : 0;
        bool active = amount > 0;
        int level, remainder;
        uint64_t members;
        do {
          members = __ballot(active) & subgroup;
          // Padded lanes also relay partial sums. A three-copy group,
          // for example, needs the fourth lane to relay the third value
          // to lane one in the second butterfly step.
          int partial = active ? base : 0;
          int sum = 0;
          // ds_swizzle bit mode: ((lane & 31) | 0) ^ distance.
          partial += __builtin_amdgcn_ds_swizzle(partial, 31 | (1 << 10));
          if (span == 2) sum = partial;
          partial += __builtin_amdgcn_ds_swizzle(partial, 31 | (2 << 10));
          if (span == 4) sum = partial;
          partial += __builtin_amdgcn_ds_swizzle(partial, 31 | (4 << 10));
          if (span == 8) sum = partial;
          partial += __builtin_amdgcn_ds_swizzle(partial, 31 | (8 << 10));
          if (span == 16) sum = partial;
          partial += __builtin_amdgcn_ds_swizzle(partial, 31 | (16 << 10));
          if (span == 32) sum = partial;
          int count = max(1, __popcll(members));
          int mul = __shfl(inverse, count - 1, 64);
          level = ((sum + amount) * mul) >> 17;
          remainder = sum + amount - count * level;
          bool remove = active && base > level;
          active = active && !remove;
          if (!__ballot(remove)) break;
        } while (true);
        int next = active ? level - base + int(__popcll(members & lower) < remainder) : 0;
        if (code >= 0) {
          load[rank] = base + next;
          quota[edge] = next;
        }
        changed |= old != next;
        // One wave owns these LDS arrays throughout this phase.
        __builtin_amdgcn_wave_barrier();
      }
      if (!__ballot(changed)) break;
    }
  } else {
    for (int g = wave - 1; g < kGroups; g += kThreads / 64 - 1) {
      if (mass[g] == 0) continue;
      int count = offsets[g][lane];
      int scan = count;
#pragma unroll
      for (int j = 1; j < 64; j <<= 1) {
        int prev = __shfl_up(scan, j, 64);
        if (lane >= j) scan += prev;
      }
      offsets[g][lane] = scan - count;
    }
  }
  __syncthreads();

  // In-place inclusive prefix on disjoint edge segments.
  if (t < kGroups && mass[t]) {
    int first = bounds[t] >> 8;
    int end = first + (bounds[t] & 255);
    int sum = 0;
    for (int i = first; i < end; ++i) {
      sum += quota[i];
      quota[i] = sum;
    }
  }
  __syncthreads();

  for (int i = t; i < n; i += kThreads) {
    Id slot = ids[i];
    if (slot < 0 || slot >= slots) continue;
    int g = group_of[slot];
    if (g >= 0) {
      int ordinal = offsets[g][i / 64] + within[i];
      int first = bounds[g] >> 8;
      int end = first + (bounds[g] & 255);
      int lo = first;
#pragma unroll
      for (int step = 16; step > 0; step >>= 1) {
        int mid = lo + step;
        if (mid < end && quota[mid - 1] <= ordinal) lo = mid;
      }
      slot = owners[lo];
      ids[i] = slot;
    }
    if (counts) atomicAdd(&counts[slot], 1);
  }
}
}  // namespace replica_quota

struct ReplicaQuota {
  static void run(tvm::ffi::TensorView ids, tvm::ffi::TensorView plan, tvm::ffi::TensorView valid,
                  tvm::ffi::TensorView counts, int64_t slots, int64_t ep) {
    using namespace host;
    using namespace replica_quota;
    auto rows = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto type = SymbolicDType{};
    TensorMatcher({rows, 6}).with_dtype<int32_t, int64_t>(type).with_device(device).verify(ids);
    auto size = SymbolicSize{"plan size"};
    TensorMatcher({size}).with_dtype<int32_t>().with_device(device).verify(plan);
    auto n = SymbolicSize{"valid size"};
    auto c = SymbolicSize{"counts size"};
    TensorMatcher({n}).with_dtype<int32_t>().with_device(device).verify(valid);
    TensorMatcher({c}).with_dtype<int32_t>().with_device(device).verify(counts);
    int64_t tail = size.unwrap() - kHeader;
    RuntimeCheck(rows.unwrap() > 0 && rows.unwrap() <= 512 && (ep == 8 || ep == 16 || ep == 32) &&
                     slots > 0 && slots <= kSlots && slots % ep == 0 && tail > 0 && tail % 64 == 0 &&
                     tail <= kGroups * 64 && n.unwrap() <= 1 && (c.unwrap() == 0 || c.unwrap() == slots),
                 "Invalid replica quota dispatch arguments");
    auto launch = [&]<typename Id>() {
      LaunchKernel(1, kThreads, device.unwrap())(
          route<Id>, static_cast<Id*>(ids.data_ptr()), static_cast<const int*>(plan.data_ptr()),
          n.unwrap() ? static_cast<const int*>(valid.data_ptr()) : nullptr,
          c.unwrap() ? static_cast<int*>(counts.data_ptr()) : nullptr, int(slots), int(slots / ep),
          int(tail / 64), int(rows.unwrap()));
    };
    if (type.is_type<int32_t>())
      launch.template operator()<int32_t>();
    else
      launch.template operator()<int64_t>();
  }
};
}  // namespace sglang
