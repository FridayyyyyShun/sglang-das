# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""gfx938 smoke tests for SGLang's native FP8 paged and ragged adapters.

Uses the preparation/layout contract from LightOp ca46ae5. Run on gfx938 with
the matching LightOp extension; this does not start or modify a model server.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_hcu_ci

register_hcu_ci(est_time=10, suite="stage-b-test-1-hcu-small")


def has_gfx938():
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    )


@unittest.skipUnless(has_gfx938(), "native E4M3FN Indexer requires gfx938")
class TestNativeFP8Indexer(unittest.TestCase):
    def test_paged_and_ragged_scores_match_dequantized_reference(self):
        from sglang.kernels.ops.attention.dsv4.lightop_indexer import (
            mqa_logits_native_chunk,
            paged_mqa_logits_native,
        )

        from lightop.attention import (
            dsv41_gather_index_k_fp8,
            dsv41_indexer_rope_fp8,
        )

        for heads in (16, 32, 64):
            with self.subTest(heads=heads):
                torch.manual_seed(heads)
                q = torch.randn(3, heads, 128, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(128, 1, 128, device="cuda", dtype=torch.bfloat16)
                raw = torch.randn(3, heads, device="cuda", dtype=torch.bfloat16)
                phase = torch.randn(128, 32, device="cuda")
                frequencies = torch.polar(torch.ones_like(phase), phase)
                key_pos = torch.arange(128, device="cuda", dtype=torch.int64)
                query_pos = key_pos[-3:].contiguous()
                slots = key_pos + 64
                cache = torch.zeros(3, 64 * 132, device="cuda", dtype=torch.uint8)
                dsv41_indexer_rope_fp8(
                    k, frequencies, key_pos, cache=cache, locations=slots
                )
                payload, _, weights = dsv41_indexer_rope_fp8(
                    q, frequencies, query_pos, raw, 0.173
                )
                keys, scales = dsv41_gather_index_k_fp8(cache, slots)
                lengths = torch.tensor([0, 65, 128], device="cuda", dtype=torch.int32)
                table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32).expand(
                    3, -1
                )
                paged = paged_mqa_logits_native(
                    payload[:, None],
                    cache.view(3, 64, 1, 132),
                    weights,
                    lengths,
                    table,
                    128,
                    64,
                )
                ragged = mqa_logits_native_chunk(
                    payload,
                    (keys, scales),
                    weights,
                    lengths,
                    [128],
                    [(0, 128, 0, 0, 3)],
                    0,
                    3,
                    128,
                )
                dots = torch.einsum(
                    "rhd,kd->rhk", payload.cpu().float(), keys.cpu().float()
                )
                expected = (dots.clamp_min(0) * weights.cpu()[:, :, None]).sum(
                    1
                ) * scales.cpu()
                for row, length in enumerate((0, 65, 128)):
                    torch.testing.assert_close(
                        paged[row, :length].cpu(),
                        expected[row, :length],
                        rtol=2e-5,
                        atol=2e-4,
                    )
                    torch.testing.assert_close(
                        ragged[row, :length].cpu(),
                        expected[row, :length],
                        rtol=2e-5,
                        atol=2e-4,
                    )
                    self.assertTrue(torch.isneginf(ragged[row, length:]).all())


if __name__ == "__main__":
    unittest.main()
