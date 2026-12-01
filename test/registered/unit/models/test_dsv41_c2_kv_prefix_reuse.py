"""Test C2 prefix reuse through the sparse-prefill attention entry point."""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load(name, file, namespace):
    tree = ast.parse(file.read_text(encoding="utf-8"))
    node = next(node for node in ast.walk(tree) if getattr(node, "name", None) == name)
    tree = ast.Module(body=[tree.body[0], node], type_ignores=[])
    # The test executes the real control flow without importing GPU libraries.
    tree.body[0] = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    exec(compile(ast.fix_missing_locations(tree), str(file), "exec"), namespace)
    return namespace[name]


class TestC2KVPrefixReuse(CustomTestCase):
    def setUp(self):
        self.version = 1
        self.stream = 1
        self.enabled = True
        self.compact = True
        self.calls = []
        self.raw = torch.arange(8 * 512, dtype=torch.float32).view(8, 1, 512).bfloat16()
        self.swa = torch.zeros_like(self.raw[:2])
        self.layout = object()
        self.ids = torch.tensor([1, 0, -1, 3, 2, 6], dtype=torch.int32)
        self.q = torch.zeros((2, 1, 1, 512), dtype=torch.bfloat16)
        directory = Path(__file__).resolve().parents[4] / "python/sglang/srt/layers/attention"
        def flag(read):
            return SimpleNamespace(get=read)
        environment = dict(
            torch=torch, WORKSPACE_DIM=512, _is_hcu=True,
            _hcu_selected_topk_supported=True,
            _use_dsv41_compact_sparse_prefill_workspace=lambda _: self.compact,
            is_cp_cache_layer_split_deepseek_v4_pool=lambda _: True,
            KVLayout=SimpleNamespace(V4=self.layout), fp8_dtype=torch.float8_e4m3fn,
            envs=SimpleNamespace(
                SGLANG_DSV41_PREFILL_TOPK_KV_WORKSPACE=flag(lambda: True),
                SGLANG_HCU_DSV41_C2_KV_PREFIX_REUSE=flag(lambda: self.enabled),
                SGLANG_LIGHTOP_DEQUANTIZE_K_CACHE_PAGED=flag(lambda: False),
            ),
            dequantize_k_cache_paged=self.dequant,
        )
        workspace = _load("SparsePrefillWorkspace", directory / "dsv4/sparse_prefill_utils.py", environment)
        self.forward = _load("_forward_prefill_sparse", directory / "deepseek_v4_backend.py", environment)
        self.backend = SimpleNamespace(
            is_dsv41=True,
            sparse_prefill_workspace=workspace(torch.device("cpu")),
            forward_metadata=SimpleNamespace(sparse_prefill_cache=self.new_cache()),
            softmax_scale=1.0, head_dim_v=512,
        )
        self.pool = SimpleNamespace(
            get_c2_full_read_version=lambda layer: self.version,
            get_extra_key_page_size=lambda layer: 2,
            get_extra_key_buffer=lambda layer: self.raw,
            get_extra_key_layout=lambda layer: self.layout,
            get_swa_key_layout=lambda: self.layout,
            get_swa_key_buffer_radix=lambda layer: self.swa,
            remap_flat_token_ids_for_read=lambda layer, ids, **kwargs: ids,
        )

    def new_cache(self):
        return SimpleNamespace(
            c2_prefix_identity=object(),
            compact_seq_lens_cpu=(6,),
            swa_token_ids=torch.arange(2, dtype=torch.int32),
            swa_page_size=2,
            c0_combined_indices=torch.zeros(2, 1, dtype=torch.int32),
            c0_combined_lens=torch.ones(2, dtype=torch.int32),
            layer_inputs=lambda *args: (self.ids, self.indices, torch.full((2,), 2, dtype=torch.int32)),
        )

    def dequant(self, source, ids, out, page_size, **kwargs):
        self.calls.append("swa" if source.data_ptr() == self.swa.data_ptr() else "full")
        self.assertTrue(bool((ids >= 0).all()))
        out.copy_(source.view(torch.bfloat16)[ids.long()])

    def selected(self, source, ids, indices, lens, out, topk, page_size, **kwargs):
        self.calls.append("selected")
        compressed = indices[:, :1].flatten().long()
        out[compressed] = source.view(torch.bfloat16)[ids[compressed].long()]
        return torch.tensor([compressed.numel()])

    def attention(self, *, kv, indices, **kwargs):
        return kv[indices.long()].clone(), None, None

    def run_layer(self, layer, ratio=2):
        self.swa.fill_(100 + layer)
        selected = layer % 4
        if selected >= 2:
            selected += 1
        self.indices = torch.tensor([[selected, 6], [selected, 7]], dtype=torch.int32)
        meta = SimpleNamespace(
            request_window_layout=None,
            sparse_raw_indices=lambda ratio: torch.empty((2, 3)),
        )
        modules = {
            "lightop": ModuleType("lightop"),
            "lightop.kvcache": ModuleType("lightop.kvcache"),
            "flash_mla": ModuleType("flash_mla"),
            "flash_mla.flash_mla_interface": ModuleType("flash_mla.flash_mla_interface"),
        }
        modules["lightop"].dequantize_k_cache_paged_hcu = self.dequant
        modules["lightop.kvcache"].dsv4_dequantize_sparse_topk_out = self.selected
        modules["flash_mla.flash_mla_interface"].flash_mla_sparse_fwd = self.attention
        with (
            patch.dict(sys.modules, modules),
            patch.object(torch.cuda, "current_stream", side_effect=lambda device: SimpleNamespace(cuda_stream=self.stream)),
        ):
            return self.forward(self.backend, self.q, layer, ratio, None, self.pool, meta, None)

    def test_consumers_keep_their_own_indices_and_swa(self):
        self.enabled = False
        original = [self.run_layer(i) for i in range(6)]
        self.assertEqual(self.calls.count("selected"), 6)
        self.calls.clear()
        self.enabled = True
        for i, expected in enumerate(original):
            torch.testing.assert_close(self.run_layer(i), expected, rtol=0, atol=0)
        self.assertEqual(self.calls, ["full"] + ["swa"] * 6)

    def test_invalidations_before_reuse(self):
        for kind in ("forward", "version", "stream", "layout", "growth", "c0"):
            with self.subTest(kind=kind):
                self.run_layer(2)
                if kind == "forward":
                    self.backend.forward_metadata.sparse_prefill_cache = self.new_cache()
                elif kind == "version":
                    self.version += 1
                elif kind == "stream":
                    self.stream += 1
                elif kind == "layout":
                    self.ids = self.ids.flip(0).contiguous()
                elif kind == "growth":
                    self.backend.sparse_prefill_workspace.get(100)
                else:
                    self.run_layer(3, ratio=0)
                self.calls.clear()
                self.run_layer(4)
                self.assertEqual(self.calls, ["full", "swa"])
                if kind == "layout":
                    self.ids = self.ids.flip(0).contiguous()

    def test_partial_staging_falls_back(self):
        self.run_layer(2)
        self.version = None
        self.calls.clear()
        self.run_layer(3)
        self.assertEqual(self.calls, ["selected", "swa"])


if __name__ == "__main__":
    unittest.main()
