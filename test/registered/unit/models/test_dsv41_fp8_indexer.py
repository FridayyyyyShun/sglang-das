"""CPU contracts for the native E4M3FN Indexer integration.

Load small adapters without importing the GPU serving stack. Numerical kernel
coverage lives in LightOp test/ci_tests/test_dsv41_fp8_indexer.py (ca46ae5).
"""

import ast
import functools
import os
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

ROOT = Path(__file__).resolve().parents[4] / "python/sglang"
ADAPTER = "kernels/ops/attention/dsv4/lightop_indexer.py"
BACKEND = "srt/layers/attention/deepseek_v4_backend.py"
POOL = "srt/mem_cache/deepseek_v4_memory_pool.py"
PREFILL = "srt/layers/attention/dsv4/prefill_sparse_lightop.py"


def load(relative, name, **scope):
    path = ROOT / relative
    tree = ast.parse(path.read_text())
    node = next(n for n in ast.walk(tree) if getattr(n, "name", None) == name)
    node.decorator_list = []
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    scope.update(torch=torch, functools=functools)
    exec(compile(module, str(path), "exec"), scope)
    return scope[name]


def flags(fp8=False, int8=False):
    return SimpleNamespace(
        SGLANG_DSV41_HCU_FP8_INDEXER=SimpleNamespace(get=lambda: fp8),
        SGLANG_DSV41_HCU_INT8_INDEXER=SimpleNamespace(get=lambda: int8),
    )


def lightop_modules(**functions):
    attention = ModuleType("lightop.attention")
    vars(attention).update(functions)
    lightop = ModuleType("lightop")
    lightop.attention = attention
    return {"lightop": lightop, "lightop.attention": attention}


def module(name, **symbols):
    result = ModuleType(name)
    vars(result).update(symbols)
    return result


def operand_type():
    return dataclass(frozen=True)(
        load(
            "srt/layers/attention/dsv4/candidate_indexer.py",
            "IndexerInputs",
            __name__=__name__,
        )
    )


class TestNativeFormatValidation(unittest.TestCase):
    def validate(
        self, fp8=True, int8=False, arch="gfx938", missing=None, hcu=True, fused=True
    ):
        suffix = "fp8" if fp8 else "int8"
        op = SimpleNamespace(
            **dict.fromkeys(
                (
                    f"dsv41_indexer_rope_{suffix}",
                    "dsv41_gather_index_k_int8",
                    f"_indexer_logits_paged_{suffix}",
                    "prefill_sparse_native_prepare_query",
                    "dsv41_candidate_block_table",
                ),
                Mock(),
            )
        )
        op._indexer_logits_paged_int8_abi = 1
        attention = SimpleNamespace(
            **dict.fromkeys(
                (
                    f"dsv41_indexer_rope_{suffix}",
                    f"dsv41_gather_index_k_{suffix}",
                    "paged_mqa_logits",
                    "sparse_paged_mqa_logits",
                    "mqa_logits",
                    "dsv41_candidate_block_table",
                    "prefill_sparse_mqa_fused",
                ),
                Mock(),
            )
        )
        if not fused:
            delattr(attention, "prefill_sparse_mqa_fused")
        if missing:
            delattr(op, missing)
        validate = load(
            ADAPTER,
            "validate_native_indexer",
            envs=flags(fp8, int8),
            _is_hcu=hcu,
            _lightop_modules=lambda: (op, attention),
        )
        with patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=SimpleNamespace(gcnArchName=arch),
        ):
            validate("cuda:1")

    def test_formats_are_opt_in(self):
        for fp8, int8 in ((False, False), (True, False), (False, True)):
            enabled = load(ADAPTER, "native_indexer_enabled", envs=flags(fp8, int8))
            self.assertEqual(enabled(), fp8 or int8)

    def test_accepts_gfx938_and_existing_int8(self):
        self.validate(arch="gfx938:sramecc+")
        self.validate(fp8=False, int8=True, arch="gfx936")

    def test_rejects_conflicting_cache_formats(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self.validate(int8=True)

    def test_rejects_unsupported_hardware(self):
        for arch in ("gfx936", "gfx942", "gfx950"):
            with (
                self.subTest(arch=arch),
                self.assertRaisesRegex(RuntimeError, "gfx938"),
            ):
                self.validate(arch=arch)
        with self.assertRaisesRegex(RuntimeError, "HCU"):
            self.validate(hcu=False)

    def test_rejects_old_or_partially_rebuilt_lightop(self):
        for symbol in (
            "dsv41_indexer_rope_fp8",
            "dsv41_gather_index_k_int8",
            "_indexer_logits_paged_fp8",
            "prefill_sparse_native_prepare_query",
        ):
            with (
                self.subTest(symbol=symbol),
                self.assertRaisesRegex(RuntimeError, symbol),
            ):
                self.validate(missing=symbol)

    def test_dense_path_does_not_require_optional_prefill_fusion(self):
        self.validate(fp8=False, int8=True, fused=False)
        self.validate(fp8=True, fused=False)


class TestNativeOperands(unittest.TestCase):
    def test_query_preparation_preserves_projection_and_weight_contract(self):
        for fp8 in (False, True):
            prepare = Mock(return_value=(object(), object(), object()))
            other = Mock(side_effect=AssertionError("wrong quantizer"))
            modules = lightop_modules(
                dsv41_indexer_rope_fp8=prepare if fp8 else other,
                dsv41_indexer_rope_int8=other if fp8 else prepare,
            )
            q = torch.randn(2, 32 * 128, dtype=torch.bfloat16)
            raw_weights = torch.randn(2, 32, dtype=torch.bfloat16)
            indexer = SimpleNamespace(
                wq_b=Mock(return_value=(q, None)),
                n_local_heads=32,
                head_weights_raw=Mock(return_value=raw_weights),
                head_weight_scale=0.25,
            )
            fn = load(BACKEND, "_prepare_low_ratio_index_q_native", envs=flags(fp8))
            frequencies, positions = object(), object()
            with patch.dict(sys.modules, modules):
                result = fn(indexer, object(), object(), frequencies, positions)
            self.assertIs(result, prepare.return_value)
            self.assertEqual(prepare.call_args.args[0].data_ptr(), q.data_ptr())
            self.assertEqual(prepare.call_args.args[0].shape, (2, 32, 128))
            self.assertIs(prepare.call_args.args[3], raw_weights)
            self.assertEqual(prepare.call_args.args[4], 0.25)
            other.assert_not_called()

    def test_key_store_keeps_norm_rope_and_skipped_locations_in_lightop(self):
        prepare = Mock()
        key = torch.randn(3, 128, dtype=torch.bfloat16)
        norm_weight, frequencies, positions, locations, cache = [
            object() for _ in range(5)
        ]
        indexer = SimpleNamespace(
            forward_wk=Mock(return_value=key),
            k_norm=SimpleNamespace(weight=SimpleNamespace(data=norm_weight), eps=1e-6),
        )
        layer = SimpleNamespace(indexer=indexer, layer_id=7, freqs_cis=frequencies)
        pool = SimpleNamespace(get_index_k_with_scale_buffer=Mock(return_value=cache))
        fn = load(BACKEND, "_store_low_ratio_index_k_native", envs=flags(fp8=True))
        with patch.dict(sys.modules, lightop_modules(dsv41_indexer_rope_fp8=prepare)):
            fn(pool, layer, object(), positions, locations, ratio=2)
        self.assertEqual(prepare.call_args.args[0].data_ptr(), key.data_ptr())
        self.assertEqual(
            prepare.call_args.kwargs,
            dict(
                cache=cache,
                locations=locations,
                page_size=64,
                ratio=2,
                norm_weight=norm_weight,
                epsilon=1e-6,
            ),
        )


class TestNativeScoring(unittest.TestCase):
    def test_sparse_prefill_passes_fp8_selection_and_132_byte_cache(self):
        for fused in (Mock(), None):
            env = flags(fp8=True)
            fn = load(
                PREFILL,
                "consume_prefill_candidate_sparse",
                envs=env,
                native_indexer_enabled=lambda: True,
                _lightop_functions=lambda: (),
                _lightop_fused_consumer=lambda x: fused,
                SPARSE_BLOCK_KV=8,
            )
            cache = torch.zeros(1, 64 * 132, dtype=torch.uint8)
            pool = SimpleNamespace(
                get_index_k_page_size=lambda ratio: 64,
                get_index_k_with_scale_buffer=lambda layer: cache,
            )
            indexer = SimpleNamespace(
                uses_candidates=True,
                is_candidate_source=False,
                candidate_block_size=8,
                index_head_dim=128,
                n_local_heads=16,
                candidate_topk_blocks=4,
                index_topk=512,
                rope_head_dim=64,
                head_weight_scale=0.25,
                head_weights_raw=lambda x: torch.ones(3, 16),
                wq_b=lambda q: (torch.ones(3, 16 * 128), None),
            )
            handled = fn(
                pool=pool,
                indexer=indexer,
                layer_id=0,
                x=object(),
                q_lora=object(),
                freqs_cis=object(),
                positions=torch.arange(3),
                req_to_token=object(),
                request_pool_indices=object(),
                lc_per_request=[64, 64],
                rows_per_request=[2, 1],
                candidate_metadata=SimpleNamespace(
                    request_block_ids=[object(), object()]
                ),
                compress_ratio=1,
                page_indices=torch.empty(3, 512, dtype=torch.int32),
                raw_indices=None,
            )
            self.assertEqual(handled, fused is not None)
            if fused is not None:
                self.assertTrue(fused.call_args.kwargs["native_fp8"])
                self.assertNotIn("native_int8", fused.call_args.kwargs)
                packed = fused.call_args.kwargs["k_cache"]
                self.assertEqual(packed.shape, (1, 64, 1, 132))
                self.assertEqual(packed.data_ptr(), cache.data_ptr())

    def test_full_fp8_rows_use_explicit_native_api_and_preserve_cache_bytes(self):
        sparse, legacy = Mock(return_value=object()), Mock()
        fn = load(
            ADAPTER, "paged_mqa_logits_native", _int32_lens=load(ADAPTER, "_int32_lens")
        )
        q = torch.zeros(2, 1, 32, 128).to(torch.float8_e4m3fn)
        cache = (
            torch.arange(64 * 132, dtype=torch.int32)
            .to(torch.uint8)
            .view(1, 64, 1, 132)
        )
        original = cache.clone()
        with patch.dict(
            sys.modules,
            lightop_modules(sparse_paged_mqa_logits=sparse, paged_mqa_logits=legacy),
        ):
            result = fn(q, cache, object(), torch.tensor([[13], [0]]), object(), 64, 64)
        self.assertIs(result, sparse.return_value)
        self.assertIs(sparse.call_args.args[0], q)
        self.assertIs(sparse.call_args.args[1], cache)
        self.assertEqual(sparse.call_args.args[3].dtype, torch.int32)
        self.assertEqual(sparse.call_args.args[3].shape, (2,))
        self.assertFalse(sparse.call_args.kwargs["clean_logits"])
        torch.testing.assert_close(cache, original)
        legacy.assert_not_called()

    def test_int8_full_rows_keep_existing_public_api(self):
        legacy = Mock()
        fn = load(ADAPTER, "paged_mqa_logits_native", _int32_lens=lambda x: x)
        with patch.dict(sys.modules, lightop_modules(paged_mqa_logits=legacy)):
            fn(
                torch.zeros(1, 1, 32, 128, dtype=torch.int8),
                torch.zeros(1, 64, 1, 132, dtype=torch.uint8),
                object(),
                object(),
                object(),
                64,
                64,
            )
        self.assertEqual(legacy.call_args.args[1].dtype, torch.int8)
        self.assertIsNone(legacy.call_args.args[5])

    def test_ragged_prefill_uses_matching_native_dtype_and_request_local_keys(self):
        for dtype, selection in (
            (torch.float8_e4m3fn, "native_fp8"),
            (torch.int8, "native_int8"),
        ):

            def score(q, k, weights, starts, lengths, **kwargs):
                self.assertEqual(q.dtype, dtype)
                self.assertTrue(kwargs[selection])
                self.assertNotIn(
                    "native_int8" if selection == "native_fp8" else "native_fp8", kwargs
                )
                out = kwargs["D_out"]
                for row, length in enumerate(lengths.tolist()):
                    out[row, :length] = k.float().sum() + weights[row, 0]

            scorer = Mock(side_effect=score)
            fn = load(ADAPTER, "mqa_logits_native_chunk")
            q = torch.zeros(5, 16, 128).to(dtype)
            keys = torch.arange(4 * 128).remainder(8).reshape(4, 128).to(dtype)
            weights = torch.arange(5).float().view(5, 1)
            lengths = torch.tensor([1, 2, 2, 1, 0], dtype=torch.int32)
            # A tile starts in request 0 and ends in request 1; request 2 is empty.
            with patch.dict(sys.modules, lightop_modules(mqa_logits=scorer)):
                out = fn(
                    q,
                    (keys, torch.ones(4)),
                    weights,
                    lengths,
                    [3, 1, 0],
                    [(0, 3, 0, 1, 3), (1, 1, 3, 3, 4), (2, 0, 4, 4, 5)],
                    1,
                    5,
                    4,
                )
            self.assertEqual(scorer.call_count, 2)
            self.assertEqual(scorer.call_args_list[0].args[1].shape[0], 3)
            self.assertEqual(scorer.call_args_list[1].args[1].shape[0], 1)
            self.assertTrue(torch.isneginf(out[0, 2:]).all())
            self.assertTrue(torch.isneginf(out[2, 1:]).all())
            self.assertTrue(torch.isneginf(out[3]).all())


class TestCacheAndAdmission(unittest.TestCase):
    def test_native_pool_bytes_and_default_fp4_bytes(self):
        # Select the Indexer pool's method, rather than the earlier attention pool.
        tree = ast.parse((ROOT / POOL).read_text())
        cls = next(
            n for n in tree.body if getattr(n, "name", None) == "DeepSeekV4IndexerPool"
        )
        node = next(
            n for n in cls.body if getattr(n, "name", None) == "get_bytes_per_token"
        )
        scope = dict(
            get_dsv4_indexer_bytes_per_token=load(
                POOL, "get_dsv4_indexer_bytes_per_token"
            )
        )
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                "pool",
                "exec",
            ),
            scope,
        )
        fn = scope["get_bytes_per_token"]
        self.assertEqual(fn(SimpleNamespace(direct_8bit=True)), 132)
        self.assertEqual(
            fn(
                SimpleNamespace(
                    direct_8bit=False, index_head_dim=128, use_fp4_indexer=True
                )
            ),
            68,
        )

    def test_pd_identity_preserves_legacy_int8_and_distinguishes_fp8(self):
        identities = []
        for fp8, int8 in ((False, False), (False, True), (True, False)):
            fn = load(
                POOL,
                "pd_kv_layout",
                envs=flags(fp8, int8),
                native_indexer_enabled=lambda: fp8 or int8,
            )
            pool = SimpleNamespace(
                uniform_fp8=False,
                compression_ratios=[0, 1, 2],
                kv_layout=SimpleNamespace(value="v4"),
                compressed_kv_layout=lambda ratio: SimpleNamespace(value="v41_fp4"),
            )
            identities.append(fn(pool))
        self.assertEqual(identities[0], "v4,c1:v41_fp4,c2:v41_fp4")
        self.assertEqual(identities[1], identities[0])
        self.assertNotEqual(identities[2], identities[1])

    def test_legacy_int8_operand_keyword_still_selects_native_consumer(self):
        cls = operand_type()
        inputs = cls(object(), object(), object(), object(), object(), native_int8=True)
        self.assertTrue(inputs.native_8bit)
        self.assertTrue(inputs.native_int8)

    def test_pool_accepts_original_int8_constructor_keyword(self):
        class Cache:
            def __init__(self, size, page_size, dtype, layer_num, *args):
                self.size, self.page_size, self.layer_num = size, page_size, layer_num

        cls = load(
            POOL,
            "DeepSeekV4IndexerPool",
            KVCache=Cache,
            envs=flags(int8=True),
            _is_hip=True,
            int8_index_k_cache_enabled=lambda: False,
        )
        cls._create_buffer = lambda self: None
        validation = Mock()
        name = "sglang.kernels.ops.attention.dsv4.lightop_indexer"
        with patch.dict(
            sys.modules, {name: module(name, validate_native_indexer=validation)}
        ):
            pool = cls(
                128,
                64,
                torch.uint8,
                128,
                1,
                "cuda:0",
                False,
                use_fp4_indexer=False,
                direct_int8=True,
            )
        self.assertTrue(pool.direct_int8)
        self.assertTrue(pool.direct_8bit)
        self.assertEqual(pool.get_bytes_per_token(), 132)
        validation.assert_called_once_with("cuda:0")

    def test_native_prefill_avoids_fp4_captured_projections(self):
        graph = load(
            BACKEND,
            "low_ratio_prefill_graph",
            native_indexer_enabled=lambda: True,
            has_dense_fp4_indexer=lambda: True,
            is_sm100_or_newer=lambda: True,
            get_parallel=lambda: SimpleNamespace(attn_cp_size=1),
        )
        self.assertFalse(graph(SimpleNamespace(low_ratios=(1, 2))))

    def test_fp8_sparse_prefill_respects_override_and_avoids_fp4_perf_gate(self):
        env = flags(fp8=True)
        env.SGLANG_HCU_PREFILL_PAGED_SPARSE = SimpleNamespace(
            name="SGLANG_HCU_PREFILL_PAGED_SPARSE", get=lambda: True
        )
        fn = load(PREFILL, "prefill_paged_sparse_enabled", envs=env, os=os)
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(fn())
        env.SGLANG_HCU_PREFILL_PAGED_SPARSE.get = lambda: False
        with patch.dict(os.environ, {env.SGLANG_HCU_PREFILL_PAGED_SPARSE.name: "0"}):
            self.assertFalse(fn())


class TestServingDispatch(unittest.TestCase):
    def test_verify_planner_is_kept_for_fp4_and_skipped_for_native_formats(self):
        for fmt in ("fp4", "int8", "fp8"):
            with self.subTest(fmt=fmt):
                env = flags(fp8=fmt == "fp8", int8=fmt == "int8")
                plan = Mock(return_value=object())
                api = SimpleNamespace(
                    native_indexer_enabled=load(
                        ADAPTER, "native_indexer_enabled", envs=env
                    ),
                    lightop_paged_indexer_available=lambda: True,
                    schedule_rows_supported=lambda *args: True,
                    get_paged_mqa_logits_schedule=plan,
                )
                name = "sglang.kernels.ops.attention.dsv4"
                fn = load("srt/layers/attention/dsv4/metadata.py", "_lightop_schedule")
                metadata = SimpleNamespace(
                    compress_ratio=1,
                    row_chunk=0,
                    use_prefill_cuda_graph=False,
                    compressed_seq_lens=torch.arange(6),
                    rows_per_request=3,
                )
                with patch.dict(sys.modules, {name: module(name, lightop_indexer=api)}):
                    result = fn(metadata)
                if fmt == "fp4":
                    self.assertIs(result, plan.return_value)
                    self.assertEqual(plan.call_args.kwargs["rows_per_request"], 3)
                else:
                    self.assertIsNone(result)
                    plan.assert_not_called()

    def test_decode_verify_full_source_and_consumer_dispatch_in_all_formats(self):
        for mode, rows_per_request in (("decode", 1), ("verify", 3)):
            rows = 2 * rows_per_request
            for fmt in ("fp4", "int8", "fp8"):
                for role in ("full", "source", "consumer"):
                    with self.subTest(mode=mode, fmt=fmt, role=role):
                        env = flags(fp8=fmt == "fp8", int8=fmt == "int8")
                        enabled = load(ADAPTER, "native_indexer_enabled", envs=env)
                        dtype = {
                            "fp4": torch.int8,
                            "int8": torch.int8,
                            "fp8": torch.float8_e4m3fn,
                        }[fmt]
                        native = fmt != "fp4"
                        q = torch.ones(rows, 16, 128).to(dtype)
                        weights = torch.ones(rows, 16)
                        prepare = Mock(return_value=(q, torch.ones(rows, 16), weights))
                        queries = Mock(
                            return_value=torch.ones(rows, 16, 128, dtype=torch.bfloat16)
                        )
                        indexer = SimpleNamespace(
                            n_local_heads=16,
                            n_heads=16,
                            index_head_dim=128,
                            layer_id=0,
                            uses_candidates=role == "consumer",
                            is_candidate_source=role == "source",
                            queries=queries,
                            head_weights=lambda x: weights,
                        )
                        lens = torch.arange(rows, dtype=torch.int32) + 63
                        # Each Verify row has its own visible length, even when
                        # three rows share the same request/page-table values.
                        table = torch.arange(2, dtype=torch.int32).repeat_interleave(
                            rows_per_request
                        )[:, None]
                        metadata = SimpleNamespace(
                            compressed_page_size=64,
                            compressed_seq_lens=lens,
                            page_table=table,
                            max_compressed_seq_len=128,
                            deep_gemm_metadata=object(),
                            rows_per_request=rows_per_request,
                        )
                        pages = torch.empty(rows, 512, dtype=torch.int32)
                        core = SimpleNamespace(
                            sparse_page_indices=lambda ratio: pages,
                            sparse_raw_indices=lambda ratio: None,
                        )
                        kv = torch.zeros(
                            3, 64 * (132 if native else 68), dtype=torch.uint8
                        )
                        published = object()
                        forward = SimpleNamespace(
                            core_metadata=core,
                            c1_indexer_metadata=metadata,
                            candidate_metadata=published,
                        )
                        candidates = SimpleNamespace(
                            select_decode=Mock(),
                            publish_decode=Mock(return_value=object()),
                        )
                        backend = SimpleNamespace(
                            token_to_kv_pool=SimpleNamespace(
                                get_index_k_with_scale_buffer=lambda layer: kv
                            ),
                            forward_metadata=forward,
                            candidate_indexer=candidates,
                            _prepare_low_ratio_index_q_native=prepare,
                        )
                        native_score, fp4_score, topk = Mock(), Mock(), Mock()
                        quant = Mock(
                            return_value=(
                                torch.zeros(rows * 16, 64, dtype=torch.int8),
                                torch.zeros(rows * 16, dtype=torch.int32),
                            )
                        )
                        fn = load(
                            BACKEND,
                            "_low_ratio_index_topk_decode",
                            envs=env,
                            native_indexer_enabled=enabled,
                            _use_hcu_index_q_rope_pack=False,
                            _every_request_fits=lambda: role == "full",
                            IndexerInputs=operand_type(),
                            paged_mqa_logits_native=native_score,
                            deep_gemm_fp4_paged_mqa_logits=fp4_score,
                            topk_transform_paged_from_metadata=topk,
                        )
                        capture = "sglang.srt.model_executor.runner_utils.capture_mode"
                        pack = "sglang.kernels.ops.attention.dsv4.fp4_indexer"
                        req = torch.arange(2).repeat_interleave(rows_per_request)
                        with patch.dict(
                            sys.modules,
                            {
                                capture: module(
                                    capture, skip_low_ratio_indexer=lambda ratio: False
                                ),
                                pack: module(pack, quantize_fp4_indexer_tensor=quant),
                            },
                        ):
                            fn(
                                backend,
                                SimpleNamespace(
                                    compress_ratio=1,
                                    layer_id=0,
                                    indexer=indexer,
                                    freqs_cis=torch.ones(
                                        256, 32, dtype=torch.complex64
                                    ),
                                ),
                                torch.zeros(rows, 4),
                                torch.zeros(rows, 4),
                                torch.arange(rows),
                                req=req,
                            )
                        self.assertEqual(prepare.call_count, int(native))
                        self.assertEqual(quant.call_count, int(not native))
                        if role == "full":
                            chosen, other = (
                                (native_score, fp4_score)
                                if native
                                else (fp4_score, native_score)
                            )
                            chosen.assert_called_once()
                            other.assert_not_called()
                            self.assertIs(chosen.call_args.args[3], lens)
                            self.assertIs(chosen.call_args.args[4], table)
                            topk.assert_called_once()
                            if not native:
                                self.assertEqual(
                                    chosen.call_args.kwargs["rows_per_request"],
                                    rows_per_request,
                                )
                        else:
                            native_score.assert_not_called()
                            fp4_score.assert_not_called()
                            topk.assert_not_called()
                            call = (
                                candidates.publish_decode
                                if role == "source"
                                else candidates.select_decode
                            )
                            call.assert_called_once()
                            inputs = call.call_args.args[0 if role == "source" else 1]
                            self.assertIs(inputs.metadata, metadata)
                            self.assertIs(inputs.request_ids, req)
                            self.assertEqual(inputs.q_fp4.dtype, dtype)
                            self.assertEqual(
                                inputs.q_fp4.shape[-1], 128 if native else 64
                            )
                            self.assertEqual(inputs.native_int8, fmt == "int8")
                            self.assertEqual(inputs.native_fp8, fmt == "fp8")

    def test_prefill_dense_trims_padding_and_selects_matching_gather_in_all_formats(
        self,
    ):
        for fmt in ("fp4", "int8", "fp8"):
            with self.subTest(fmt=fmt):
                env = flags(fp8=fmt == "fp8", int8=fmt == "int8")
                enabled = load(ADAPTER, "native_indexer_enabled", envs=env)
                dtype = {
                    "fp4": torch.int8,
                    "int8": torch.int8,
                    "fp8": torch.float8_e4m3fn,
                }[fmt]
                q_lens = torch.tensor([3, 2], dtype=torch.int32)
                pos = torch.tensor([8, 9, 10, 5, 6, 0, 0])
                pages = torch.zeros(7, 512, dtype=torch.int32)
                core = SimpleNamespace(
                    sparse_page_indices=lambda ratio: pages,
                    sparse_raw_indices=lambda ratio: None,
                )
                forward = SimpleNamespace(
                    core_metadata=core,
                    low_ratio_query_lens=q_lens,
                    low_ratio_dense_metadata={},
                )
                keys = torch.zeros(8, 128).to(dtype)
                sf = torch.ones(8)
                old_gather = Mock(return_value=(keys[:, :64], sf.int()))
                fp8_gather, int8_gather = (
                    Mock(return_value=(keys, sf)),
                    Mock(return_value=(keys, sf)),
                )
                pool = SimpleNamespace(
                    get_index_k_with_scale_buffer=lambda layer: object(),
                    get_low_ratio_index_k_fp4=old_gather,
                )
                prepare = Mock(
                    return_value=(
                        torch.zeros(5, 16, 128).to(dtype),
                        object(),
                        torch.ones(5, 16),
                    )
                )
                chunk = Mock()
                indexer = SimpleNamespace(
                    uses_candidates=False,
                    is_candidate_source=False,
                    queries=Mock(
                        return_value=torch.ones(5, 16, 128, dtype=torch.bfloat16)
                    ),
                    head_weights=lambda x: torch.ones(5, 16),
                )
                layer = SimpleNamespace(
                    compress_ratio=2,
                    layer_id=1,
                    indexer=indexer,
                    freqs_cis=torch.ones(32, 32, dtype=torch.complex64),
                )
                starts = torch.tensor([0, 0, 0, 5, 5], dtype=torch.int32)
                lengths = (pos[:5] + 1).div(2, rounding_mode="floor").int()
                meta = Mock(
                    return_value=(starts, starts + lengths, lengths, torch.arange(8))
                )
                backend = SimpleNamespace(
                    token_to_kv_pool=pool,
                    forward_metadata=forward,
                    req_to_token=object(),
                    _prepare_low_ratio_index_q_native=prepare,
                    _low_ratio_index_topk_chunked=chunk,
                    fuse_indexer_q_prep=False,
                    _hcu_prefill_candidate_blocks=Mock(return_value=None),
                )
                scope = dict(
                    envs=env,
                    native_indexer_enabled=enabled,
                    _is_hcu=True,
                    DSV4Metadata=SimpleNamespace,
                    _as_int_list=lambda x: x,
                    _LowRatioDenseMetadata=lambda ks, ke, compress_lens, k_slots: (
                        SimpleNamespace(
                            ks=ks, ke=ke, compress_lens=compress_lens, k_slots=k_slots
                        )
                    ),
                    ceil_align=lambda x, n: (x + n - 1) // n * n,
                    _TORCH_INDEXER_SCORE_BUDGET_BYTES=1024 * 1024,
                    ForwardMode=SimpleNamespace(EXTEND="extend"),
                    get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
                )
                fn = load(BACKEND, "_low_ratio_index_topk_dense", **scope)
                pack = "sglang.kernels.ops.attention.dsv4.fp4_indexer"
                utils = "sglang.srt.layers.attention.mqa_logits_utils"
                modules = lightop_modules(
                    dsv41_gather_index_k_fp8=fp8_gather,
                    dsv41_gather_index_k_int8=int8_gather,
                )
                modules["lightop"].dsv41_mqa_prefill_metadata = meta
                modules.update(
                    {
                        pack: module(pack, quantize_fp4_indexer_tensor=Mock()),
                        utils: module(
                            utils, dsv41_mqa_logits_rows_per_chunk=lambda **kw: 2
                        ),
                    }
                )
                batch = SimpleNamespace(
                    seq_lens_cpu=[11, 7],
                    seq_lens=torch.tensor([11, 7]),
                    req_pool_indices=torch.tensor([0, 1]),
                    forward_mode="extend",
                )
                with patch.dict(sys.modules, modules):
                    fn(
                        backend,
                        layer,
                        torch.zeros(7, 4),
                        torch.zeros(7, 4),
                        pos,
                        batch,
                        q_lens,
                        [3, 2],
                    )
                meta.assert_called_once()
                torch.testing.assert_close(meta.call_args.args[2], pos[:5])
                self.assertEqual(old_gather.call_count, int(fmt == "fp4"))
                self.assertEqual(int8_gather.call_count, int(fmt == "int8"))
                self.assertEqual(fp8_gather.call_count, int(fmt == "fp8"))
                chunk.assert_called_once()
                self.assertEqual(chunk.call_args.args[1].shape[0], 5)
                torch.testing.assert_close(chunk.call_args.args[6], lengths)
                self.assertEqual(
                    chunk.call_args.kwargs.get("native_8bit", False), fmt != "fp4"
                )
                self.assertTrue((pages[5:] == -1).all())

    def test_chunked_prefill_masks_candidates_and_maps_request_local_indices(self):
        lengths = torch.tensor([5, 12, 17, 3, 9, 0], dtype=torch.int32)
        offsets = torch.tensor([0, 0, 0, 17, 17, 26], dtype=torch.int32)
        slots = torch.arange(26) + 100
        candidate = SimpleNamespace(
            request_masks=None,
            request_block_ids=[
                torch.tensor([[0], [1], [0]], dtype=torch.int32),
                torch.tensor([[0], [1]], dtype=torch.int32),
                torch.tensor([[-1]], dtype=torch.int32),
            ],
        )

        def score_rows(out, lens):
            for row, length in enumerate(lens.tolist()):
                out[row, :length] = torch.arange(length)

        def mqa(q, k, weights, starts, ends, **kwargs):
            score_rows(kwargs["D_out"], ends)

        def fp4_mqa(q, kv, weights, starts, ends, width, **kwargs):
            out = torch.full((len(starts), width), -torch.inf)
            score_rows(out, ends - starts)
            return out

        def topk(logits, lens, out_offsets, out_indices):
            out_indices.fill_(-1)
            for row, length in enumerate(lens.tolist()):
                count = min(2, length)
                if count:
                    ids = logits[row, :length].topk(count).indices
                    out_indices[row, :count] = (ids + out_offsets[row]).int()

        def postprocess(scores, selected, starts, key_slots, pages, raw, mask_scores):
            self.assertTrue(mask_scores)
            pages.fill_(-1)
            raw.fill_(-1)
            for row in range(len(selected)):
                ids = [
                    int(key)
                    for key in selected[row]
                    if key >= 0 and scores[row, int(key - starts[row])] > -torch.inf
                ]
                for col, key in enumerate(sorted(ids)):
                    pages[row, col] = key_slots[key]
                    raw[row, col] = key - starts[row]

        expected_raw = torch.tensor(
            [[3, 4], [10, 11], [6, 7], [1, 2], [8, -1], [-1, -1]], dtype=torch.int32
        )
        expected_pages = torch.tensor(
            [[103, 104], [110, 111], [106, 107], [118, 119], [125, -1], [-1, -1]],
            dtype=torch.int32,
        )
        for fmt in ("fp4", "int8", "fp8"):
            with self.subTest(fmt=fmt):
                dtype = {
                    "fp4": torch.bfloat16,
                    "int8": torch.int8,
                    "fp8": torch.float8_e4m3fn,
                }[fmt]
                q = torch.zeros(6, 16, 128).to(dtype)
                keys = torch.zeros(26, 128).to(dtype)
                pages = torch.full((7, 2), -1, dtype=torch.int32)
                raw = pages.clone()
                fn = load(
                    BACKEND,
                    "_low_ratio_index_topk_chunked",
                    _is_hcu=True,
                    ceil_align=lambda x, n: (x + n - 1) // n * n,
                    published_masks=load(
                        "srt/layers/attention/dsv4/candidate_indexer.py",
                        "published_masks",
                        CandidateMasks=SimpleNamespace,
                    ),
                    _prefill_candidate_mask=load(BACKEND, "_prefill_candidate_mask"),
                    _hcu_dense_fp4_mqa_logits=fp4_mqa,
                    mqa_logits_native_chunk=load(ADAPTER, "mqa_logits_native_chunk"),
                    topk_transform_ragged_v2=topk,
                )
                ops = "sglang.kernels.ops.attention"
                modules = lightop_modules(
                    mqa_logits=mqa, dsv41_ragged_topk_postprocess=postprocess
                )
                modules[ops] = module(
                    ops, hcu_candidate_token_topk=SimpleNamespace(ENABLED=False)
                )
                with patch.dict(sys.modules, modules):
                    fn(
                        SimpleNamespace(
                            forward_metadata=SimpleNamespace(
                                candidate_metadata=candidate
                            )
                        ),
                        SimpleNamespace(
                            index_topk=2,
                            is_candidate_source=False,
                            uses_candidates=True,
                            candidate_block_size=8,
                        ),
                        q,
                        (keys, torch.ones(26)),
                        torch.ones(6, 16),
                        offsets,
                        offsets + lengths,
                        lengths,
                        slots,
                        [17, 9, 0],
                        [3, 2, 1],
                        pages,
                        raw,
                        None,
                        2,
                        native_8bit=fmt != "fp4",
                    )
                torch.testing.assert_close(raw[:6], expected_raw)
                torch.testing.assert_close(pages[:6], expected_pages)
                self.assertTrue((pages[6] == -1).all())


if __name__ == "__main__":
    unittest.main()
