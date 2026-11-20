import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.layers.moe import hcu_prefill_normal_graph as normal
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNormalMoeGraphLifetime(CustomTestCase):
    def test_fallback_waits_once_for_fixed_counter_writer(self):
        event = Mock()
        buffer = SimpleNamespace(_hcu_fixed_dispatch_pending=True,
                                 _hcu_fixed_dispatch_event=event)
        normal.synchronize_normal_fallback(buffer)
        event.synchronize.assert_called_once_with()
        self.assertFalse(buffer._hcu_fixed_dispatch_pending)
        normal.synchronize_normal_fallback(buffer)
        event.synchronize.assert_called_once_with()
        normal.synchronize_normal_fallback(SimpleNamespace())

    def test_context_is_removed_after_exception(self):
        buffer = SimpleNamespace(runtime=SimpleNamespace(get_num_rdma_ranks=lambda: 1))
        dispatcher = SimpleNamespace(_get_buffer=lambda: buffer)
        module = SimpleNamespace(experts=SimpleNamespace())
        arena = SimpleNamespace(active=False)
        state = SimpleNamespace(recv_ids=object(), recv_weights=object())
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with normal._active(module, dispatcher, arena, state):
                self.assertTrue(arena.active)
                self.assertIs(dispatcher._hcu_normal_graph_context, state)
                self.assertIs(module.experts._hcu_normal_graph_context, state)
                raise RuntimeError("test failure")
        self.assertFalse(arena.active)
        self.assertFalse(module._hcu_normal_graph_active)
        self.assertIsNone(dispatcher._hcu_normal_graph_context)
        self.assertIsNone(module.experts._hcu_normal_graph_context)
        self.assertIsNone(state.recv_ids)
        self.assertIsNone(state.recv_weights)

    def test_reentrant_arena_use_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Concurrent"):
            with normal._active(SimpleNamespace(), SimpleNamespace(),
                                SimpleNamespace(active=True), SimpleNamespace()):
                self.fail("concurrent context entered")

    def test_off_and_recursive_calls_do_not_read_forward_batch(self):
        with patch.object(normal, "MODE", "off"):
            self.assertIsNone(normal.maybe_forward(object(), None, None))
        with patch.object(normal, "MODE", "graph"):
            for guard in ("_hcu_normal_graph_active", "_tail_graph_active"):
                module = SimpleNamespace(**{guard: True})
                self.assertIsNone(normal.maybe_forward(module, None, None))

    def test_bucket_limits_never_exceed_reserved_capacity(self):
        with patch.object(normal, "BUCKETED", True), patch.object(
            normal, "EXTENDED_BATCHES", True
        ):
            for rows in (0, 1, 63, 64, 80, 864, 992, 1024, 4046, 4096, 4097):
                result = normal.bucket_size(rows)
                if result is not None:
                    self.assertGreaterEqual(result, rows)
                    self.assertLessEqual(result, normal.RESERVE_MAX_M)
                    self.assertLessEqual(result * 8, rows * 9)


if __name__ == "__main__":
    unittest.main()
