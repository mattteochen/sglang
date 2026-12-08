"""Unit tests for the FlashInfer SwapAB CUDA-graph cold-L2 autotune bridge."""

from __future__ import annotations

import contextlib
import dataclasses
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SWAPAB_OP = "CuteDslMoEWrapper::run::w4a4::Swiglu::SwapAB"
NON_SWAPAB_OP = "CuteDslMoEWrapper::run::w4a4::Swiglu"


@dataclasses.dataclass(kw_only=True, unsafe_hash=True)
class _FakeTuningConfig:
    use_cold_l2_cache: bool = True
    use_cuda_graph: bool = False


class _FakeRunner:
    def __init__(self, *, use_cuda_graph: bool = False):
        self.use_cuda_graph = use_cuda_graph
        self.tuning_config = _FakeTuningConfig(
            use_cold_l2_cache=True,
            use_cuda_graph=use_cuda_graph,
        )


class TestSwapABCudaGraphAutotune(unittest.TestCase):
    def setUp(self):
        self.recorded = []
        recorded = self.recorded

        class FakeAutoTuner:
            def __init__(self, *, is_tuning_mode: bool = True):
                self.is_tuning_mode = is_tuning_mode

            def choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs):
                recorded.append((custom_op, tuning_config))
                return runners[0], 0

        self.auto_tuner_cls = FakeAutoTuner
        self.orig_choose_one = FakeAutoTuner.choose_one

        self.fi_pkg = types.ModuleType("flashinfer")
        fi_autotuner = types.ModuleType("flashinfer.autotuner")
        fi_autotuner.AutoTuner = FakeAutoTuner
        self.fi_pkg.autotuner = fi_autotuner

        for ctx in (
            envs.SGLANG_FLASHINFER_SWAPAB_AUTOTUNE_CUDA_GRAPH.override(True),
            patch.dict(
                sys.modules,
                {"flashinfer": self.fi_pkg, "flashinfer.autotuner": fi_autotuner},
            ),
        ):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def test_enables_cuda_graph_for_swapab_cold_l2_without_mutating_runner(self):
        runner = _FakeRunner(use_cuda_graph=False)
        tuner = self.auto_tuner_cls(is_tuning_mode=True)

        with autotune._swapab_cudagraph_autotune():
            self.assertIsNot(self.auto_tuner_cls.choose_one, self.orig_choose_one)
            tuner.choose_one(SWAPAB_OP, [runner], runner.tuning_config, ["x"])
            tuner.choose_one(
                custom_op=SWAPAB_OP,
                runners=[runner],
                tuning_config=runner.tuning_config,
                inputs=["y"],
            )
        self.assertIs(self.auto_tuner_cls.choose_one, self.orig_choose_one)

        self.assertEqual(len(self.recorded), 2)
        for _, seen_cfg in self.recorded:
            self.assertTrue(seen_cfg.use_cuda_graph)
            self.assertTrue(seen_cfg.use_cold_l2_cache)
            self.assertIsNot(seen_cfg, runner.tuning_config)
        self.assertFalse(runner.use_cuda_graph)
        self.assertFalse(runner.tuning_config.use_cuda_graph)

    def test_enables_cuda_graph_for_replay_lookup(self):
        runner = _FakeRunner(use_cuda_graph=False)
        replay_tuner = self.auto_tuner_cls(is_tuning_mode=False)

        with autotune._swapab_cudagraph_autotune():
            replay_tuner.choose_one(SWAPAB_OP, [runner], runner.tuning_config, ["x"])

        self.assertEqual(len(self.recorded), 1)
        _, seen_cfg = self.recorded[0]
        self.assertTrue(seen_cfg.use_cuda_graph)
        self.assertTrue(seen_cfg.use_cold_l2_cache)
        self.assertIsNot(seen_cfg, runner.tuning_config)
        self.assertFalse(runner.tuning_config.use_cuda_graph)

    def test_capture_with_flashinfer_replay_matches_policy_across_tune_and_strict_replay(
        self,
    ):
        runner = _FakeRunner(use_cuda_graph=False)
        saved_policies: dict[str, tuple[bool, bool]] = {}
        state = {"is_tuning_mode": False, "strict_replay": False, "report": None}

        class PolicyEnforcingAutoTuner:
            @property
            def is_tuning_mode(self):
                return state["is_tuning_mode"]

            def choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs):
                policy = (tuning_config.use_cold_l2_cache, tuning_config.use_cuda_graph)
                if self.is_tuning_mode:
                    saved_policies[custom_op] = policy
                    return runners[0], 1
                if state["strict_replay"]:
                    stored = saved_policies.get(custom_op)
                    if stored is None:
                        state["report"].misses.append("cache_miss")
                        raise RuntimeError("strict replay miss: cache_miss")
                    if stored != policy:
                        state["report"].misses.append("policy_mismatch")
                        raise RuntimeError("strict replay miss: policy_mismatch")
                return runners[0], 1

        @contextlib.contextmanager
        def fake_autotune_v2(mode, strict_replay=False, **kwargs):
            report = SimpleNamespace(misses=[])
            prev = dict(state)
            state["is_tuning_mode"] = mode == "tune"
            state["strict_replay"] = strict_replay
            state["report"] = report
            try:
                yield report
            finally:
                state.update(prev)

        self.fi_pkg.autotune_v2 = fake_autotune_v2
        self.fi_pkg.autotuner.AutoTuner = PolicyEnforcingAutoTuner
        orig_policy_choose_one = PolicyEnforcingAutoTuner.choose_one
        tuner = PolicyEnforcingAutoTuner()
        captures = 0
        tunes = 0

        def capture():
            nonlocal captures
            captures += 1
            tuner.choose_one(SWAPAB_OP, [runner], runner.tuning_config, ["x"])

        def forward():
            nonlocal tunes
            tunes += 1
            tuner.choose_one(SWAPAB_OP, [runner], runner.tuning_config, ["x"])

        decode_runner = SimpleNamespace(model_runner=SimpleNamespace())
        with (
            patch.object(autotune, "uses_flashinfer_capture_replay", return_value=True),
            patch.object(
                autotune, "_process_managed_cache_root", return_value="/tmp/fi-store"
            ),
            patch.object(
                autotune, "get_flashinfer_autotune_skip_ops", return_value=set()
            ),
        ):
            autotune.capture_with_flashinfer_replay(
                decode_runner, capture, forward, None
            )
            self.assertEqual(saved_policies[SWAPAB_OP], (True, True))
            self.assertEqual((captures, tunes), (2, 1))
            # A subsequent strict-replay capture hits without re-tuning.
            autotune.capture_with_flashinfer_replay(
                decode_runner, capture, forward, None
            )

        self.assertEqual((captures, tunes), (3, 1))
        self.assertIs(PolicyEnforcingAutoTuner.choose_one, orig_policy_choose_one)
        self.assertEqual(autotune._swapab_cg_patch_depth, 0)

    def test_noop_when_cuda_graph_already_enabled(self):
        runner = _FakeRunner(use_cuda_graph=True)
        tuner = self.auto_tuner_cls(is_tuning_mode=True)

        with autotune._swapab_cudagraph_autotune():
            tuner.choose_one(SWAPAB_OP, [runner], runner.tuning_config, ["x"])

        self.assertEqual(len(self.recorded), 1)
        self.assertIs(self.recorded[0][1], runner.tuning_config)

    def test_leaves_non_swapab_and_non_cold_l2_unchanged(self):
        runner = _FakeRunner(use_cuda_graph=False)
        warm_cfg = _FakeTuningConfig(use_cold_l2_cache=False, use_cuda_graph=False)
        tuning_tuner = self.auto_tuner_cls(is_tuning_mode=True)
        replay_tuner = self.auto_tuner_cls(is_tuning_mode=False)

        with autotune._swapab_cudagraph_autotune():
            tuning_tuner.choose_one(
                NON_SWAPAB_OP, [runner], runner.tuning_config, ["a"]
            )
            tuning_tuner.choose_one(SWAPAB_OP, [runner], warm_cfg, ["b"])
            replay_tuner.choose_one(
                NON_SWAPAB_OP, [runner], runner.tuning_config, ["c"]
            )
            replay_tuner.choose_one(SWAPAB_OP, [runner], warm_cfg, ["d"])

        self.assertEqual(
            [cfg for _, cfg in self.recorded],
            [runner.tuning_config, warm_cfg, runner.tuning_config, warm_cfg],
        )

    def test_env_opt_out_skips_patching(self):
        with (
            envs.SGLANG_FLASHINFER_SWAPAB_AUTOTUNE_CUDA_GRAPH.override(False),
            autotune._swapab_cudagraph_autotune(),
        ):
            self.assertIs(self.auto_tuner_cls.choose_one, self.orig_choose_one)

    def test_nested_contexts_and_exception_restore_choose_one(self):
        self.assertEqual(autotune._swapab_cg_patch_depth, 0)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with autotune._swapab_cudagraph_autotune():
                outer_patched = self.auto_tuner_cls.choose_one
                self.assertIsNot(outer_patched, self.orig_choose_one)
                self.assertEqual(autotune._swapab_cg_patch_depth, 1)
                with autotune._swapab_cudagraph_autotune():
                    self.assertIs(self.auto_tuner_cls.choose_one, outer_patched)
                    self.assertEqual(autotune._swapab_cg_patch_depth, 2)
                self.assertIs(self.auto_tuner_cls.choose_one, outer_patched)
                self.assertEqual(autotune._swapab_cg_patch_depth, 1)
                raise RuntimeError("boom")
        self.assertIs(self.auto_tuner_cls.choose_one, self.orig_choose_one)
        self.assertEqual(autotune._swapab_cg_patch_depth, 0)

        with autotune._swapab_cudagraph_autotune():
            self.assertIsNot(self.auto_tuner_cls.choose_one, self.orig_choose_one)
            self.assertEqual(autotune._swapab_cg_patch_depth, 1)
        self.assertIs(self.auto_tuner_cls.choose_one, self.orig_choose_one)
        self.assertEqual(autotune._swapab_cg_patch_depth, 0)


if __name__ == "__main__":
    unittest.main()
