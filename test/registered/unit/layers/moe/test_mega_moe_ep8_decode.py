"""CPU tests for EP8 graph selection, workspace sharing and router output."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import mega_moe as mm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils import capture_mode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def layer():
    return SimpleNamespace(
        config=SimpleNamespace(
            model_type="glm_moe_dsa",
            hidden_size=6144,
            moe_intermediate_size=2048,
            num_experts_per_tok=8,
        ),
        experts=SimpleNamespace(
            _mega_moe_nvfp4=False,
            _mega_moe_mma_type="mxf4xmxf4",
            num_experts=256,
            moe_runner_config=SimpleNamespace(swiglu_limit=None),
            mega_l1_weights=object(),
            mega_l2_weights=object(),
        ),
        mega_shared_l1_weights=None,
        num_fused_shared_experts=0,
        topk=SimpleNamespace(is_draft=False),
    )


class TestEP8Decode(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.moe = layer()
        self.parallel = SimpleNamespace(
            tp_size=8,
            attn_cp_size=8,
            moe_ep_group=SimpleNamespace(
                device_group=Mock(size=lambda: 8), cpu_group=object()
            ),
        )
        self.fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        def vote(out, local, group):
            self.assertIs(group, self.parallel.moe_ep_group.cpu_group)
            out[:] = [local] * len(out)

        self.vote = self.enterContext(
            patch.object(torch.distributed, "all_gather_object", side_effect=vote)
        )
        self.enterContext(patch.object(mm, "_is_sail", True))
        self.enterContext(patch.object(mm, "get_parallel", return_value=self.parallel))
        self.cap = self.enterContext(
            patch.object(
                mm.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK,
                "get",
                return_value=128,
            )
        )
        self.enabled = self.enterContext(
            patch.object(
                mm.envs.SGLANG_OPT_DEEPGEMM_EP8_DECODE, "get", return_value=True
            )
        )

    def test_layer_eligibility(self):
        m = self.moe
        self.assertTrue(mm._supports_ep8_decode(m, self.parallel))
        for obj, key, value in (
            (self.parallel, "attn_cp_size", 4),
            (self.parallel, "tp_size", 16),
            (m.config, "model_type", "deepseek_v4"),
            (m.config, "num_experts_per_tok", 6),
            (m.config, "hidden_size", 4096),
            (m.config, "moe_intermediate_size", 1536),
            (m.experts, "num_experts", 128),
            (m.experts, "_mega_moe_mma_type", "fp8xmxfp4"),
            (m.experts.moe_runner_config, "swiglu_limit", 7.0),
            (m, "num_fused_shared_experts", 1),
            (m, "mega_shared_l1_weights", object()),
            (m.topk, "is_draft", True),
        ):
            with self.subTest(key=key), patch.object(obj, key, value):
                self.assertFalse(mm._supports_ep8_decode(m, self.parallel))

    def test_extended_layouts_and_graph_labels(self):
        for name, h, i, e, k, limit, label in (
            ("deepseek_v4", 4096, 2048, 256, 6, 10.0, None),
            ("qwen4_exp_text", 2560, 640, 512, 10, None, "ep8_short"),
        ):
            m = layer()
            m.config.model_type = name
            m.config.hidden_size = h
            m.config.moe_intermediate_size = i
            m.config.num_experts_per_tok = k
            m.experts.num_experts = e
            m.experts.moe_runner_config.swiglu_limit = limit
            factory = Mock()
            with patch.object(mm, "_load_ep8_decode", return_value=factory):
                mm._prepare_ep8_decode([m])
            factory.assert_any_call(self.parallel.moe_ep_group.device_group, 64, topk=k)
            with patch.object(mm, "get_is_capture_mode", return_value=True):
                for variant in (None, "dense", "sparse", "ep8_short", "ep8_standard"):
                    with patch.object(
                        capture_mode,
                        "get_capture_attention_variant",
                        return_value=variant,
                    ):
                        self.assertIs(
                            mm._ep8_decode_plan(m, self.fb, 64, None, None),
                            m._mega_ep8_plans[64] if variant == label else None,
                        )
            m.experts.moe_runner_config.swiglu_limit = 7
            self.assertFalse(mm._supports_ep8_decode(m, self.parallel))

    def test_qwen_kv_boundary(self):
        from sglang.srt.layers.attention.graph_variants import (
            EP8_SHORT,
            EP8_STANDARD,
            SeqLenBucketGraphVariants,
        )

        policy = SeqLenBucketGraphVariants(
            graph_limits=((EP8_SHORT, 2048),), fallback_label=EP8_STANDARD
        )
        for lengths, label in (
            (None, EP8_STANDARD),
            ([], EP8_STANDARD),
            ([1, 2048], EP8_SHORT),
            ([2, 2049], EP8_STANDARD),
            ([512], EP8_SHORT),
        ):
            fb = SimpleNamespace(
                seq_lens_cpu=None if lengths is None else torch.tensor(lengths)
            )
            self.assertEqual(policy.select(fb), label)

    def test_graph_selection(self):
        self.moe._mega_ep8_plans = {64: object(), 128: object()}

        def select(n=128, routing=None, stats=None):
            return mm._ep8_decode_plan(self.moe, self.fb, n, routing, stats)

        with patch.object(
            capture_mode, "get_capture_attention_variant", return_value="dense"
        ):
            with patch.object(mm, "get_is_capture_mode", return_value=False):
                self.assertIsNone(select())
            with patch.object(mm, "get_is_capture_mode", return_value=True):
                for n in (0, 1, 32, 63, 64, 96, 128, 129):
                    self.assertIs(select(n), self.moe._mega_ep8_plans.get(n))
                self.assertIsNone(select(stats=object()))
                self.assertIsNone(select(routing=SimpleNamespace(in_buffer=True)))
                for mode in (
                    ForwardMode.EXTEND,
                    ForwardMode.IDLE,
                    ForwardMode.TARGET_VERIFY,
                ):
                    with patch.object(self.fb, "forward_mode", mode):
                        self.assertIsNone(select())
        for label in (None, "sparse"):
            with (
                patch.object(mm, "get_is_capture_mode", return_value=True),
                patch.object(
                    capture_mode, "get_capture_attention_variant", return_value=label
                ),
            ):
                self.assertIsNone(select())

    def test_opt_in_and_plan_sharing(self):
        layers = [self.moe, layer()]
        factory = Mock(side_effect=[object(), object()])
        with patch.object(mm, "_load_ep8_decode", return_value=factory) as load:
            self.enabled.return_value = False
            mm._prepare_ep8_decode(layers)
            load.assert_not_called()
            self.assertFalse(hasattr(self.moe, "_mega_ep8_plans"))
            self.enabled.return_value = True
            mm._prepare_ep8_decode(layers)
            self.assertEqual(factory.call_count, 2)
            self.assertIs(layers[0]._mega_ep8_plans, layers[1]._mega_ep8_plans)
            self.assertEqual(set(layers[0]._mega_ep8_plans), {64, 128})

    def test_missing_module_old_extension_and_unsupported_device(self):
        for module in (
            None,
            SimpleNamespace(EP8Decode=object),
            SimpleNamespace(EP8Decode=Mock(supports_device=lambda: False)),
        ):
            with (
                self.subTest(module=module),
                patch.dict(sys.modules, {"deep_gemm.mega.ep8_decode": module}),
            ):
                mm._prepare_ep8_decode([self.moe])
                self.assertFalse(hasattr(self.moe, "_mega_ep8_plans"))

    def test_peer_disagreement_precedes_allocation(self):
        for mismatch in ((1, (), (64, 128)), (1, (0,), (64,)), (2, (1,), (64, 128))):

            def vote(out, local, group):
                out[:] = [local] * 7 + [mismatch]

            self.vote.side_effect = vote
            factory = Mock()
            with patch.object(mm, "_load_ep8_decode", return_value=factory):
                mm._prepare_ep8_decode([self.moe])
                factory.assert_not_called()
                self.assertFalse(hasattr(self.moe, "_mega_ep8_plans"))

    def test_capacity_and_fatal_allocation_error(self):
        with patch.object(mm, "_load_ep8_decode", return_value=Mock()) as load:
            self.cap.return_value = 32
            mm._prepare_ep8_decode([self.moe])
            load.return_value.assert_not_called()
            self.cap.return_value = 64
            mm._prepare_ep8_decode([self.moe])
            self.assertEqual(tuple(self.moe._mega_ep8_plans), (64,))
            load.return_value.side_effect = RuntimeError("allocation failed")
            with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                mm._prepare_ep8_decode([layer()])

    def test_non_replicated_topology_keeps_standard_path(self):
        self.parallel.attn_cp_size = 4
        mm._prepare_ep8_decode([self.moe])
        self.vote.assert_not_called()
        self.assertFalse(hasattr(self.moe, "_mega_ep8_plans"))

    @patch.dict(sys.modules, {"deep_gemm": Mock()})
    def test_fused_routing(self):
        for k, h, intermediate in ((6, 4096, 2048), (10, 2560, 640)):
            ids = torch.arange(k, dtype=torch.int32).repeat(64, 1)
            weights = torch.full((64, k), 0.1)
            for direct in (False, True):
                plan = Mock(fused_routing_topk=(6, 10) if direct else ())
                mm.run_mega_routed_experts(
                    self.moe.experts,
                    torch.zeros((64, h), dtype=torch.bfloat16),
                    ids,
                    weights,
                    hidden_size=h,
                    intermediate_size=intermediate,
                    top_k=k,
                    num_tokens=64,
                    routed_scaling_factor=2.5,
                    buf=object(),
                    ep8_plan=plan,
                )
                received, values = plan.call_args.args[1:3]
                if direct:
                    self.assertIs(received, ids)
                    self.assertIs(values, weights)
                    self.assertEqual(plan.call_args.kwargs, {"routing_scale": 2.5})
                else:
                    torch.testing.assert_close(received, ids.long())
                    torch.testing.assert_close(values, weights * 2.5)
                    self.assertFalse(plan.call_args.kwargs)

    @patch.dict(sys.modules, {"deep_gemm": Mock()})
    def test_weight_reuse_and_scaling_once(self):
        plan = Mock(side_effect=lambda *args: args[-1])
        x = torch.zeros((64, 6144), dtype=torch.bfloat16)
        ids = torch.arange(8, dtype=torch.int32).expand(64, 8)
        weights = torch.full((64, 8), 0.125)
        experts = self.moe.experts
        y = mm.run_mega_routed_experts(
            experts,
            x,
            ids,
            weights,
            hidden_size=6144,
            intermediate_size=2048,
            top_k=8,
            num_tokens=64,
            routed_scaling_factor=2.5,
            buf=object(),
            ep8_plan=plan,
        )
        x_in, i, w, w1, w2, out = plan.call_args.args
        self.assertIs(x_in, x)
        self.assertTrue(i.is_contiguous())
        torch.testing.assert_close(i, ids.long())
        torch.testing.assert_close(w, weights * 2.5)
        self.assertIs(w1, experts.mega_l1_weights)
        self.assertIs(w2, experts.mega_l2_weights)
        self.assertIs(out, y)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertEqual(y.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
