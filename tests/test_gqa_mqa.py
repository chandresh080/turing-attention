"""Grouped-query and multi-query attention validation."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402

import _harness as H  # noqa: E402

RECORDER = H.Recorder("gqa_mqa")

# (batch, q_heads, kv_heads, seq_len, head_dim, causal, seed)
GQA_CASES = [
    (1, 8, 8, 128, 64, False, 0),   # MHA control
    (1, 16, 4, 128, 64, True, 1),   # GQA 4:1, causal
    (1, 32, 8, 256, 64, False, 2),  # GQA 4:1
    (1, 8, 1, 128, 64, False, 3),   # MQA
    (1, 8, 1, 257, 64, True, 4),    # MQA, irregular length
    (1, 4, 2, 64, 128, True, 5),    # GQA, d=128
    (2, 16, 4, 256, 64, False, 6),  # GQA, multiple batches
]


class ExpansionSemanticsTests(unittest.TestCase):
    """CPU-only checks of the public API's K/V expansion helper."""

    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def test_mha_is_a_noop(self):
        from turing_attention.ops import _expand_kv_for_gqa

        K = torch.randn(1, 8, 4, 64, dtype=torch.float16)
        V = torch.randn(1, 8, 4, 64, dtype=torch.float16)
        Q = torch.randn(1, 8, 4, 64, dtype=torch.float16)
        K2, V2 = _expand_kv_for_gqa(Q, K, V)
        self.assertIs(K2, K)
        self.assertIs(V2, V)
        RECORDER.add(
            case="MHA expansion is a no-op",
            backend="python_api",
            reference="identity",
            batch=1,
            q_heads=8,
            kv_heads=8,
            seq_len=4,
            head_dim=64,
            causal=None,
            dtype="float16",
            status="pass",
            max_abs_err=0.0,
            mean_abs_err=0.0,
            max_rel_err=0.0,
            mean_rel_err=0.0,
        )

    def test_repeat_interleave_grouping(self):
        from turing_attention.ops import _expand_kv_for_gqa

        Q = torch.zeros(1, 8, 3, 64, dtype=torch.float16)
        K = torch.arange(2 * 3 * 64, dtype=torch.float16).reshape(1, 2, 3, 64)
        V = -K
        K2, V2 = _expand_kv_for_gqa(Q, K, V)
        self.assertEqual(K2.shape, (1, 8, 3, 64))
        self.assertEqual(V2.shape, (1, 8, 3, 64))
        for head in range(8):
            source = head // 4
            self.assertTrue(torch.equal(K2[:, head], K[:, source]))
            self.assertTrue(torch.equal(V2[:, head], V[:, source]))
        RECORDER.add(
            case="GQA repeat_interleave grouping",
            backend="python_api",
            reference="manual group mapping",
            batch=1,
            q_heads=8,
            kv_heads=2,
            seq_len=3,
            head_dim=64,
            causal=None,
            dtype="float16",
            status="pass",
            max_abs_err=0.0,
            mean_abs_err=0.0,
            max_rel_err=0.0,
            mean_rel_err=0.0,
        )

    def test_indivisible_heads_raise(self):
        from turing_attention.ops import _expand_kv_for_gqa

        Q = torch.zeros(1, 8, 3, 64, dtype=torch.float16)
        K = torch.zeros(1, 3, 3, 64, dtype=torch.float16)
        V = torch.zeros(1, 3, 3, 64, dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, "not divisible"):
            _expand_kv_for_gqa(Q, K, V)
        RECORDER.add(
            case="indivisible GQA heads",
            backend="python_api",
            reference="error path",
            batch=1,
            q_heads=8,
            kv_heads=3,
            seq_len=3,
            head_dim=64,
            causal=None,
            dtype="float16",
            status="pass",
            note="RuntimeError: heads not divisible",
        )


@unittest.skipUnless(
    H.CUDA_AVAILABLE and H.EXT_AVAILABLE,
    "requires a CUDA device and the built turing_attention_cuda extension",
)
class GQAMQACorrectnessTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def _measure_peak_increment(self, fn):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        return out, (peak - before) / (1024 * 1024)

    def test_gqa_mqa_outputs(self):
        for batch, q_heads, kv_heads, seq_len, head_dim, causal, seed in GQA_CASES:
            case = (
                f"B={batch} Hq={q_heads} Hkv={kv_heads} N={seq_len} "
                f"d={head_dim} causal={causal}"
            )
            with self.subTest(case=case):
                scale = 1.0 / (head_dim ** 0.5)
                Q, K, V = H.make_qkv(
                    batch, q_heads, seq_len, head_dim,
                    kv_heads=kv_heads, seed=seed,
                )
                Ke, Ve = H.expand_kv(K, V, q_heads)

                expected_expansion_mb = (
                    2 * batch * q_heads * seq_len * head_dim * 2 / (1024 * 1024)
                )

                out, peak_increment_mb = self._measure_peak_increment(
                    lambda: H.flash_attention_forward(
                        Q, K, V, causal=causal, scale=scale
                    )
                )

                ref = H.fp32_reference(Q, Ke, Ve, causal=causal, scale=scale)
                sdpa = H.sdpa_reference(Q, Ke, Ve, causal=causal, scale=scale)

                for reference_name, reference in (("fp32", ref), ("sdpa_default", sdpa)):
                    metrics = H.error_metrics(out, reference)
                    status = (
                        "pass"
                        if metrics["allclose"] and metrics["finite"]
                        else "fail"
                    )
                    RECORDER.add(
                        case=case,
                        backend="turing_attention",
                        reference=reference_name,
                        batch=batch,
                        q_heads=q_heads,
                        kv_heads=kv_heads,
                        seq_len=seq_len,
                        head_dim=head_dim,
                        causal=causal,
                        dtype="float16",
                        peak_increment_mb=round(peak_increment_mb, 3),
                        expected_expansion_mb=round(expected_expansion_mb, 3),
                        status=status,
                        **metrics,
                    )
                    self.assertTrue(
                        metrics["allclose"] and metrics["finite"],
                        f"{case} vs {reference_name}: {metrics}",
                    )

                self.assertEqual(out.shape, (batch, q_heads, seq_len, head_dim))
                if q_heads != kv_heads:
                    # The expansion allocates K and V copies; the measured peak
                    # should be at least the theoretical size of those copies.
                    self.assertGreaterEqual(
                        peak_increment_mb,
                        expected_expansion_mb * 0.9,
                        f"{case}: peak increment {peak_increment_mb:.1f} MB is below "
                        f"the expected expansion {expected_expansion_mb:.1f} MB",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
