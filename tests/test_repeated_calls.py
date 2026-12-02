"""Repeated forward calls: consistency, state retention and memory growth."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402

import _harness as H  # noqa: E402

RECORDER = H.Recorder("repeated_calls")

# (batch, heads, seq_len, head_dim, causal)
CYCLE = [
    (1, 8, 128, 64, False),
    (1, 8, 129, 64, True),
    (2, 8, 256, 64, False),
    (1, 4, 65, 128, True),
    (1, 16, 512, 64, False),
]

ITERATIONS = 40
MEMORY_GROWTH_LIMIT_MB = 64.0
PEAK_GROWTH_LIMIT_MB = 256.0


@unittest.skipUnless(
    H.CUDA_AVAILABLE and H.EXT_AVAILABLE,
    "requires a CUDA device and the built turing_attention_cuda extension",
)
class RepeatedCallTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def test_repeated_forward_calls(self):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        for index in range(ITERATIONS):
            batch, heads, seq_len, head_dim, causal = CYCLE[index % len(CYCLE)]
            seed = 1000 + index
            case = (
                f"iter={index} B={batch} H={heads} N={seq_len} "
                f"d={head_dim} causal={causal}"
            )
            with self.subTest(case=case):
                Q, K, V = H.make_qkv(batch, heads, seq_len, head_dim, seed=seed)
                scale = 1.0 / (head_dim ** 0.5)
                out = H.flash_attention_forward(Q, K, V, causal=causal, scale=scale)
                ref = H.fp32_reference(Q, K, V, causal=causal, scale=scale)
                metrics = H.error_metrics(out, ref)
                RECORDER.add(
                    case=case,
                    backend="turing_attention",
                    reference="fp32",
                    batch=batch,
                    q_heads=heads,
                    kv_heads=heads,
                    seq_len=seq_len,
                    head_dim=head_dim,
                    causal=causal,
                    dtype="float16",
                    status="pass" if metrics["allclose"] and metrics["finite"] else "fail",
                    **metrics,
                )
                self.assertTrue(metrics["allclose"], f"{case}: {metrics}")

            del Q, K, V, out, ref

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        final_allocated = torch.cuda.memory_allocated()
        peak_allocated = torch.cuda.max_memory_allocated()
        growth_mb = (final_allocated - baseline_allocated) / (1024 * 1024)
        peak_growth_mb = (peak_allocated - baseline_allocated) / (1024 * 1024)

        print(
            f"\n[memory] allocated growth={growth_mb:.3f} MB, "
            f"peak growth={peak_growth_mb:.3f} MB over {ITERATIONS} calls"
        )
        self.assertLess(
            growth_mb, MEMORY_GROWTH_LIMIT_MB,
            f"allocated memory grew by {growth_mb:.1f} MB",
        )
        self.assertLess(
            peak_growth_mb, PEAK_GROWTH_LIMIT_MB,
            f"peak memory grew by {peak_growth_mb:.1f} MB",
        )

    def test_same_input_is_deterministic(self):
        Q, K, V = H.make_qkv(1, 8, 129, 64, seed=77)
        scale = 1.0 / 8.0
        first = H.flash_attention_forward(Q, K, V, causal=True, scale=scale)
        torch.cuda.synchronize()
        for attempt in range(5):
            again = H.flash_attention_forward(Q, K, V, causal=True, scale=scale)
            self.assertTrue(
                torch.equal(first, again),
                f"call {attempt + 2} differs bitwise from the first call",
            )
        RECORDER.add(
            case="same input, six calls, bitwise equality",
            backend="turing_attention",
            reference="first call",
            batch=1,
            q_heads=8,
            kv_heads=8,
            seq_len=129,
            head_dim=64,
            causal=True,
            dtype="float16",
            status="pass",
            max_abs_err=0.0,
            mean_abs_err=0.0,
            max_rel_err=0.0,
            mean_rel_err=0.0,
        )

    def test_interleaved_shapes_do_not_leak_state(self):
        A = H.make_qkv(1, 8, 128, 64, seed=11)
        B = H.make_qkv(1, 4, 65, 128, seed=12)
        scale_a = 1.0 / 8.0
        scale_b = 1.0 / (128 ** 0.5)

        first_a = H.flash_attention_forward(*A, causal=False, scale=scale_a)
        H.flash_attention_forward(*B, causal=True, scale=scale_b)
        second_a = H.flash_attention_forward(*A, causal=False, scale=scale_a)

        self.assertTrue(torch.equal(first_a, second_a))
        ref_a = H.fp32_reference(*A, causal=False, scale=scale_a)
        metrics = H.error_metrics(second_a, ref_a)
        RECORDER.add(
            case="interleaved shapes A-B-A",
            backend="turing_attention",
            reference="fp32",
            batch=1,
            q_heads=8,
            kv_heads=8,
            seq_len=128,
            head_dim=64,
            causal=False,
            dtype="float16",
            status="pass" if metrics["allclose"] else "fail",
            **metrics,
        )
        self.assertTrue(metrics["allclose"], metrics)


if __name__ == "__main__":
    unittest.main(verbosity=2)
