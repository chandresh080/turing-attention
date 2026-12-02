"""Irregular sequence lengths: partial tiles, final Q tiles and final KV tiles."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402

import _harness as H  # noqa: E402

RECORDER = H.Recorder("irregular")

# Values around the 32/64 tile boundaries plus the lengths called out in the
# Phase 2 brief.  Both kernels are exercised because their tiles differ.
LENGTHS = [1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 511, 512, 513]
HEAD_DIMS = [64, 128]
CAUSALS = [False, True]
BATCH = 1
HEADS = 2


@unittest.skipUnless(
    H.CUDA_AVAILABLE and H.EXT_AVAILABLE,
    "requires a CUDA device and the built turing_attention_cuda extension",
)
class IrregularLengthTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def test_irregular_lengths(self):
        for head_dim in HEAD_DIMS:
            scale = 1.0 / (head_dim ** 0.5)
            for causal in CAUSALS:
                for seq_len in LENGTHS:
                    case = f"N={seq_len} d={head_dim} causal={causal}"
                    with self.subTest(case=case):
                        Q, K, V = H.make_qkv(
                            BATCH, HEADS, seq_len, head_dim, seed=seq_len + head_dim
                        )
                        out = H.flash_attention_forward(
                            Q, K, V, causal=causal, scale=scale
                        )
                        ref = H.fp32_reference(Q, K, V, causal=causal, scale=scale)
                        metrics = H.error_metrics(out, ref)

                        status = (
                            "pass"
                            if metrics["allclose"] and metrics["finite"]
                            else "fail"
                        )
                        RECORDER.add(
                            case=case,
                            backend="turing_attention",
                            reference="fp32",
                            batch=BATCH,
                            q_heads=HEADS,
                            kv_heads=HEADS,
                            seq_len=seq_len,
                            head_dim=head_dim,
                            causal=causal,
                            dtype="float16",
                            status=status,
                            **metrics,
                        )

                        # Explicit boundary checks in addition to the numeric one.
                        self.assertEqual(out.shape, Q.shape)
                        self.assertTrue(torch.isfinite(out).all().item())
                        self.assertTrue(
                            metrics["allclose"],
                            f"{case}: max_abs_err={metrics['max_abs_err']:.6g}",
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
