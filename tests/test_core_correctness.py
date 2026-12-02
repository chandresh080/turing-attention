"""Core attention correctness against FP32 and PyTorch SDPA references."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402

import _harness as H  # noqa: E402

RECORDER = H.Recorder("core")

# Short, medium and long sequences; both head dimensions; causal and non-causal.
CASES = [
    (1, 1, 1, 64, False),
    (1, 1, 16, 64, True),
    (1, 8, 64, 64, False),
    (1, 8, 128, 64, True),
    (2, 8, 128, 64, False),
    (1, 16, 256, 64, True),
    (2, 8, 512, 64, False),
    (1, 8, 1024, 64, True),
    (1, 2, 63, 64, True),
    (1, 8, 64, 128, False),
    (1, 8, 128, 128, True),
    (2, 8, 256, 128, False),
    (1, 16, 512, 128, True),
    (1, 8, 1024, 128, False),
]


@unittest.skipUnless(H.CUDA_AVAILABLE, "requires a CUDA device")
class ExtensionBuildTest(unittest.TestCase):
    """A GPU host with an unbuilt extension must fail, not silently skip."""

    def test_extension_is_importable(self):
        self.assertTrue(
            H.EXT_AVAILABLE,
            "CUDA is available but turing_attention_cuda could not be imported. "
            "Build the extension on the SM75 host before running the GPU suite "
            "(see docs/T4_SETUP.md); skipping here would hide a broken build.",
        )


@unittest.skipUnless(
    H.CUDA_AVAILABLE and H.EXT_AVAILABLE,
    "requires a CUDA device and the built turing_attention_cuda extension",
)
class CoreCorrectnessTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def _check(self, batch, heads, seq_len, head_dim, causal, *, scale=None, seed=0):
        Q, K, V = H.make_qkv(batch, heads, seq_len, head_dim, seed=seed)
        effective_scale = scale if scale is not None else 1.0 / (head_dim ** 0.5)

        ref = H.fp32_reference(Q, K, V, causal=causal, scale=effective_scale)
        sdpa = H.sdpa_reference(Q, K, V, causal=causal, scale=effective_scale)
        out = H.flash_attention_forward(Q, K, V, causal=causal, scale=effective_scale)

        self.assertEqual(out.shape, Q.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertTrue(out.is_cuda)

        case = (
            f"B={batch} H={heads} N={seq_len} d={head_dim} "
            f"causal={causal} scale={effective_scale:.6g}"
        )
        for reference_name, reference in (("fp32", ref), ("sdpa_default", sdpa)):
            metrics = H.error_metrics(out, reference)
            RECORDER.add(
                case=case,
                backend="turing_attention",
                reference=reference_name,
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
            self.assertTrue(
                metrics["allclose"] and metrics["finite"],
                f"{case} vs {reference_name}: {metrics}",
            )

    def test_core_matrix(self):
        for batch, heads, seq_len, head_dim, causal in CASES:
            with self.subTest(batch=batch, heads=heads, n=seq_len, d=head_dim, causal=causal):
                self._check(batch, heads, seq_len, head_dim, causal)

    def test_custom_scale(self):
        for causal in (False, True):
            with self.subTest(causal=causal):
                self._check(1, 8, 257, 64, causal, scale=0.07)

    def test_noncontiguous_inputs(self):
        for causal in (False, True):
            with self.subTest(causal=causal):
                Q, K, V = H.make_noncontiguous_qkv(1, 8, 129, 64, seed=7)
                scale = 1.0 / 8.0
                ref = H.fp32_reference(
                    Q.contiguous(), K.contiguous(), V.contiguous(),
                    causal=causal, scale=scale,
                )
                out = H.flash_attention_forward(Q, K, V, causal=causal, scale=scale)
                metrics = H.error_metrics(out, ref)
                RECORDER.add(
                    case=f"noncontiguous causal={causal}",
                    backend="turing_attention",
                    reference="fp32",
                    batch=1,
                    q_heads=8,
                    kv_heads=8,
                    seq_len=129,
                    head_dim=64,
                    causal=causal,
                    dtype="float16",
                    status="pass" if metrics["allclose"] and metrics["finite"] else "fail",
                    **metrics,
                )
                self.assertTrue(
                    metrics["allclose"] and metrics["finite"],
                    f"non-contiguous causal={causal}: {metrics}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
