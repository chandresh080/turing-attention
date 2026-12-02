"""Diagnostics for CUDA stream handling and device-wide synchronisation.

These tests do not modify the extension.  They record the behaviour of the
current launchers so that later phases can compare against it:

* kernels are launched on the legacy default stream;
* every launcher calls ``cudaDeviceSynchronize()``;
* therefore the current PyTorch stream is not the execution stream, and the
  host blocks on unrelated device work.

Where a limitation cannot be asserted as a pass/fail (CUDA graph capture), the
test records the observation and deliberately does not claim support.
"""

import pathlib
import sys
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import _harness as H  # noqa: E402

RECORDER = H.Recorder("cuda_integration")

SLEEP_CYCLES = int(5e8)  # roughly 0.3 s on a T4 at ~1.6 GHz
BLOCK_THRESHOLD_S = 0.05


@unittest.skipUnless(
    H.CUDA_AVAILABLE and H.EXT_AVAILABLE,
    "requires a CUDA device and the built turing_attention_cuda extension",
)
class CudaIntegrationTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def test_non_default_stream_produces_correct_output(self):
        Q, K, V = H.make_qkv(1, 8, 129, 64, seed=21)
        scale = 1.0 / 8.0
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            out = H.flash_attention_forward(Q, K, V, causal=True, scale=scale)
        torch.cuda.synchronize()

        ref = H.fp32_reference(Q, K, V, causal=True, scale=scale)
        metrics = H.error_metrics(out, ref)
        RECORDER.add(
            case="non-default PyTorch stream",
            backend="turing_attention",
            reference="fp32",
            batch=1,
            q_heads=8,
            kv_heads=8,
            seq_len=129,
            head_dim=64,
            causal=True,
            dtype="float16",
            status="pass" if metrics["allclose"] else "fail",
            note="Launch ignores the stream but cudaDeviceSynchronize makes the "
                 "result usable; this is not evidence of correct stream ordering.",
            **metrics,
        )
        self.assertTrue(metrics["allclose"], metrics)

    def test_host_blocks_on_unrelated_stream_work(self):
        if not hasattr(torch.cuda, "_sleep"):
            self.skipTest("torch.cuda._sleep is unavailable in this PyTorch build")

        Q, K, V = H.make_qkv(1, 8, 128, 64, seed=22)
        scale = 1.0 / 8.0
        side = torch.cuda.Stream()

        # Warm up the kernel so first-call initialisation is not measured.
        H.flash_attention_forward(Q, K, V, causal=False, scale=scale)
        torch.cuda.synchronize()

        with torch.cuda.stream(side):
            torch.cuda._sleep(SLEEP_CYCLES)

        start = time.perf_counter()
        H.flash_attention_forward(Q, K, V, causal=False, scale=scale)
        blocked_s = time.perf_counter() - start
        torch.cuda.synchronize()

        with torch.cuda.stream(side):
            torch.cuda._sleep(SLEEP_CYCLES)

        start = time.perf_counter()
        F.scaled_dot_product_attention(Q, K, V, is_causal=False, scale=scale)
        sdpa_host_s = time.perf_counter() - start
        torch.cuda.synchronize()

        print(
            f"\n[stream] turing_attention host call blocked for {blocked_s:.3f} s; "
            f"SDPA returned in {sdpa_host_s:.4f} s while the side stream was busy"
        )
        RECORDER.add(
            case="host blocking while an unrelated side stream is busy",
            backend="turing_attention",
            reference="wall clock",
            batch=1,
            q_heads=8,
            kv_heads=8,
            seq_len=128,
            head_dim=64,
            causal=False,
            dtype="float16",
            status="observed",
            note=f"blocked_s={blocked_s:.4f}; sdpa_host_s={sdpa_host_s:.4f}",
            max_abs_err=None,
            mean_abs_err=None,
            max_rel_err=None,
            mean_rel_err=None,
        )
        self.assertGreater(
            blocked_s, BLOCK_THRESHOLD_S,
            "expected the launcher's cudaDeviceSynchronize() to wait for the "
            "side-stream sleep; if this fails, re-check the source",
        )

    def test_cuda_graph_capture_limitation(self):
        if not hasattr(torch.cuda, "CUDAGraph"):
            self.skipTest("CUDA graphs are unavailable in this PyTorch build")

        Q, K, V = H.make_qkv(1, 8, 128, 64, seed=23)
        scale = 1.0 / 8.0
        graph = torch.cuda.CUDAGraph()
        captured = False
        error = None

        try:
            with torch.cuda.graph(graph):
                H.flash_attention_forward(Q, K, V, causal=False, scale=scale)
            captured = True
        except Exception as exc:  # noqa: BLE001 - recording is the point
            error = f"{type(exc).__name__}: {exc}"
        finally:
            torch.cuda.synchronize()

        print(
            f"\n[graph] captured={captured} error={error!r}. "
            "A launcher that calls cudaDeviceSynchronize() cannot be captured "
            "reliably; this diagnostic records the observed behaviour."
        )
        RECORDER.add(
            case="CUDA graph capture",
            backend="turing_attention",
            reference="diagnostic",
            batch=1,
            q_heads=8,
            kv_heads=8,
            seq_len=128,
            head_dim=64,
            causal=False,
            dtype="float16",
            status="observed",
            note=f"captured={captured}; error={error}",
            max_abs_err=None,
            mean_abs_err=None,
            max_rel_err=None,
            mean_rel_err=None,
        )
        # Intentionally no assertion: the Phase 2 goal is to document the
        # limitation, not to require or forbid capture.


if __name__ == "__main__":
    unittest.main(verbosity=2)
