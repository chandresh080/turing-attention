"""Input validation: failures must be understandable, not obscure CUDA errors."""

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402

import _harness as H  # noqa: E402

RECORDER = H.Recorder("input_validation")

CUDA_ONLY = unittest.skipUnless(
    H.CUDA_AVAILABLE and H.EXT_AVAILABLE,
    "requires a CUDA device and the built turing_attention_cuda extension",
)


class PythonValidationTests(unittest.TestCase):
    """Validation that runs before the kernel is reached (CPU-executable)."""

    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def _record(self, case, status, note):
        RECORDER.add(
            case=case,
            backend="python_api",
            reference="error path",
            batch=None,
            q_heads=None,
            kv_heads=None,
            seq_len=None,
            head_dim=None,
            causal=None,
            dtype=None,
            status=status,
            note=note,
        )

    def test_q_rank_three(self):
        Q = torch.zeros(1, 8, 64, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, r"Q must be 4D"):
            H.flash_attention_forward(Q, Q, Q)
        self._record("Q rank 3", "pass", "ValueError: Q must be 4D")

    def test_q_rank_five(self):
        Q = torch.zeros(1, 1, 8, 64, 1, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, r"Q must be 4D"):
            H.flash_attention_forward(Q, Q, Q)
        self._record("Q rank 5", "pass", "ValueError: Q must be 4D")

    def test_unsupported_head_dim(self):
        Q = torch.zeros(1, 8, 16, 96, dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, r"head_dim=64 or 128.*96"):
            H.flash_attention_forward(Q, Q, Q)
        self._record("head_dim=96", "pass", "RuntimeError: unsupported head_dim")

    def test_indivisible_gqa_heads(self):
        Q = torch.zeros(1, 8, 16, 64, dtype=torch.float16)
        K = torch.zeros(1, 3, 16, 64, dtype=torch.float16)
        V = torch.zeros(1, 3, 16, 64, dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, r"not divisible"):
            H.flash_attention_forward(Q, K, V)
        self._record(
            "GQA heads 8/3", "pass", "RuntimeError: heads not divisible"
        )


@CUDA_ONLY
class CudaValidationTests(unittest.TestCase):
    """Validation performed inside the pybind11 boundary."""

    @classmethod
    def tearDownClass(cls):
        RECORDER.write()

    def _record(self, case, status, note):
        RECORDER.add(
            case=case,
            backend="python_api",
            reference="error path",
            batch=None,
            q_heads=None,
            kv_heads=None,
            seq_len=None,
            head_dim=None,
            causal=None,
            dtype=None,
            status=status,
            note=note,
        )

    def test_cpu_tensor_rejected(self):
        Q = torch.zeros(1, 8, 16, 64, dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, r"Q must be a CUDA tensor"):
            H.flash_attention_forward(Q, Q, Q)
        self._record("CPU tensor", "pass", "RuntimeError: Q must be a CUDA tensor")

    def test_float32_rejected(self):
        Q, K, V = H.make_qkv(1, 8, 16, 64, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, r"Q must be FP16"):
            H.flash_attention_forward(Q, K, V)
        self._record("float32 input", "pass", "RuntimeError: Q must be FP16")

    def test_k_rank_three_rejected(self):
        Q = torch.zeros(1, 8, 16, 64, dtype=torch.float16, device="cuda")
        K = torch.zeros(1, 8, 64, dtype=torch.float16, device="cuda")
        V = torch.zeros(1, 8, 16, 64, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(RuntimeError, r"K must be \[B, H, N, D\]"):
            H.flash_attention_forward(Q, K, V)
        self._record("K rank 3", "pass", "RuntimeError: K must be 4D")

    def test_sequence_mismatch(self):
        Q = torch.zeros(1, 8, 16, 64, dtype=torch.float16, device="cuda")
        K = torch.zeros(1, 8, 32, 64, dtype=torch.float16, device="cuda")
        V = torch.zeros(1, 8, 32, 64, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(RuntimeError, r"seq_len mismatch"):
            H.flash_attention_forward(Q, K, V)
        self._record("Q/K seq mismatch", "pass", "RuntimeError: seq_len mismatch")

    def test_batch_mismatch(self):
        Q = torch.zeros(1, 8, 16, 64, dtype=torch.float16, device="cuda")
        K = torch.zeros(2, 8, 16, 64, dtype=torch.float16, device="cuda")
        V = torch.zeros(2, 8, 16, 64, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(RuntimeError, r"batch mismatch"):
            H.flash_attention_forward(Q, K, V)
        self._record("Q/K batch mismatch", "pass", "RuntimeError: batch mismatch")

    def test_kv_shape_mismatch(self):
        Q = torch.zeros(1, 8, 16, 64, dtype=torch.float16, device="cuda")
        K = torch.zeros(1, 8, 16, 64, dtype=torch.float16, device="cuda")
        V = torch.zeros(1, 4, 16, 64, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(
            RuntimeError, r"K and V must have identical shapes"
        ):
            H.flash_attention_forward(Q, K, V)
        self._record(
            "K/V head mismatch", "pass", "RuntimeError: K and V shapes differ"
        )

    def test_head_dim_mismatch_kv(self):
        Q = torch.zeros(1, 8, 16, 64, dtype=torch.float16, device="cuda")
        K = torch.zeros(1, 8, 16, 128, dtype=torch.float16, device="cuda")
        V = torch.zeros(1, 8, 16, 128, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(RuntimeError, r"head_dim mismatch"):
            H.flash_attention_forward(Q, K, V)
        self._record(
            "Q/K head_dim mismatch", "pass", "RuntimeError: head_dim mismatch"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
