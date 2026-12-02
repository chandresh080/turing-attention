"""Shared helpers for the Phase 2 correctness tests.

The helpers keep the GPU-dependent tests runnable on a T4 while still allowing the
Python-level validation paths to be exercised on a CPU-only machine.  When the CUDA
extension is not built, a stub module is installed so that ``turing_attention`` can
be imported; any test that reaches the kernel must check ``EXT_AVAILABLE`` first.

Only ``torch`` and the Python standard library are required.
"""

from __future__ import annotations

import csv
import datetime as _dt
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
TESTS_DIR = REPO_ROOT / "tests"
RESULTS_DIR = REPO_ROOT / "results"

for _path in (str(SRC_DIR), str(TESTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# ---------------------------------------------------------------------------
# CUDA extension availability
# ---------------------------------------------------------------------------

EXT_AVAILABLE = False
try:
    import turing_attention_cuda as _C  # noqa: F401

    EXT_AVAILABLE = True
except ImportError:
    _C = types.ModuleType("turing_attention_cuda")

    def _missing_kernel(*_args, **_kwargs):
        raise AssertionError(
            "CUDA extension is not built; this test requires turing_attention_cuda. "
            "Build it on an SM75 machine before running the GPU test suite."
        )

    for _name in (
        "flash_attention_forward",
        "flash_attention_forward_scalar",
        "flash_attention_forward_wmma_qk",
        "naive_attention_forward",
    ):
        setattr(_C, _name, _missing_kernel)
    sys.modules["turing_attention_cuda"] = _C

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from turing_attention import flash_attention_forward  # noqa: E402

CUDA_AVAILABLE = torch.cuda.is_available()

# Explicit tolerances for FP16 kernel output compared with an FP32 reference.
# They are the same values used by the pre-existing Phase 1 tests; they are not
# relaxed per case.  Numerical error is always recorded as well.
ATOL = 1e-2
RTOL = 1e-2

RUN_ID = os.environ.get("TA_RUN_ID") or (
    time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
)


# ---------------------------------------------------------------------------
# Environment / repository metadata
# ---------------------------------------------------------------------------


def _run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def git_commit():
    return _run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"])


def git_dirty():
    status = _run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    return bool(status)


def build_flags():
    """Flags declared by setup.py for the extension build."""
    return {
        "nvcc": ["-O3", "-arch=sm_75", "--use_fast_math", "-lineinfo"],
        "cxx": ["-O3"],
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
    }


def env_info():
    info = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "run_id": RUN_ID,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": CUDA_AVAILABLE,
        "gpu": None,
        "compute_capability": None,
        "gpu_memory_mb": None,
        "driver": None,
        "nvcc": None,
        "compiler": None,
        "build_flags": build_flags(),
    }

    if CUDA_AVAILABLE:
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu": torch.cuda.get_device_name(0),
                "compute_capability": f"{props.major}.{props.minor}",
                "gpu_memory_mb": round(props.total_memory / (1024 * 1024), 1),
            }
        )

    nvidia_smi = _run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ]
    )
    if nvidia_smi:
        info["driver"] = nvidia_smi.splitlines()[0]

    nvcc = _run(["nvcc", "--version"])
    if nvcc:
        info["nvcc"] = nvcc.splitlines()[-1].strip()

    cxx = _run(["c++", "--version"])
    if cxx:
        info["compiler"] = cxx.splitlines()[0].strip()

    return info


# ---------------------------------------------------------------------------
# Input construction and references
# ---------------------------------------------------------------------------


def make_qkv(
    batch,
    q_heads,
    seq_len,
    head_dim,
    *,
    kv_heads=None,
    seed=0,
    dtype=torch.float16,
    device="cuda",
):
    """Create deterministic Q, K and V tensors.

    K/V use ``kv_heads`` when supplied, otherwise they match the query heads.
    """
    if kv_heads is None:
        kv_heads = q_heads
    torch.manual_seed(seed)
    Q = torch.randn(batch, q_heads, seq_len, head_dim, dtype=dtype, device=device)
    K = torch.randn(batch, kv_heads, seq_len, head_dim, dtype=dtype, device=device)
    V = torch.randn(batch, kv_heads, seq_len, head_dim, dtype=dtype, device=device)
    return Q, K, V


def make_noncontiguous_qkv(batch, heads, seq_len, head_dim, *, seed=0, device="cuda"):
    """Q/K/V views with a non-unit stride in the last dimension."""
    torch.manual_seed(seed)
    base = torch.randn(batch, heads, seq_len, head_dim * 2, dtype=torch.float16, device=device)
    Q = base[..., ::2]
    K = base.flip(3)[..., 1::2]
    V = base[..., 1::2]
    # base.flip(3) is itself a non-contiguous view; the slicing preserves non-contiguity.
    for name, t in (("Q", Q), ("K", K), ("V", V)):
        if t.is_contiguous():
            raise AssertionError(f"{name} was expected to be non-contiguous")
    return Q, K, V


def expand_kv(K, V, q_heads):
    h_kv = K.size(1)
    if q_heads == h_kv:
        return K, V
    if q_heads % h_kv != 0:
        raise ValueError(f"cannot expand {h_kv} K/V heads to {q_heads} query heads")
    factor = q_heads // h_kv
    return (
        K.repeat_interleave(factor, dim=1).contiguous(),
        V.repeat_interleave(factor, dim=1).contiguous(),
    )


def fp32_reference(Q, K, V, causal=False, scale=None):
    """FP32 online-softmax reference, returned in FP16."""
    if scale is None:
        scale = 1.0 / math.sqrt(Q.size(-1))
    Qf, Kf, Vf = Q.float(), K.float(), V.float()
    S = torch.matmul(Qf, Kf.transpose(-2, -1)) * scale
    if causal:
        n = Q.size(-2)
        mask = torch.triu(torch.ones(n, n, device=Q.device, dtype=torch.bool), diagonal=1)
        S = S.masked_fill(mask, float("-inf"))
    P = torch.softmax(S, dim=-1)
    return torch.matmul(P, Vf).half()


def sdpa_reference(Q, K, V, causal=False, scale=None, backend="default"):
    """PyTorch SDPA reference with an explicit backend request."""
    if scale is None:
        scale = 1.0 / math.sqrt(Q.size(-1))

    if backend == "default":
        return F.scaled_dot_product_attention(Q, K, V, is_causal=causal, scale=scale)

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        mapping = {
            "math": SDPBackend.MATH,
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "flash": SDPBackend.FLASH_ATTENTION,
        }
        with sdpa_kernel(backends=[mapping[backend]]):
            return F.scaled_dot_product_attention(Q, K, V, is_causal=causal, scale=scale)
    except Exception:
        legacy = {
            "math": dict(enable_flash=False, enable_math=True, enable_mem_efficient=False),
            "efficient": dict(enable_flash=False, enable_math=False, enable_mem_efficient=True),
            "flash": dict(enable_flash=True, enable_math=False, enable_mem_efficient=False),
        }
        with torch.backends.cuda.sdp_kernel(**legacy[backend]):
            return F.scaled_dot_product_attention(Q, K, V, is_causal=causal, scale=scale)


def sdpa_capabilities(Q, K, V, causal):
    """Capability checks for the SDPA backends on the current device."""
    result = {"flash_supported": None, "efficient_supported": None}
    try:
        params = torch.backends.cuda.SDPAParams(Q, K, V, None, 0.0, bool(causal), False)
        result["flash_supported"] = bool(torch.backends.cuda.can_use_flash_attention(params))
        result["efficient_supported"] = bool(
            torch.backends.cuda.can_use_efficient_attention(params)
        )
    except Exception as exc:  # pragma: no cover - depends on the PyTorch build
        result["error"] = repr(exc)
    return result


# ---------------------------------------------------------------------------
# Error metrics and result logging
# ---------------------------------------------------------------------------


def error_metrics(output, reference, atol=ATOL, rtol=RTOL):
    out = output.detach().float()
    ref = reference.detach().float()
    if out.shape != ref.shape:
        raise AssertionError(f"shape mismatch: {tuple(out.shape)} vs {tuple(ref.shape)}")
    diff = (out - ref).abs()
    rel = diff / (ref.abs() + 1e-8)
    return {
        "max_abs_err": float(diff.max().item()),
        "mean_abs_err": float(diff.mean().item()),
        "max_rel_err": float(rel.max().item()),
        "mean_rel_err": float(rel.mean().item()),
        "atol": atol,
        "rtol": rtol,
        "allclose": bool(torch.allclose(out, ref, atol=atol, rtol=rtol)),
        "finite": bool(torch.isfinite(out).all().item()),
    }


class Recorder:
    """Collects one row per correctness case and writes a unique CSV file."""

    def __init__(self, suite):
        self.suite = suite
        self.rows = []

    def add(self, **fields):
        row = {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "run_id": RUN_ID,
            "suite": self.suite,
            "git_commit": git_commit(),
            "gpu": torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None,
        }
        row.update(fields)
        self.rows.append(row)
        return row

    def write(self):
        if not self.rows:
            return None
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"correctness_{self.suite}_{RUN_ID}.csv"
        keys = []
        for row in self.rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)
        print(f"\n[results] {path}")
        return path


def summarize(rows, label):
    if not rows:
        return
    failures = [r for r in rows if r.get("status") not in (None, "pass")]
    worst = max(rows, key=lambda r: r.get("max_abs_err") or 0.0)
    print(
        f"[{label}] {len(rows)} cases, {len(failures)} failures, "
        f"worst max_abs_err={worst.get('max_abs_err'):.6g} "
        f"({worst.get('case')})"
    )


def percentiles(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(math.ceil(p / 100.0 * len(ordered))) - 1))
    return ordered[index]


def latency_stats(samples_ms):
    return {
        "median": statistics.median(samples_ms),
        "mean": statistics.fmean(samples_ms),
        "std": statistics.pstdev(samples_ms) if len(samples_ms) > 1 else 0.0,
        "p95": percentiles(samples_ms, 95),
        "min": min(samples_ms),
        "max": max(samples_ms),
        "n": len(samples_ms),
    }
