"""Phase 2 baseline benchmark for Turing Attention on NVIDIA T4 (SM75).

The harness measures the existing forward kernels and the PyTorch SDPA
backends on identical inputs.  It is deliberately measurement-only: no kernel,
launcher, stream or Python API behaviour is changed.

Measured quantities
-------------------
* ``gpu_ms``   — CUDA-event elapsed time on the default stream, wrapping one
  call.  Turing Attention launches on the legacy default stream and the
  launcher calls ``cudaDeviceSynchronize()``; SDPA uses the current (default)
  stream.  Events are therefore recorded on the actual execution stream.
* ``e2e_ms``   — host ``perf_counter`` time for one call plus
  ``torch.cuda.synchronize()``.  This includes Python dispatch, allocations,
  kernel launch, any internal synchronisation, and the final device sync.
  It is *not* pure GPU compute time.
* ``peak_memory_mb`` — ``torch.cuda.max_memory_allocated`` observed during the
  timed loop (warmup excluded), including input/output and any library
  workspace allocated through the PyTorch caching allocator.

For every backend the same Q/K/V tensors, dtype, causal flag and scale are used.
Results are written to unique CSV and JSON files; existing files are never
overwritten.

Usage
-----
    python benchmarks/benchmark_baseline.py --preset quick
    python benchmarks/benchmark_baseline.py --preset standard --iters 50
    python benchmarks/benchmark_baseline.py --seq-lens 128,512 --head-dims 64

On a machine without CUDA the script still exits successfully and writes a
JSON record with ``status = "skipped_no_cuda"``; it never fabricates timings.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reference.attention_ref import attention_reference  # noqa: E402
from reference.correctness import check_correctness  # noqa: E402

try:  # The extension is optional so that the script remains importable on CPU.
    import turing_attention_cuda as _C

    HAS_CUDA_EXT = True
except ImportError:  # pragma: no cover - depends on the build environment
    _C = None
    HAS_CUDA_EXT = False

ATOL = 1e-2
RTOL = 1e-2

# Reference materialises at least two FP32 [B, H, N, N] buffers.  Skip the
# reference above this size so that correctness is never the reason a T4 OOMs.
MAX_REFERENCE_MB = 1536
# The naive CUDA backend materialises a FP32 [B*H, N, N] workspace.
MAX_NAIVE_WORKSPACE_MB = 1024

DEFAULT_BACKENDS = [
    "sdpa_default",
    "sdpa_efficient",
    "sdpa_math",
    "turing_attention",
    "naive_cuda",
]

PRESETS = {
    "quick": {
        "batches": [1],
        "heads": [8],
        "seq_lens": [128, 512],
        "head_dims": [64, 128],
        "causals": [False, True],
    },
    "standard": {
        "batches": [1, 2],
        "heads": [8, 16],
        "seq_lens": [128, 512, 2048],
        "head_dims": [64, 128],
        "causals": [False, True],
    },
    "full": {
        "batches": [1, 2, 4],
        "heads": [8, 16],
        "seq_lens": [128, 512, 1024, 2048, 4096],
        "head_dims": [64, 128],
        "causals": [False, True],
    },
}


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------


def _run(cmd):
    try:
        return subprocess.check_output(
            cmd, text=True, stderr=subprocess.DEVNULL, cwd=REPO_ROOT
        ).strip()
    except Exception:
        return None


def git_commit():
    return _run(["git", "rev-parse", "HEAD"])


def git_dirty():
    status = _run(["git", "status", "--porcelain"])
    return bool(status)


def collect_environment():
    env = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_extension_available": HAS_CUDA_EXT,
        "build_flags": {
            "nvcc": ["-O3", "-arch=sm_75", "--use_fast_math", "-lineinfo"],
            "cxx": ["-O3"],
        },
        "build_flags_source": (
            "setup.py; confirm the actual invocation in a verbose build log "
            "and the sm_75 image with cuobjdump --list-elf"
        ),
        "gpu": None,
        "compute_capability": None,
        "gpu_memory_mb": None,
        "gpu_multiprocessor_count": None,
        "driver": None,
        "nvcc": None,
        "host_compiler": None,
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env.update(
            {
                "gpu": torch.cuda.get_device_name(0),
                "compute_capability": f"{props.major}.{props.minor}",
                "gpu_memory_mb": round(props.total_memory / (1024 * 1024), 1),
                "gpu_multiprocessor_count": props.multi_processor_count,
            }
        )

    driver = _run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    )
    if driver:
        env["driver"] = driver.splitlines()[0]

    nvcc = _run(["nvcc", "--version"])
    if nvcc:
        env["nvcc"] = nvcc.splitlines()[-1].strip()

    cxx = _run(["c++", "--version"])
    if cxx:
        env["host_compiler"] = cxx.splitlines()[0].strip()

    return env


# ---------------------------------------------------------------------------
# SDPA helpers
# ---------------------------------------------------------------------------


def sdpa_context(kind):
    """Context manager that requests a specific SDPA backend."""
    if kind == "default":
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        mapping = {
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "math": SDPBackend.MATH,
            "flash": SDPBackend.FLASH_ATTENTION,
        }
        return sdpa_kernel(backends=[mapping[kind]])
    except Exception:
        legacy = {
            "efficient": dict(
                enable_flash=False, enable_math=False, enable_mem_efficient=True
            ),
            "math": dict(
                enable_flash=False, enable_math=True, enable_mem_efficient=False
            ),
            "flash": dict(
                enable_flash=True, enable_math=False, enable_mem_efficient=False
            ),
        }
        return torch.backends.cuda.sdp_kernel(**legacy[kind])


def sdpa_capabilities(Q, K, V, causal):
    caps = {"flash_supported": None, "efficient_supported": None}
    try:
        params = torch.backends.cuda.SDPAParams(
            Q, K, V, None, 0.0, bool(causal), False
        )
        caps["flash_supported"] = bool(
            torch.backends.cuda.can_use_flash_attention(params)
        )
        caps["efficient_supported"] = bool(
            torch.backends.cuda.can_use_efficient_attention(params)
        )
    except Exception as exc:  # pragma: no cover - depends on the PyTorch build
        caps["error"] = repr(exc)
    return caps


def probe_sdpa_backend(fn):
    """Best-effort identification of the backend actually selected by SDPA.

    PyTorch does not expose the selected backend through a public getter, so we
    record the CUDA kernel names emitted for one call.  The classification is a
    heuristic which is why the raw kernel names are stored alongside it.
    """
    try:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        events = []
        for event in prof.key_averages():
            cuda_time = getattr(event, "device_time_total", None)
            if cuda_time is None:
                cuda_time = getattr(event, "cuda_time_total", 0)
            events.append((cuda_time, event.key))
        events.sort(reverse=True)
        names = [name for _, name in events[:8]]
        selected = "unknown"
        lowered = " ".join(names).lower()
        if "flash_fwd" in lowered or "flash_attention" in lowered:
            selected = "flash_attention"
        elif "fmha" in lowered or "cutlass" in lowered or "mem_efficient" in lowered:
            selected = "efficient_attention"
        elif "bmm" in lowered or "softmax" in lowered or "gemm" in lowered:
            selected = "math"
        return {
            "selected": selected,
            "kernel_names": names,
            "error": None,
        }
    except Exception as exc:  # pragma: no cover - profiler availability varies
        return {"selected": "not_probed", "kernel_names": [], "error": repr(exc)}


# ---------------------------------------------------------------------------
# Workload / policy helpers
# ---------------------------------------------------------------------------


def attention_flops(batch, heads, seq_len, head_dim, causal):
    # QK^T and PV each need 2*N*N*D multiply-adds per head, i.e. 4*N^2*D FLOPs.
    flops = 4 * batch * heads * seq_len * seq_len * head_dim
    if causal:
        flops = flops // 2
    return flops


def naive_workspace_mb(batch, heads, seq_len):
    return batch * heads * seq_len * seq_len * 4 / (1024 * 1024)


def reference_mb(batch, heads, seq_len):
    # FP32 scores plus an FP32 softmax output; be conservative.
    return 2 * batch * heads * seq_len * seq_len * 4 / (1024 * 1024)


def timing_policy(backend, batch, heads, seq_len, caps, ext_available, args):
    """Return warmup/iters/mode plus a human-readable reason."""
    if backend in ("turing_attention", "naive_cuda") and not ext_available:
        return {"mode": "skip", "reason": "cuda_extension_missing"}
    if backend == "sdpa_efficient" and caps.get("efficient_supported") is False:
        return {"mode": "skip", "reason": "sdpa_efficient_unavailable"}

    if backend == "naive_cuda":
        workspace = naive_workspace_mb(batch, heads, seq_len)
        if workspace > args.max_naive_workspace_mb:
            return {
                "mode": "skip",
                "reason": f"naive_workspace_{workspace:.0f}MB_exceeds_limit",
            }

    if args.warmup is not None and args.iters is not None:
        return {
            "mode": "timed",
            "warmup": args.warmup,
            "iters": args.iters,
            "reason": "cli",
        }

    if backend == "naive_cuda":
        if seq_len <= 512:
            return {"mode": "timed", "warmup": 5, "iters": 20, "reason": "small"}
        if seq_len <= 1024 and batch * heads <= 16:
            return {"mode": "timed", "warmup": 2, "iters": 5, "reason": "medium"}
        return {"mode": "mem_only", "reason": "large_workspace"}

    if seq_len <= 512:
        return {"mode": "timed", "warmup": 10, "iters": 50, "reason": "short"}
    if seq_len <= 2048:
        return {"mode": "timed", "warmup": 5, "iters": 20, "reason": "medium"}
    return {"mode": "timed", "warmup": 3, "iters": 10, "reason": "long"}


# ---------------------------------------------------------------------------
# Measurement primitives
# ---------------------------------------------------------------------------


def _stats(samples):
    ordered = sorted(samples)
    n = len(ordered)
    return {
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "std": statistics.pstdev(ordered) if n > 1 else 0.0,
        "p95": ordered[max(0, math.ceil(0.95 * n) - 1)],
        "min": ordered[0],
        "max": ordered[-1],
        "n": n,
    }


def measure_timed(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    # Do not empty the caching allocator here: warmup has already paid the
    # cudaMalloc cost and the timed loop should measure steady-state behaviour.
    torch.cuda.reset_peak_memory_stats()
    base_bytes = torch.cuda.memory_allocated()

    gpu_ms = []
    e2e_ms = []
    out = None
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        host_start = time.perf_counter()
        start.record()
        out = fn()
        end.record()
        torch.cuda.synchronize()
        e2e_ms.append((time.perf_counter() - host_start) * 1000.0)
        gpu_ms.append(start.elapsed_time(end))

    peak_bytes = torch.cuda.max_memory_allocated()
    return out, gpu_ms, e2e_ms, peak_bytes, base_bytes


def measure_mem_only(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_bytes = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated()
    return out, peak_bytes, base_bytes


# ---------------------------------------------------------------------------
# One backend run
# ---------------------------------------------------------------------------


def run_backend(name, fn, config, policy, reference, reference_name, caps, probe):
    row = {
        "backend": name,
        "status": "ok",
        "timing_mode": policy.get("mode"),
        "policy_reason": policy.get("reason"),
        "warmup": policy.get("warmup"),
        "iters": policy.get("iters"),
        **config,
        "error_message": None,
        "peak_memory_mb": None,
        "peak_delta_mb": None,
        "allocated_before_mb": None,
        "gpu_ms_median": None,
        "gpu_ms_mean": None,
        "gpu_ms_std": None,
        "gpu_ms_p95": None,
        "e2e_ms_median": None,
        "e2e_ms_mean": None,
        "e2e_ms_std": None,
        "e2e_ms_p95": None,
        "tflops_gpu": None,
        "tflops_e2e": None,
        "reference": reference_name,
        "max_abs_err": None,
        "mean_abs_err": None,
        "max_rel_err": None,
        "mean_rel_err": None,
        "allclose": None,
        "finite": None,
        "sdpa_selected": None,
        "sdpa_kernel_names": None,
        "sdpa_probe_error": None,
        "sdpa_flash_supported": caps.get("flash_supported"),
        "sdpa_efficient_supported": caps.get("efficient_supported"),
    }

    if policy.get("mode") == "skip":
        row["status"] = "skipped"
        return row

    if name == "sdpa_default" and probe is not None:
        row["sdpa_selected"] = probe.get("selected")
        row["sdpa_kernel_names"] = "; ".join(probe.get("kernel_names") or [])
        row["sdpa_probe_error"] = probe.get("error")

    try:
        if policy["mode"] == "timed":
            out, gpu_samples, e2e_samples, peak, baseline = measure_timed(
                fn, policy["warmup"], policy["iters"]
            )
            gpu_stats = _stats(gpu_samples)
            e2e_stats = _stats(e2e_samples)
            row.update(
                {
                    "gpu_ms_median": gpu_stats["median"],
                    "gpu_ms_mean": gpu_stats["mean"],
                    "gpu_ms_std": gpu_stats["std"],
                    "gpu_ms_p95": gpu_stats["p95"],
                    "e2e_ms_median": e2e_stats["median"],
                    "e2e_ms_mean": e2e_stats["mean"],
                    "e2e_ms_std": e2e_stats["std"],
                    "e2e_ms_p95": e2e_stats["p95"],
                    "tflops_gpu": config["flops"] / (gpu_stats["median"] * 1e9),
                    "tflops_e2e": config["flops"] / (e2e_stats["median"] * 1e9),
                }
            )
        else:
            out, peak, baseline = measure_mem_only(fn)
            row["status"] = "mem_only"

        row["peak_memory_mb"] = peak / (1024 * 1024)
        row["peak_delta_mb"] = (peak - baseline) / (1024 * 1024)
        row["allocated_before_mb"] = baseline / (1024 * 1024)

        if reference is not None and out is not None:
            metrics = check_correctness(out, reference, atol=ATOL, rtol=RTOL)
            row.update(
                {
                    "max_abs_err": metrics["max_abs_err"],
                    "mean_abs_err": metrics["mean_abs_err"],
                    "max_rel_err": metrics["max_rel_err"],
                    "mean_rel_err": metrics["mean_rel_err"],
                    "allclose": metrics["allclose"],
                    "finite": bool(torch.isfinite(out).all().item()),
                }
            )
        return row

    except RuntimeError as exc:
        message = str(exc).lower()
        if "out of memory" in message:
            torch.cuda.empty_cache()
            row["status"] = "oom"
            row["error_message"] = str(exc)
            return row
        row["status"] = "error"
        row["error_message"] = f"{type(exc).__name__}: {exc}"
        return row


# ---------------------------------------------------------------------------
# Configuration expansion
# ---------------------------------------------------------------------------


def _parse_int_list(value):
    return [int(item) for item in value.split(",") if item.strip()]


def _parse_causals(value):
    if value == "both":
        return [False, True]
    out = []
    for item in value.split(","):
        item = item.strip().lower()
        if item in ("true", "1", "yes"):
            out.append(True)
        elif item in ("false", "0", "no"):
            out.append(False)
        elif item:
            raise argparse.ArgumentTypeError(f"invalid causal value: {item}")
    return out


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="standard")
    parser.add_argument("--batches", type=_parse_int_list, default=None)
    parser.add_argument("--heads", type=_parse_int_list, default=None)
    parser.add_argument("--seq-lens", type=_parse_int_list, default=None)
    parser.add_argument("--head-dims", type=_parse_int_list, default=None)
    parser.add_argument("--causals", type=_parse_causals, default=None)
    parser.add_argument("--backends", default=",".join(DEFAULT_BACKENDS))
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-naive-workspace-mb", type=float, default=MAX_NAIVE_WORKSPACE_MB)
    parser.add_argument("--max-reference-mb", type=float, default=MAX_REFERENCE_MB)
    parser.add_argument(
        "--no-probe-sdpa",
        action="store_true",
        help="skip the profiler-based SDPA backend identification",
    )
    return parser


def resolve_matrix(args):
    preset = PRESETS[args.preset]
    return {
        "batches": args.batches if args.batches is not None else preset["batches"],
        "heads": args.heads if args.heads is not None else preset["heads"],
        "seq_lens": args.seq_lens if args.seq_lens is not None else preset["seq_lens"],
        "head_dims": (
            args.head_dims if args.head_dims is not None else preset["head_dims"]
        ),
        "causals": args.causals if args.causals is not None else preset["causals"],
    }


def expand_configs(matrix):
    configs = []
    for causal in matrix["causals"]:
        for head_dim in matrix["head_dims"]:
            for heads in matrix["heads"]:
                for batch in matrix["batches"]:
                    for seq_len in matrix["seq_lens"]:
                        configs.append(
                            {
                                "batch": batch,
                                "heads": heads,
                                "seq_len": seq_len,
                                "head_dim": head_dim,
                                "causal": causal,
                            }
                        )
    return configs


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def unique_path(path):
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    index = 1
    while True:
        candidate = path.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def write_results(rows, environment, args, matrix, status):
    out_dir = (
        Path(args.output_dir) if args.output_dir else REPO_ROOT / "benchmarks" / "results"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or (
        _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"_{os.getpid()}"
    )

    csv_path = unique_path(out_dir / f"baseline_{run_id}.csv")
    json_path = unique_path(out_dir / f"baseline_{run_id}.json")

    if rows:
        # Repeat the run-level metadata in every CSV row so a single row is
        # self-describing when the CSV is sliced or copied out of context.
        csv_metadata = {
            "run_id": run_id,
            "timestamp_utc": environment.get("timestamp_utc"),
            "git_commit": environment.get("git_commit"),
            "git_dirty": environment.get("git_dirty"),
            "gpu": environment.get("gpu"),
            "compute_capability": environment.get("compute_capability"),
            "gpu_memory_mb": environment.get("gpu_memory_mb"),
            "driver": environment.get("driver"),
            "torch_cuda_runtime": environment.get("torch_cuda_runtime"),
            "torch": environment.get("torch"),
            "python": environment.get("python"),
            "cuda_extension_available": environment.get("cuda_extension_available"),
        }
        csv_rows = [{**csv_metadata, **row} for row in rows]
        fieldnames = []
        for row in csv_rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(csv_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    document = {
        "schema_version": 1,
        "run_id": run_id,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "environment": environment,
        "methodology": {
            "gpu_ms": (
                "CUDA events recorded on the default stream around one call. "
                "Turing Attention launches on the legacy default stream and "
                "calls cudaDeviceSynchronize(); SDPA uses the current default "
                "stream."
            ),
            "e2e_ms": (
                "Host perf_counter around one call followed by "
                "torch.cuda.synchronize(); includes Python dispatch, "
                "allocations, internal synchronisation and the final sync."
            ),
            "peak_memory_mb": (
                "torch.cuda.max_memory_allocated during the timed loop, "
                "warmup excluded; includes inputs, outputs and library workspace. "
                "peak_delta_mb is peak minus the bytes already allocated before "
                "the loop (inputs/reference)."
            ),
            "tflops": "4 * B * H * N^2 * D / time, halved for causal.",
            "backend_entry_points": (
                "turing_attention uses the public Python API "
                "(turing_attention.flash_attention_forward), so e2e_ms includes "
                "the Python wrapper, contiguous() calls and autograd.Function "
                "dispatch. naive_cuda calls turing_attention_cuda."
                "naive_attention_forward directly. SDPA backends call "
                "torch.nn.functional.scaled_dot_product_attention."
            ),
            "tolerances": {"atol": ATOL, "rtol": RTOL},
            "reference": "FP32 torch.matmul + softmax + matmul (attention_reference).",
            "sdpa_backend_probe": (
                "For sdpa_default with N <= 1024, one profiled call records the "
                "emitted CUDA kernel names and a heuristic label. The raw names "
                "are authoritative; the label is not a substitute for them."
            ),
            "warmup_and_iterations": (
                "Recorded per row; warmup excluded from timing. CUDA context "
                "creation, extension import and first-call lazy initialisation "
                "happen before the timed loop."
            ),
            "skipped_workloads": (
                "Rows with status=skipped include a policy_reason and are never "
                "reported as completed."
            ),
        },
        "arguments": {
            "preset": args.preset,
            "backends": args.backends,
            "warmup": args.warmup,
            "iters": args.iters,
            "seed": args.seed,
            "max_naive_workspace_mb": args.max_naive_workspace_mb,
            "max_reference_mb": args.max_reference_mb,
            "probe_sdpa": not args.no_probe_sdpa,
        },
        "matrix": matrix,
        "config_count": len(expand_configs(matrix)),
        "row_count": len(rows),
        "rows": rows,
    }
    with open(json_path, "w") as handle:
        json.dump(document, handle, indent=2, sort_keys=False)

    return csv_path, json_path


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run():
    args = build_parser().parse_args()
    matrix = resolve_matrix(args)
    backends = [name.strip() for name in args.backends.split(",") if name.strip()]
    unknown = [name for name in backends if name not in DEFAULT_BACKENDS]
    if unknown:
        raise SystemExit(f"unknown backends: {unknown}; choose from {DEFAULT_BACKENDS}")

    environment = collect_environment()

    print("=== Turing Attention Phase 2 baseline ===")
    print(f"git commit : {environment['git_commit']} (dirty={environment['git_dirty']})")
    print(f"GPU        : {environment['gpu']}")
    print(f"CC / memory: {environment['compute_capability']} / {environment['gpu_memory_mb']} MB")
    print(f"driver     : {environment['driver']}")
    print(f"nvcc       : {environment['nvcc']}")
    print(f"torch      : {environment['torch']} (CUDA {environment['torch_cuda_runtime']})")
    print(f"extension  : {environment['cuda_extension_available']}")

    if not torch.cuda.is_available():
        print("\nCUDA is not available. No timings were produced.")
        csv_path, json_path = write_results(
            [], environment, args, matrix, "skipped_no_cuda"
        )
        print(f"[results] json: {json_path}")
        if csv_path.exists():
            print(f"[results] csv : {csv_path}")
        return

    configs = expand_configs(matrix)
    print(f"\nConfigurations: {len(configs)}; backends: {backends}")

    # Import the user-facing wrapper lazily so a missing extension is handled.
    if HAS_CUDA_EXT:
        from turing_attention import flash_attention_forward as public_forward
    else:
        public_forward = None

    all_rows = []
    total = len(configs)

    for index, config in enumerate(configs, start=1):
        batch = config["batch"]
        heads = config["heads"]
        seq_len = config["seq_len"]
        head_dim = config["head_dim"]
        causal = config["causal"]
        scale = 1.0 / math.sqrt(head_dim)
        flops = attention_flops(batch, heads, seq_len, head_dim, causal)

        print(
            f"\n[{index}/{total}] B={batch} H={heads} N={seq_len} "
            f"d={head_dim} causal={causal}"
        )

        torch.manual_seed(args.seed + index)
        Q = torch.randn(
            batch, heads, seq_len, head_dim, dtype=torch.float16, device="cuda"
        )
        K = torch.randn(
            batch, heads, seq_len, head_dim, dtype=torch.float16, device="cuda"
        )
        V = torch.randn(
            batch, heads, seq_len, head_dim, dtype=torch.float16, device="cuda"
        )

        caps = sdpa_capabilities(Q, K, V, causal)

        reference = None
        reference_name = "skipped_large"
        if reference_mb(batch, heads, seq_len) <= args.max_reference_mb:
            reference = attention_reference(Q, K, V, causal=causal, scale=scale)
            reference_name = "fp32_reference"

        row_base = {
            "batch": batch,
            "heads": heads,
            "seq_len": seq_len,
            "head_dim": head_dim,
            "causal": causal,
            "dtype": "float16",
            "scale": scale,
            "flops": flops,
            "reference_mb_estimate": round(reference_mb(batch, heads, seq_len), 1),
        }

        def make_sdpa(kind):
            def fn():
                with sdpa_context(kind):
                    return F.scaled_dot_product_attention(
                        Q, K, V, is_causal=causal, scale=scale
                    )

            return fn

        def make_turing():
            def fn():
                return public_forward(Q, K, V, causal=causal, scale=scale)

            return fn

        def make_naive():
            def fn():
                return _C.naive_attention_forward(Q, K, V, causal, scale)

            return fn

        factories = {
            "sdpa_default": lambda: make_sdpa("default"),
            "sdpa_efficient": lambda: make_sdpa("efficient"),
            "sdpa_math": lambda: make_sdpa("math"),
            "turing_attention": make_turing,
            "naive_cuda": make_naive,
        }

        for backend in backends:
            policy = timing_policy(
                backend, batch, heads, seq_len, caps, HAS_CUDA_EXT, args
            )
            fn = factories[backend]()

            probe = None
            if (
                backend == "sdpa_default"
                and not args.no_probe_sdpa
                and seq_len <= 1024
                and policy.get("mode") != "skip"
            ):
                probe = probe_sdpa_backend(fn)

            row = run_backend(
                backend,
                fn,
                {**row_base, **config},
                policy,
                reference,
                reference_name,
                caps,
                probe,
            )
            all_rows.append(row)

            if row["status"] == "skipped":
                print(f"  {backend:18s} SKIP  {row['policy_reason']}")
            elif row["status"] == "oom":
                print(f"  {backend:18s} OOM")
            elif row["status"] == "error":
                print(f"  {backend:18s} ERROR {row['error_message']}")
            elif row["timing_mode"] == "timed":
                print(
                    f"  {backend:18s} gpu={row['gpu_ms_median']:.3f} ms "
                    f"e2e={row['e2e_ms_median']:.3f} ms "
                    f"{row['tflops_gpu']:.2f} TFLOPS "
                    f"peak={row['peak_memory_mb']:.1f} MB "
                    f"err={row['max_abs_err']} "
                    f"{'PASS' if row['allclose'] else ('N/A' if row['allclose'] is None else 'FAIL')}"
                )
            else:
                print(
                    f"  {backend:18s} mem-only peak={row['peak_memory_mb']:.1f} MB "
                    f"err={row['max_abs_err']} "
                    f"{'PASS' if row['allclose'] else ('N/A' if row['allclose'] is None else 'FAIL')}"
                )

        del Q, K, V, reference
        torch.cuda.empty_cache()

    csv_path, json_path = write_results(
        all_rows, environment, args, matrix, "completed"
    )
    print(f"\n[results] csv : {csv_path}")
    print(f"[results] json: {json_path}")

    status_counts = {}
    for row in all_rows:
        key = (row["backend"], row["status"])
        status_counts[key] = status_counts.get(key, 0) + 1
    print("\n=== Status counts ===")
    for key, count in sorted(status_counts.items()):
        print(f"{key[0]:18s} {key[1]:10s} {count}")


if __name__ == "__main__":
    run()
