# Benchmark results

This directory holds **raw, per-run** output from
[`benchmarks/benchmark_baseline.py`](../benchmark_baseline.py).  Files are
named `baseline_<run_id>.csv` and `baseline_<run_id>.json`.  The run id is a
UTC timestamp plus the process id unless `--run-id` is supplied.

Generated CSV/JSON files are intentionally ignored by git (see `.gitignore`).
They are kept locally so that a baseline can be reproduced and compared without
being overwritten; curated summaries and conclusions belong in
[`docs/BASELINE_RESULTS.md`](../../docs/BASELINE_RESULTS.md).

## What each run contains

The JSON document records:

- `run_id`, `created_utc`, `status` (`completed`, or `skipped_no_cuda`),
- environment: git commit, GPU name, compute capability, GPU memory, driver,
  CUDA runtime from PyTorch, `nvcc` toolkit version, PyTorch/Python versions,
  and the declared build flags (`-O3 -arch=sm_75 --use_fast_math -lineinfo`),
- the requested matrix, arguments and number of configurations,
- one row per `(configuration, backend)` pair.

Each row records the backend, status (`ok`, `mem_only`, `skipped`, `oom`,
`error`), timing mode and policy reason, warmup/iterations, shape, scale,
causal flag, `gpu_ms_*` (CUDA-event) statistics, `e2e_ms_*` (host wall-clock
plus synchronisation) statistics, peak allocated memory, effective TFLOPS,
correctness metrics against the FP32 reference, and — for `sdpa_default` —
the profiler-observed SDPA kernel names and a best-effort backend label.

Skipped workloads always carry a `policy_reason`; they are never presented as
completed measurements.

## Reproducing

```bash
# Smoke test the harness (small matrix)
python benchmarks/benchmark_baseline.py --preset quick

# Phase 2 baseline matrix
python benchmarks/benchmark_baseline.py --preset standard

# Pin a recognizable run id and iteration counts
python benchmarks/benchmark_baseline.py \
    --preset standard --run-id t4_phase2_baseline --warmup 10 --iters 50
```

On a machine without CUDA the script writes a JSON record with
`"status": "skipped_no_cuda"` and exits successfully; no timings are invented.

## Comparing runs

Use the metadata, not just the numbers: a comparison is only meaningful when
the `git_commit`, GPU, driver, CUDA runtime, PyTorch version, shapes, dtype,
causal flag, scale and timing methodology match.  The CSV columns are stable
for a given schema version (`schema_version` in the JSON).
