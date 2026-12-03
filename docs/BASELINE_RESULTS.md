# Phase 2 baseline results — Turing Attention (SM75)

**Status:** Phase 2 harness, tests and documentation are prepared.  **No NVIDIA
T4 was available in the preparation environment, so no SM75 build, correctness
run, benchmark or profile has been executed yet.**  Hardware-dependent results
are explicitly marked `NOT MEASURED` and must not be read as passing.

**Target hardware:** NVIDIA T4, compute capability 7.5 (SM75), 16 GB.
**Scope:** inference-only forward attention (`flash_attention_forward`).
**Out of scope for Phase 2:** kernel optimisation, stream fixes, in-kernel GQA,
backward pass, Ampere/Hopper features.

Verification labels used below:

- **Verified on CPU execution** — actually run in the preparation environment.
- **Static analysis only** — derived from source code, not measured on a GPU.
- **Not tested** — requires an NVIDIA T4 and has not been run.

---

## 1. Preparation environment

| Item | Value | Label |
|---|---|---|
| GPU | none (`torch.cuda.is_available() == False`) | Verified on CPU execution |
| NVIDIA driver | not available | Not tested |
| `nvcc` / `CUDA_HOME` | absent / unset | Verified on CPU execution |
| CUDA runtime in PyTorch | 12.4 (`torch 2.5.0+cu124`) | Verified on CPU execution |
| Python | 3.12.4 | Verified on CPU execution |
| CUDA extension | not built (`turing_attention_cuda` absent) | Verified on CPU execution |
| Build flags declared in `setup.py` | `-O3 -arch=sm_75 --use_fast_math -lineinfo` | Static analysis only |

Because `nvcc` is unavailable, the extension could not be compiled here.  The
tests that need the kernel are skipped, not passed.  The declared flags are not
the same as a verified build log; on the T4 host confirm the verbose `nvcc`
invocation and the `sm_75` image with `cuobjdump --list-elf`.

**Repository state at handoff:** working tree clean, based on the single
`chore: establish Turing Attention repository` commit plus the Phase 2 commits
listed in §13.  No kernel, launcher, stream, tile, shared-memory, GQA or public
API code was changed in Phase 2.  Nothing was pushed.

---

## 2. Reproducibility

- Build toolchain and step-by-step T4 setup: [`docs/T4_SETUP.md`](T4_SETUP.md).
- Benchmark harness: [`benchmarks/benchmark_baseline.py`](../benchmarks/benchmark_baseline.py).
- Raw results directory: [`benchmarks/results/`](../benchmarks/results/README.md)
  (unique `run_id` per run, no overwrites).
- Correctness CSV output: `results/correctness_<suite>_<run_id>.csv`
  (git-ignored, kept with the raw benchmark output).

Every benchmark row records `git_commit`, GPU, compute capability, driver,
CUDA runtime, `nvcc`, PyTorch/Python versions, shapes, dtype, causal flag,
scale, warmup/iterations and the timing definitions.  A result is only
comparable when those fields match.

---

## 3. Correctness coverage

### 3.1 New Phase 2 suites

| File | Coverage | Runs on CPU here |
|---|---|---|
| `tests/test_core_correctness.py` | d=64/128; causal/non-causal; B∈{1,2}; H∈{2,8,16}; N from 1 to 1024; custom scale; non-contiguous Q/K/V; comparisons against the FP32 reference and default SDPA | Skipped (needs GPU + extension) |
| `tests/test_irregular_lengths.py` | N ∈ {1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 511, 512, 513}; d=64/128; both causal settings; partial tiles and final Q/KV tiles | Skipped (needs GPU + extension) |
| `tests/test_gqa_mqa.py` | MHA/GQA/MQA grouping semantics; indivisible heads; causal/non-causal; d=64/128; measured peak-memory increment versus the theoretical K/V expansion | Expansion semantics verified on CPU; numeric cases skipped |
| `tests/test_input_validation.py` | Q rank 3/5, unsupported head_dim, indivisible GQA heads (CPU); CPU tensors, FP32, K rank, batch/sequence/head-dim/K-V shape mismatches (GPU) | CPU cases verified; GPU cases skipped |
| `tests/test_repeated_calls.py` | 40 interleaved calls, memory growth, bitwise determinism across six calls, A-B-A state retention | Skipped (needs GPU + extension) |
| `tests/test_cuda_integration.py` | Non-default PyTorch stream result, host blocking on an unrelated stream, CUDA graph capture behaviour | Skipped (needs GPU + extension) |

All numeric comparisons use `atol=1e-2, rtol=1e-2` against a FP32
`torch.matmul → softmax → matmul` reference.  The per-case CSV records
`max_abs_err`, `mean_abs_err`, `max_rel_err`, `mean_rel_err`, `allclose` and
`finite`; tolerances are not relaxed per case.

### 3.2 CPU-executable checks actually run

```text
tests/test_core_correctness.py   4 skipped  (1 build guard + 3 GPU cases)
tests/test_irregular_lengths.py  1 skipped  (GPU case)
tests/test_gqa_mqa.py            3 passed, 1 skipped (CPU semantics + GPU numerics)
tests/test_input_validation.py   4 passed, 7 skipped (CPU validation + GPU paths)
tests/test_repeated_calls.py     3 skipped  (GPU cases)
tests/test_cuda_integration.py   3 skipped  (GPU diagnostics)
```

**Verified on CPU execution:** the Python-level validation paths and the
GQA expansion helper behave as asserted.  **Not tested:** every kernel result,
every numeric tolerance, every timing.

### 3.3 T4 correctness matrix — `NOT MEASURED`

Fill this in only from an actual T4 run.  The raw CSV is authoritative; this
table is a summary template.

| d | causal | short / medium / long | max abs err | mean abs err | max rel err | pass/fail |
|---|---|---|---|---|---|---|
| 64 | no | `NOT MEASURED` | — | — | — | — |
| 64 | yes | `NOT MEASURED` | — | — | — | — |
| 128 | no | `NOT MEASURED` | — | — | — | — |
| 128 | yes | `NOT MEASURED` | — | — | — | — |

---

## 4. Irregular sequence lengths

`tests/test_irregular_lengths.py` exercises lengths on both sides of every
tile boundary used by the active launchers:

- d=64 active kernel: `Br=64`, `Bc=64`;
- d=128 active kernel: `Br=32`, `Bc=32`.

The chosen lengths cover N < tile, N == tile, N == tile + 1, and several
non-multiples above that.  For each case the suite checks output shape,
finiteness and `allclose` against the FP32 reference, and records the error
metrics.  This targets partial Q tiles, partial K/V tiles, causal diagonal
masking and the final KV tile.

**Not tested:** these cases have not executed on a T4; boundary correctness
remains unverified until the suite runs there.

---

## 5. GQA / MQA

### 5.1 Public API semantics (verified on CPU)

`_expand_kv_for_gqa` in `src/turing_attention/ops.py`:

- returns `K, V` unchanged when `H_q == H_kv` (MHA);
- raises `RuntimeError("... not divisible ...")` when `H_q % H_kv != 0`;
- otherwise maps each query head `h` to KV head `h // (H_q / H_kv)` via
  `repeat_interleave(factor, dim=1)` and then `.contiguous()`.

The mapping and the indivisible-head error are covered by
`tests/test_gqa_mqa.py` and passed on CPU.

### 5.2 Memory behaviour (static analysis only)

K and V are materialised at full query-head width:

```text
extra bytes ≈ 2 * B * H_q * N * D * 2   (FP16 K and V)
```

For MQA (`H_kv=1`, `H_q=32`) this is a 32× duplication of K/V.  The GPU test
measures `torch.cuda.max_memory_allocated` before/after one call and asserts the
peak increment is at least 90% of this theoretical expansion.  That assertion
has **not** run on a T4.

The kernel itself has no in-kernel GQA; it receives already-expanded tensors.
Phase 2 does not change this.

---

## 6. Input validation findings

### 6.1 Verified on CPU execution

| Input | Result |
|---|---|
| Q rank 3 or 5 | `ValueError: Q must be 4D [B, H, N, D]` |
| head_dim not 64/128 | `RuntimeError: turing_attention supports head_dim=64 or 128, got 96` |
| `H_q=8`, `H_kv=3` | `RuntimeError: GQA expansion: Q heads (8) not divisible by K/V heads (3)` |

### 6.2 Expected GPU-side errors (static analysis only)

The pybind11 boundary checks `is_cuda`, FP16 dtype, contiguity, rank 4, then
batch/head/sequence/head-dim compatibility and `K.sizes() == V.sizes()`
(`src/bindings/pytorch_extension.cpp`).  These paths are covered by the GPU
class in `tests/test_input_validation.py`, but have **not** executed.

### 6.3 Gaps observed from source (static analysis only, not fixed)

- Python validates only `Q.dim()` and `Q.size(-1)`.  `_expand_kv_for_gqa`
  accesses `K.size(1)` before any K/V rank check, so a 1-D/0-D K can raise an
  `IndexError` instead of an explanatory error.
- There is no check that Q, K and V live on the same device.  A mixed-device
  call can pass the `is_cuda` checks and then read a foreign pointer.
- Empty sequences/head counts (`N=0` or `H=0`) are not rejected before launch;
  the launch geometry may be invalid.
- `scale` is only converted with `float(scale)`; there is no finiteness or
  positivity check.
- Non-contiguous inputs are silently copied by `.contiguous()` in the Python
  wrapper, so the C++ "must be contiguous" error is normally unreachable
  through the public API.

These are recorded for Phase 3; Phase 2 must not change behaviour.

---

## 7. CUDA stream and synchronisation findings

**Static analysis only** (no GPU execution):

1. No launcher takes a `cudaStream_t`.  Kernels use the legacy default stream
   via `<<<...>>>`.
2. Every launcher calls `cudaDeviceSynchronize()`
   (`src/kernels/flash_attention_forward.cu`), so the host blocks after every
   launch and unrelated device work is also waited on.
3. Because the kernel runs on the legacy default stream rather than PyTorch's
   current stream, a call made inside `torch.cuda.stream(non_default)` is not
   ordered on that stream.  The internal device sync happens to make the result
   usable, but that is not correct stream ordering.
4. `cudaDeviceSynchronize()` is not legal during CUDA graph capture, so the
   current launcher cannot be captured reliably.
5. Consequence for benchmarking: CUDA events must be recorded on the **default**
   stream.  Recording events on a non-default stream would not bracket the
   Turing kernel.  `benchmarks/benchmark_baseline.py` therefore measures on the
   default stream and documents this.

`tests/test_cuda_integration.py` contains minimal reproductions:

- run inside a non-default stream and check the output;
- sleep the device on a side stream and measure how long the next
  `flash_attention_forward` host call blocks (expected to block);
- attempt CUDA graph capture and record whether it fails.

These record observations; they do not modify or fix the implementation.
**Not tested** on a T4.

---

## 8. Kernel observations from static analysis

These are source-level facts, not measured performance:

- Active d=64 kernel: `flash_attention_forward_kernel_d64_wmma_qk_pv_br64_bc64`,
  `Br=64`, `Bc=64`, 128 threads, 40 KB dynamic shared memory.
- Active d=128 kernel: `flash_attention_forward_kernel_d128_wmma_qk_pv_br32`,
  `Br=32`, `Bc=32`, 128 threads, 40 KB dynamic shared memory.
- d=128: only warps 0 and 2 perform softmax and output accumulation; warps 1
  and 3 still execute the PV WMMA block, so that PV work is duplicated and
  discarded.  (Opportunity for Phase 4, not changed here.)
- Shared memory aliases K→P and S→T; the softmax probabilities take a
  FP32 → FP16 → FP32 round trip through shared memory.
- d=128 allocates 16 KB for `smem_S`/`smem_T` but uses about 4 KB per tile.
- Naive CUDA backend materialises a FP32 `[B*H, N, N]` workspace; long
  sequences can exhaust 16 GB.  The benchmark skips or runs memory-only for
  large workspaces and records the reason.

No performance numbers are inferred from these facts.

---

## 9. Benchmark methodology

`benchmarks/benchmark_baseline.py`:

- uses identical Q/K/V, dtype (FP16), causal flag and scale for every backend;
- fixes the seed per configuration;
- warms up before timing and records the actual warmup/iteration counts;
- reports **`gpu_ms`** (CUDA events on the default execution stream) and
  **`e2e_ms`** (host wall clock plus `torch.cuda.synchronize()`) separately;
- reports median, mean, population standard deviation, p95, min and max;
- records peak `torch.cuda.max_memory_allocated` during the timed loop, plus
  the increase over bytes already allocated before the loop;
- computes effective TFLOPS from `4·B·H·N²·D`, halved for causal;
- records correctness against the FP32 reference when the reference fits under
  the memory cap;
- verifies the SDPA backend actually selected on `sdpa_default` by profiling
  one call and storing the observed kernel names plus a heuristic label;
- records skipped/OOM/error workloads with a reason instead of dropping them;
- writes unique CSV and JSON files (`schema_version`, `run_id`, metadata,
  methodology, rows) and never overwrites an existing run;
- repeats run-level metadata (`run_id`, commit, GPU/CC/driver, CUDA, PyTorch,
  Python) in every CSV row so a sliced row stays self-describing.

### Workload presets

| Preset | B | H | N | d | causal |
|---|---|---|---|---|---|
| `quick` | 1 | 8 | 128, 512 | 64, 128 | both |
| `standard` | 1, 2 | 8, 16 | 128, 512, 2048 | 64, 128 | both |
| `full` | 1, 2, 4 | 8, 16 | 128, 512, 1024, 2048, 4096 | 64, 128 | both |

Backends: `sdpa_default`, `sdpa_efficient`, `sdpa_math`, `turing_attention`,
`naive_cuda`.  The naive backend is timed only for short sequences, run
memory-only for larger feasible workspaces, and skipped when its FP32 workspace
would exceed the configured cap.

**Not tested:** no benchmark row has been produced on a T4.  On the preparation
machine the harness writes only `"status": "skipped_no_cuda"`.

---

## 10. Results — `NOT MEASURED`

No T4 results exist yet.  Do not populate this section from estimates, source
inspection or another GPU.

When the T4 run is available, summarise:

1. run id, git commit, GPU/CC, driver, CUDA runtime and `nvcc`;
2. per-backend median/p95 `gpu_ms` and `e2e_ms`, TFLOPS and peak memory for each
   shape;
3. the observed SDPA backend on SM75 (raw kernel names are in the JSON);
4. correctness max/mean absolute error and pass/fail for each shape;
5. every skipped/OOM workload and why;
6. the raw CSV/JSON paths.

---

## 11. Limitations and open items

| Item | Label |
|---|---|
| Extension not built; `-arch=sm_75` not exercised | Not tested |
| T4 kernel correctness for d=64/128 | Not tested |
| Irregular-length boundary correctness | Not tested |
| GQA/MQA numeric correctness and expansion memory | Not tested (semantics verified on CPU) |
| Repeated-call determinism and memory growth | Not tested |
| Default-stream / `cudaDeviceSynchronize()` behaviour | Static analysis only |
| CUDA graph capture | Static analysis only |
| Actual SDPA backend on SM75 | Not tested |
| Nsight Compute counters | Not tested |
| `d=128` duplicate PV work | Static analysis only |
| K rank / device / empty-shape validation gaps | Static analysis only |
| Backward pass | Not implemented by design (inference only) |

---

## 12. Phase 3 recommendations (not started)

These follow from the Phase 2 findings and are listed for the next phase; no
Phase 3 work has begun.

1. Build and run the full suite on a T4; attach raw results to the report.
2. Fix stream handling and remove unconditional `cudaDeviceSynchronize()` only
   after the baseline is recorded, so the change is measurable.
3. Add the missing input-validation guards (K/V rank before GQA expansion,
   same-device check, empty-shape rejection).
4. Re-measure d=128 against the d=128 duplicate-PV observation.
5. Decide whether GQA expansion memory is acceptable or whether in-kernel GQA
   is worth the correctness risk.
6. Collect Nsight Compute metrics (Tensor Core utilisation, occupancy,
   registers, shared-memory throughput/bank conflicts, warp efficiency, launch
   overhead) to prioritise kernel work.

---

## 13. Files added in Phase 2

| File | Purpose |
|---|---|
| `tests/_harness.py` | Shared CUDA-optional test helpers, metadata, metrics, recorder |
| `tests/test_core_correctness.py` | Core d=64/128 matrix, scale, non-contiguous |
| `tests/test_irregular_lengths.py` | Boundary/partial-tile lengths |
| `tests/test_gqa_mqa.py` | GQA/MQA semantics, numerics, expansion memory |
| `tests/test_input_validation.py` | CPU and GPU validation error paths |
| `tests/test_repeated_calls.py` | Repeated calls, determinism, memory growth |
| `tests/test_cuda_integration.py` | Stream/sync/graph diagnostics |
| `benchmarks/benchmark_baseline.py` | Structured baseline harness |
| `benchmarks/results/README.md` | Raw-result conventions |
| `docs/T4_SETUP.md` | Reproducible T4 build/run guide |
| `docs/BASELINE_RESULTS.md` | This document |

Existing kernels, launchers, stream handling, tile sizes, shared-memory layout,
GQA implementation and Python API were **not modified** in Phase 2.

Phase 2 commits, in order (subject lines; see `git log` for hashes):

```text
tests: add Phase 2 correctness and integration suites
benchmark: add structured Phase 2 baseline harness
docs: add T4 setup and baseline results
benchmark: include run metadata in every CSV row
docs: clarify profiling metrics and CSV metadata
benchmark: avoid allocator churn in timed loop
benchmark: document warmup scope and build-flag source
```

No pushes were made.
