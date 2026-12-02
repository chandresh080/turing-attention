# Technical Audit — Turing Attention (SM75 / Turing)

**Status:** Phase 1 audit complete. Phase 2 harness, tests and documentation are
prepared; **T4 execution and measurement are still pending** (see the Phase 2
addendum in §14 and [`BASELINE_RESULTS.md`](BASELINE_RESULTS.md)).  
**Target hardware:** NVIDIA T4 (Turing, compute capability 7.5 / SM75), FP16 Tensor Cores.  
**Scope:** Inference-only forward attention. No backward pass.

---

## 1. Executive Assessment

The repository is a functional, inference-only FlashAttention v1 forward implementation for NVIDIA Turing (SM75). It correctly implements the online-softmax tiled algorithm with WMMA Tensor Core usage for both QK^T and PV. It is not production-grade: it forces a host-device synchronization after every kernel launch, ignores PyTorch's CUDA stream, materializes GQA/MQA expanded K/V tensors, performs FP16 round-trips of attention probabilities in shared memory, lacks backward support, and has incomplete test coverage.

**Verification status:** All claims are verified directly from source code unless marked "inferred." No tests were executed (no local NVIDIA GPU available).

---

## 2. Repository Architecture and Execution Flow

### 2.1 Repository Structure

```
turing-attention/
├── setup.py                          # CUDAExtension build, -arch=sm_75
├── DESIGN.md                         # Design notes, tile sizes, SM aliasing
├── LICENSE                           # MIT (Chandresh Pandey, 2026)
├── .gitignore
├── docs/
│   └── TECHNICAL_AUDIT.md            # This document
├── src/
│   ├── __init__.py                   # EMPTY (0 lines)
│   ├── turing_attention/
│   │   ├── __init__.py               # exports flash_attention_forward, version
│   │   └── ops.py                    # Python API, autograd.Function, GQA expansion
│   ├── bindings/
│   │   └── pytorch_extension.cpp     # pybind11 module, 4 exposed functions
│   ├── kernels/
│   │   ├── utils.cuh                 # EMPTY (0 lines)
│   │   ├── naive_attention.cu        # O(N^2) 3-kernel reference (qk, softmax, pv)
│   │   └── flash_attention_forward.cu # 4 FlashAttention kernels + 3 launchers
│   └── reference/
│       ├── attention_ref.py          # FP32 PyTorch reference attention
│       └── correctness.py            # check_correctness() utility
├── benchmarks/
│   ├── benchmark_attention.py        # Multi-backend harness
│   ├── benchmark_d64_d128.py         # d64 vs d128 vs SDPA
│   ├── benchmark_three_kernels.py    # scalar vs wmma_qk vs wmma_qk_pv
│   ├── benchmark_scalar_vs_wmma.py   # scalar vs wmma_qk vs SDPA
│   └── benchmark_tensorcore_roofline.py
├── examples/
│   └── llama_attention_replacement.py  # HF SDPA monkey-patch
└── tests/
    ├── test_api.py
    ├── test_correctness.py
    ├── test_flash_forward.py
    ├── test_flash_d128.py
    ├── test_flash_wmma_qk.py
    ├── test_flash_wmma_qk_pv.py
    └── test_prefill_correctness.py
```

### 2.2 Build Configuration (`setup.py`)

- Extension name: `turing_attention_cuda`
- Sources: `pytorch_extension.cpp`, `naive_attention.cu`, `flash_attention_forward.cu`
- NVCC flags: `-O3 -arch=sm_75 --use_fast_math -lineinfo`
- CXX flags: `-O3`
- Architecture: **sm_75 only** (Turing). No fatbin, no multi-arch support.

### 2.3 Execution Flow — One Complete Forward Call

1. **Python API entry** — `src/turing_attention/ops.py:55` `flash_attention_forward()`
   - Validates `Q.dim() == 4` (line 70)
   - Validates `head_dim in (64, 128)` (lines 73–77)
   - Defaults `scale = 1/sqrt(head_dim)` (lines 79–80)
   - Calls `TuringAttentionFunction.apply(Q, K, V, causal, scale)` (line 82)

2. **Autograd forward** — `ops.py:30` `TuringAttentionFunction.forward`
   - GQA/MQA expansion: `_expand_kv_for_gqa(Q, K, V)` (line 36)
   - `.contiguous()` on Q, K, V (lines 39–41)
   - Calls `_C.flash_attention_forward(Q, K, V, causal, float(scale))` (line 43)
   - `ctx.save_for_backward(Q, K, V, out)` (line 44)

3. **GQA/MQA expansion** — `ops.py:6` `_expand_kv_for_gqa`
   - If `h_q == h_kv`: returns K, V unchanged
   - Validates `h_q % h_kv == 0`, raises `RuntimeError` otherwise (lines 19–22)
   - `K.repeat_interleave(factor, dim=1).contiguous()` (line 25) — materializes expanded K/V

4. **C++ binding** — `src/bindings/pytorch_extension.cpp:52` `flash_attention_forward`
   - `check_tensor()`: is_cuda, dtype==kFloat16, is_contiguous, dim==4 (lines 21–26)
   - Shape consistency checks between Q, K, V (lines 59–64)
   - Allocates `O = torch::empty_like(Q)` (line 70)
   - Calls `launch_flash_attention_forward(...)` (line 71)
   - **No stream parameter captured**

5. **CUDA kernel dispatch** — `src/kernels/flash_attention_forward.cu:795`
   - `head_dim == 64` → `flash_attention_forward_kernel_d64_wmma_qk_pv_br64_bc64` (line 801)
   - `head_dim == 128` → `flash_attention_forward_kernel_d128_wmma_qk_pv_br32` (line 807)
   - `cudaDeviceSynchronize()` after every launch (line 816)

---

## 3. CUDA Kernel Walkthrough

### 3.1 Kernels Implemented

| Kernel | head_dim | Br | Bc | WMMA | Dispatched by default |
|--------|----------|-----|-----|------|----------------------|
| `flash_attention_forward_kernel_d64_scalar` | 64 | 32 | 32 | No | No |
| `flash_attention_forward_kernel_d64_wmma_qk` | 64 | 32 | 32 | QK only | No |
| `flash_attention_forward_kernel_d64_wmma_qk_pv_br64_bc64` | 64 | 64 | 64 | QK + PV | **Yes** |
| `flash_attention_forward_kernel_d128_wmma_qk_pv_br32` | 128 | 32 | 32 | QK + PV | **Yes** |

### 3.2 Tensor Core / WMMA Usage

- WMMA configuration: `m16n16k16` (lines 15–17 of .cu)
- FP16 input fragments, FP32 accumulator fragment
- QK^T: A fragment = Q (row_major), B fragment = K (col_major — transpose trick), accumulator stored to `smem_S` as float
- PV: A fragment = P (row_major), B fragment = V (row_major), accumulator stored to `smem_T` as float

### 3.3 Warp Assignment

**d=64 (Br=64, 4 warps, 128 threads):** Warps own rows [0–15], [16–31], [32–47], [48–63]. All 4 warps execute QK^T and the PV WMMA step. Only `lane_id < 16` per warp participates in softmax and in the final output accumulation, so those phases use half the lanes.

**d=128 (Br=32, 4 warps, 128 threads):** Only `warp_id == 0 || warp_id == 2` (`is_sf`) perform softmax and output accumulation. Warps 1 and 3 compute QK^T, and they also execute the PV WMMA block; because their PV results are not consumed, that work is duplicated rather than useful.

### 3.4 Online Softmax

Each participating lane tracks `(mi, li, o_acc)` across KV tiles:
- `m_new = max(mi, row_max(S_tile))`
- `alpha = exp(mi - m_new)`
- `o_acc = o_acc * alpha + P_tile @ V_tile`
- `li = li * alpha + row_sum(P_tile)`
- `mi = m_new`
- Final: `O = o_acc / li`

This matches the standard FlashAttention v1 formulation (DESIGN.md §2.6). Numerically stable: `-FLT_MAX` initialization, `exp(x - max)` formulation, running max rescaling.

---

## 4. Memory Hierarchy and Tensor Core Analysis

### 4.1 Shared Memory Layout (40 KB, < 48 KB SM75 limit)

**d=64:**
```
offset 0x0000  - 0x1FFF  : smem_Q   [64×64] half  = 8 KB   (persistent)
offset 0x2000  - 0x3FFF  : smem_K   [64×64] half  = 8 KB   -> aliases smem_P
offset 0x4000  - 0x5FFF  : smem_V   [64×64] half  = 8 KB
offset 0x6000  - 0x9FFF  : smem_S   [64×64] float = 16 KB  -> aliases smem_T
```
Aliasing: `smem_P` = `smem_K`, `smem_T` = `smem_S`. Q is NOT aliased (persists across KV tiles).

**d=128:** Same layout, but Br=32, Bc=32, D=128. smem_S/T allocated as 16 KB but only 4 KB used (32×32 floats) — 12 KB allocated but unused.

### 4.2 Shared Memory Staging Traffic

Per KV tile: S→P→T three store+load cycles (float 16KB → half 8KB → float 16KB). DESIGN.md §3.1 identifies this staging as a primary structural cost. No roofline-efficiency figure is asserted here: an independent performance baseline is pending.

### 4.3 FP16 Probability Round-Trip

Softmax probabilities computed in FP32 (`__expf`), stored to `smem_P` as `__float2half(p)`, then reloaded as half fragments for PV WMMA. Probabilities are quantized to FP16 before PV.

---

## 5. Numerical Correctness Assessment

### 5.1 Test Coverage

| Test File | Covered |
|-----------|---------|
| `test_correctness.py` | Naive CUDA vs reference vs SDPA; B∈{1,2}, H∈{8,16}, N∈{128,256,512,1024}, d∈{64,128}, causal∈{F,T} |
| `test_flash_forward.py` | Default d=64 kernel vs reference; B∈{1,2}, H∈{8,16}, N∈{128,256,512} |
| `test_flash_d128.py` | d=64 regression + d=128; various B,H,N,causal |
| `test_flash_wmma_qk.py` | WMMA-QK vs scalar vs reference; d=64 |
| `test_flash_wmma_qk_pv.py` | WMMA-QK+PV vs reference vs WMMA-QK; d=64 |
| `test_api.py` | API validation; B=1,H=8,N=128,d=64 only |
| `test_prefill_correctness.py` | Qwen2-0.5B end-to-end logits; requires GPU + model download |
| `test_core_correctness.py` (Phase 2) | d=64/128, causal/non-causal, custom scale, non-contiguous, FP32 + SDPA references |
| `test_irregular_lengths.py` (Phase 2) | Boundary lengths around the 32/64 tiles, both causal settings, d=64/128 |
| `test_gqa_mqa.py` (Phase 2) | MHA/GQA/MQA semantics, indivisible heads, numeric parity, expansion memory |
| `test_input_validation.py` (Phase 2) | CPU and GPU validation error paths |
| `test_repeated_calls.py` (Phase 2) | Determinism, interleaved shapes, allocator growth |
| `test_cuda_integration.py` (Phase 2) | Non-default stream, host blocking, CUDA graph capture |

**Tolerance:** `atol=1e-2, rtol=1e-2` (matches FP16 attention tolerance target).

**Execution status:** the Phase 2 files above are prepared but have not been run
on a T4.  Only their CPU-executable paths have executed (see §14).

### 5.2 Gaps in Correctness Testing

- ~~No GQA/MQA correctness tests (`H_q != H_kv` never tested)~~ — Phase 2 tests
  added (`test_gqa_mqa.py`); not yet executed on a T4.
- ~~No non-contiguous tensor tests~~ — added to `test_core_correctness.py`;
  not yet executed on a T4.
- ~~No irregular sequence lengths~~ — added in `test_irregular_lengths.py`;
  not yet executed on a T4.
- ~~No repeated-call tests~~ — added in `test_repeated_calls.py`; not yet
  executed on a T4.
- No gradient/backward tests beyond the NotImplementedError check (by design:
  inference only).
- GPU-only tests previously returned silently; the Phase 2 suites skip
  explicitly and record nothing when the kernel/GPU is unavailable.
- Gaps that remain in the product code (not test coverage): K/V rank is used
  before validation, no same-device check, no empty-shape rejection, and no
  finiteness check on `scale`.  These are documented for Phase 3 and were not
  changed.

---

## 6. PyTorch Integration Assessment

### 6.1 CUDA Stream Handling — Critical Issue

No stream parameter anywhere in the call chain. Kernels launch on the default stream (stream 0), and `cudaDeviceSynchronize()` is a device-wide barrier. The barrier does not make the kernel use PyTorch's current stream.

**Consequences:**
- Work is not ordered on PyTorch's current stream
- Incompatible with CUDA graph capture (`cudaDeviceSynchronize` not allowed in graph capture)
- No stream overlap possible
- Host-side blocking after every launch

### 6.2 Unnecessary Synchronization

`cudaDeviceSynchronize()` called in all three launchers (`flash_attention_forward.cu:816, 832, 848`) and `naive_attention.cu:163`. Every kernel launch forces a full host-device sync.

### 6.3 Autograd Behavior

`forward()` saves tensors for backward but `backward()` raises `NotImplementedError` (ops.py:48–52). Forward-only, inference only.

### 6.4 GQA/MQA Memory Cost

`_expand_kv_for_gqa` uses `repeat_interleave` which materializes expanded K/V tensors. Memory cost scales by factor = H_q / H_kv (e.g., MQA with H_kv=1, H_q=32 → 32× larger K/V).

---

## 7. Test Coverage Gaps (Ranked by Severity)

| Severity | Gap | File |
|----------|-----|------|
| High | No backward pass (documented as missing in DESIGN.md §4.1) | ops.py:48–52 |
| Medium | No GQA/MQA correctness tests | tests/ |
| Medium | No irregular sequence length tests | tests/ |
| Medium | No non-contiguous tensor tests | tests/ |
| Low | No repeated-call tests | tests/ |
| Low | Limited invalid input tests | tests/ |

---

## 8. Benchmarking Methodology Assessment

### 8.1 Weaknesses

1. **Double function execution** in `safe_backend_run` (`benchmark_attention.py:202–204`): `benchmark_timed()` runs the function, then `measure_peak_memory()` calls it again.
2. **Synchronization inside timing loop** (`benchmark_attention.py:159–164`): `torch.cuda.synchronize()` after each iteration.
3. **`turing_attention` only tests d=64** (`benchmark_attention.py:134`): d=128 performance not measured in the main harness.
4. **No statistical analysis:** Median only, no mean, standard deviation, or confidence intervals.
5. **Python overhead included:** Timing measures Python→C++→CUDA launch overhead, not just kernel time.
6. **Results directory gitignored** (`.gitignore:46`): No historical baseline exists.

**Phase 2 response:** `benchmarks/benchmark_baseline.py` supersedes the old
harness for baseline work.  It measures GPU-event time and end-to-end time
separately, reports median/mean/stddev/p95, records peak allocated memory,
verifies the SDPA backend actually selected on `sdpa_default`, records
warmup/iterations per row, writes unique CSV+JSON runs with full environment
metadata, and reports skipped/OOM workloads explicitly.  The older scripts are
left in place.  The new harness has not been executed on a T4.

---

## 9. Ranked Performance Bottlenecks

| Rank | Bottleneck | Location |
|------|-----------|----------|
| 1 | `cudaDeviceSynchronize()` after every launch | `flash_attention_forward.cu:816, 832, 848` |
| 2 | No CUDA stream parameter | `pytorch_extension.cpp:71`, `flash_attention_forward.cu:795` |
| 3 | Shared memory staging (S→P→T, 3 cycles/tile) | `flash_attention_forward.cu:449–549` |
| 4 | FP16 probability round-trip | `flash_attention_forward.cu:495, 719` |
| 5 | GQA/MQA materializes expanded K/V | `ops.py:25–26` |
| 6 | Scalar softmax outside Tensor Core path | `flash_attention_forward.cu:463–512` |
| 7 | Softmax and output accumulation use 16 lanes per warp (d=64) | `flash_attention_forward.cu:463, 551` |
| 8 | High register pressure reported during development; recheck with compiler resource output | DESIGN.md §3.1 |
| 9 | d=128: warps 1,3 skip softmax and duplicate PV work | `flash_attention_forward.cu:596, 739` |
| 10 | d=128: smem_S/T overallocated (16KB vs 4KB used) | `flash_attention_forward.cu:599–605` |

---

## 10. Ranked Engineering Opportunities

| Rank | File/Function | Problem | Proposed Change | Difficulty | Correctness Risk |
|------|--------------|---------|-----------------|------------|------------------|
| 1 | `launch_flash_attention_forward` | `cudaDeviceSynchronize()` blocks host | Remove sync, add stream param | Low | Low |
| 2 | `flash_attention_forward` (C++) | No stream param | Add `cudaStream_t` from PyTorch | Low | Low |
| 3 | d64/d128 kernels | S→P→T staging in smem | Fragment-fused softmax | High | High |
| 4 | `_expand_kv_for_gqa` | `repeat_interleave` materializes K/V | In-kernel GQA | Medium | Medium |
| 5 | d64 kernel | `lane_id < 16` for softmax and output accumulation | Use all 32 lanes per warp where feasible | Medium | Medium |
| 6 | d128 kernel | smem_S/T 16KB allocated, 4KB used | Right-size dynamic smem | Low | Low |

---

## 11. Five-Phase Implementation Roadmap

| Phase | Focus | Status |
|-------|-------|--------|
| 1 | Audit and baseline (this document) | Complete |
| 2 | Build reproducibility and correctness | Harness/tests/docs prepared; T4 execution pending |
| 3 | Integration and architecture improvements | Planned |
| 4 | CUDA kernel optimization | Planned |
| 5 | Final benchmarking, documentation, evaluation | Planned |

---

## 12. Risks and Feasibility on NVIDIA T4

**SM75-supported features (verified from source):** WMMA m16n16k16 with FP16/FP32, `__expf`, 48 KB shared memory, 128 threads/block, 255 registers/thread max.

**Ampere-only features (NOT used):** `cp.async` async copy, TMA, newer mma.sync shapes — all absent from code.

**Hopper-only features (NOT used):** TMA, async barrier, thread block cluster — all absent.

**Compatibility:** Code is SM75-compatible. `-arch=sm_75` flag is correct for T4.

**Key risks:** No backward pass (inference only); no local GPU for verification (all claims require T4 execution); fragment-fused softmax is high-risk (warp-level softmax with `__shfl_sync`).

---

## 13. Files Expected to Change in Later Phases

| Phase | Files |
|-------|-------|
| 1 | None (audit only — this document) |
| 2 | `tests/_harness.py`, Phase 2 `tests/test_*.py`, `benchmarks/benchmark_baseline.py`, `docs/T4_SETUP.md`, `docs/BASELINE_RESULTS.md` (no kernel/API changes) |
| 3 | `src/turing_attention/ops.py`, `src/kernels/flash_attention_forward.cu` |
| 4 | `src/kernels/flash_attention_forward.cu` |
| 5 | `benchmarks/*.py`, `DESIGN.md` |

---

**Verification key:** Verified directly from source code / Inferred from static analysis / Not yet verified (requires T4 hardware execution).

---

## 14. Phase 2 addendum — prepared artefacts, not yet executed

This section records what Phase 2 added without changing any kernel or public
API.  Full detail and the hardware checklist live in
[`BASELINE_RESULTS.md`](BASELINE_RESULTS.md) and [`T4_SETUP.md`](T4_SETUP.md).

### 14.1 What was verified on CPU execution

- Python input validation: Q rank 3/5, unsupported head_dim, indivisible GQA
  heads raise the documented exceptions.
- GQA/MQA expansion: MHA is a no-op; `repeat_interleave` grouping maps query
  head `h` to KV head `h // factor`; indivisible heads raise.
- The benchmark harness exits cleanly without CUDA and writes a
  `"status": "skipped_no_cuda"` JSON record rather than inventing timings.

### 14.2 What remains hardware-dependent (`NOT MEASURED`)

- Building the extension on a T4 and confirming `-arch=sm_75`.
- Every kernel correctness case, irregular-length boundary, GQA/MQA numeric
  case and repeated-call memory check.
- Default-stream and `cudaDeviceSynchronize()` timing behaviour, non-default
  stream ordering, host blocking and CUDA graph capture.
- Actual SDPA backend selection on SM75.
- All benchmark latency, TFLOPS and peak-memory figures.
- Nsight Compute counters.

### 14.3 Findings recorded, intentionally not fixed

- Launchers use the legacy default stream and call `cudaDeviceSynchronize()`.
- d=128 warps 1 and 3 execute PV work whose result is discarded.
- GQA/MQA expands K/V to query-head width in Python before the launch.
- K/V rank, same-device consistency and empty shapes are not validated before
  the kernel/expansion path.
- The naive CUDA backend materialises an FP32 `[B*H, N, N]` workspace.

Phase 2 does not begin Phase 3 and does not optimise the kernels.