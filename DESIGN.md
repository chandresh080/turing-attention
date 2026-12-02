# Design Notes — Turing Attention

## 1. Problem statement

The official FlashAttention kernels target SM80 and newer GPUs. Turing (SM75) lacks several features those implementations depend on, including `cp.async` and the larger shared-memory budgets available on later architectures. Turing Attention studies a narrower question: how far can a memory-efficient, tiled attention forward pass go on SM75 using only WMMA Tensor Core operations and conventional shared memory?

The repository contains an inference-only CUDA forward implementation, a PyTorch extension, correctness checks, benchmark scripts, and a HuggingFace integration example.

This document records the design decisions behind the current kernels. It is not a performance report.

---

## 2. Key design decisions

### 2.1 Tile sizes

**d=64: Br=64, Bc=64**

With `Br=64`, four warps map naturally to four 16-row query blocks. With `Bc=64`, the KV loop performs fewer iterations than a 32-column tile, at the cost of higher register pressure.

Shared memory usage with aliasing is 40 KB, within the default 48 KB per-block limit on SM75.

**d=128: Br=32, Bc=32**

For `D=128`, a 32-row query tile keeps each warp responsible for 16 rows. Larger tiles are not practical within the shared-memory budget: Q alone occupies 8 KB, leaving limited space for K, V, score, probability, and output staging buffers.

### 2.2 Shared memory aliasing

The pipeline for each KV tile is:

```text
Q @ K^T -> smem_S -> softmax -> smem_P -> P @ V -> smem_T -> o_acc
```

Buffers S and T are never live at the same time. Buffers K and P are never live at the same time. This allows:

- `smem_P` to alias `smem_K`, because K is dead after QKᵀ.
- `smem_T` to alias `smem_S`, because S is dead after softmax.

Q must not be aliased because it persists across every KV tile. Aliasing reduces the allocation from roughly 60 KB to 40 KB.

### 2.3 WMMA layout for QKᵀ

Compute `S = Q @ K^T`, where Q and K are both `[Br x D]`.

With WMMA `m16n16k16`:

- A fragment: `Q[row_block : +16, k_step*16 : +16]`, row-major.
- B fragment: `K[col_block : +16, k_step*16 : +16]`, column-major.

Using a column-major B fragment computes `A @ B^T` without an explicit transpose.

For `d=64`, there are four k-steps across D. For `d=128`, there are eight. Each warp accumulates one 16-row output block across the KV columns assigned to it.

### 2.4 WMMA layout for PV

Compute `T = P @ V`, where P is `[Br x Bc]` and V is `[Bc x D]`.

- A fragment: `P[row_block : +16, k_step*16 : +16]`, row-major.
- B fragment: `V[k_step*16 : +16, t_col : +16]`, row-major.

For the default `d=64` kernel, `Bc=64` gives four k-steps and four output column blocks across D. For `d=128`, `Bc=32` gives two k-steps and eight column blocks.

### 2.5 Causal pruning

For each `(q_tile, kv_tile)` pair:

```text
q_tile_start = q_tile * Br
q_tile_end   = min(q_tile * Br + Br - 1, seq_len - 1)
k_start      = kv_tile * Bc
k_end        = min(kv_tile * Bc + Bc - 1, seq_len - 1)
```

Three cases follow:

- `k_start > q_tile_end`: the whole tile is above the diagonal, so the KV loop can break.
- `k_end <= q_tile_start`: the whole tile is below the diagonal, so no per-element mask is needed.
- Otherwise: a partial tile requires an element-wise causal mask during softmax.

The structural effect is that a causal forward pass skips roughly half of the KV-tile work relative to a dense pass. The measured effect on a given GPU and shape must come from the benchmark harness, not from this design note.

### 2.6 Online softmax

Each participating lane tracks `(m, l, o_acc)` across KV tiles:

```text
m_new = max(m, row_max(S_tile))
alpha = exp(m - m_new)
o_acc = o_acc * alpha + P_tile @ V_tile
l     = l * alpha + row_sum(P_tile)
m     = m_new
```

The final result is `O = o_acc / l`. This is mathematically equivalent to computing full `softmax(QK^T / sqrt(d))V` without materializing the N×N matrix.

### 2.7 GQA/MQA support

The Python layer handles grouped-query and multi-query attention before the kernel call:

```python
if H_q != H_kv:
    factor = H_q // H_kv
    K = K.repeat_interleave(factor, dim=1).contiguous()
    V = V.repeat_interleave(factor, dim=1).contiguous()
```

The CUDA kernel always receives `H_q == H_kv`. This keeps kernel logic simple at the cost of materializing expanded K/V tensors in GPU memory.

---

## 3. Performance model and evidence status

### 3.1 Where execution time goes

Both QKᵀ and PV use WMMA Tensor Core operations. The remaining cost is dominated by data movement and control flow around those operations:

1. **Shared-memory staging.** Each KV tile performs store/load cycles through `smem_S`, `smem_P`, and `smem_T` because softmax runs outside the Tensor Core path.
2. **Scalar softmax.** Row maximum, exponentiation, and row sums execute in scalar FP32. These operations cannot run on Tensor Cores in the current design.
3. **Synchronization.** Multiple `__syncthreads()` calls per KV tile separate QKᵀ, softmax, and PV phases.
4. **Register pressure.** The d=64 kernel uses a large per-thread register budget, which limits occupancy.
5. **Partial warp utilisation.** In the d=64 kernel only 16 lanes per warp participate in softmax and in the final output accumulation, although the PV WMMA step itself uses full warps. In the d=128 kernel two of four warps handle softmax and output accumulation, and the other two duplicate PV work whose results are never consumed.

### 3.2 Design trade-offs

The following observations guided development, but they are hypotheses and design rationale, not benchmark results:

- Tensor Core QKᵀ is expected to outperform a scalar dot-product formulation.
- Tensor Core PV removes another scalar inner loop but adds probability staging.
- A 64-row query tile keeps all four warps active, while a 64-column KV tile reduces loop iterations but increases register pressure.
- Causal tile pruning removes structurally unnecessary work and is therefore attractive before low-level tuning.
- Shared-memory aliasing saves space, but space is not the primary bottleneck once the kernel fits.

These effects need to be measured under the benchmark harness before they are presented as performance results.

---

## 4. Known limitations and future work

### 4.1 Forward only

Backward pass support would require:

- Materializing softmax statistics (log-sum-exp per row) during forward.
- Storing those statistics for the backward pass.
- Implementing a backward CUDA kernel that recomputes attention scores.

None of this is implemented. The project is inference-only.

### 4.2 KV-cache decode is not accelerated

The current implementation targets prefill. Decode, where a single query attends to a cached KV sequence, falls back to PyTorch SDPA in the example integration. Decode requires a different kernel shape and is orthogonal to the current prefill design.

### 4.3 Register pressure and tile sizes

A larger KV tile reduces loop iterations but increases register pressure. Making larger tiles viable would require reducing live state per thread, for example by restructuring the softmax and accumulation phases.

### 4.4 Fragment-fused design

The next architectural idea is to avoid materializing `smem_S`, `smem_P`, and `smem_T`, keeping attention scores in WMMA accumulator registers between phases. That requires warp-level softmax over accumulator fragments using shuffle operations. It is a substantial redesign and remains future work; no performance outcome is claimed for it.

---

## 5. Design observations

### 5.1 Memory efficiency is not compute efficiency

FlashAttention's primary value is memory scaling, not automatic compute speedup. On SM75, without `cp.async`, the tiled implementation can avoid the O(N²) score matrix while still paying for shared-memory staging and scalar softmax. Memory savings and arithmetic throughput should be evaluated separately.

### 5.2 Kernel-level and end-to-end behaviour are different questions

A kernel-level ratio does not determine end-to-end model throughput. Prefill and decode have different bottlenecks, and integration overhead, fallback paths, and host synchronization all affect a real pipeline. Turing Attention has not established an end-to-end result; any future end-to-end claim must come from a controlled measurement with recorded hardware, inputs, and methodology.

### 5.3 Structural optimization before micro-tuning

Skipping whole KV tiles in the causal case removes work before instruction-level tuning begins. This is a design principle rather than a measured result: algorithmic pruning is usually easier to justify than register-level adjustments whose effect depends on occupancy.

### 5.4 SM75 is a different target from SM80+

Missing `cp.async`, smaller shared memory, and the absence of newer asynchronous copy paths change the optimization space. Techniques from papers and kernels targeting SM80+ do not transfer unchanged to Turing. Tile sizes, synchronization, and memory layout must be re-evaluated for SM75.

---

## 6. File structure

```text
src/
  kernels/
    naive_attention.cu             O(N^2) reference kernel
    flash_attention_forward.cu     FlashAttention-style forward kernels
    utils.cuh                      Reserved for shared CUDA utilities
  bindings/
    pytorch_extension.cpp          pybind11 bridge
  turing_attention/
    __init__.py                    Public Python API
    ops.py                         autograd.Function and GQA expansion
  reference/
    attention_ref.py               FP32 PyTorch reference
    correctness.py                 Correctness-comparison utility
benchmarks/
  benchmark_attention.py           Multi-backend benchmark harness
  benchmark_d64_d128.py            d=64 versus d=128 comparison
  benchmark_scalar_vs_wmma.py      Scalar versus WMMA comparison
  benchmark_three_kernels.py       Scalar, QK-only, and QK+PV comparison
  benchmark_tensorcore_roofline.py GEMM throughput probe
tests/
  test_correctness.py              Naive CUDA correctness
  test_flash_forward.py            Default d=64 kernel correctness
  test_flash_wmma_qk.py            WMMA QK^T correctness
  test_flash_wmma_qk_pv.py         WMMA QK^T + PV correctness
  test_flash_d128.py               d=128 correctness and regression
  test_api.py                      Python API behaviour
  test_prefill_correctness.py      End-to-end logit comparison
examples/
  llama_attention_replacement.py   HuggingFace SDPA monkey-patch
```

Kernel source filenames retain `flash_attention_forward` because they implement the FlashAttention algorithm; they are not project-identity references.

---

## 7. References

- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., and Ré, C. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- NVIDIA. "Programming Tensor Cores in CUDA 9." CUDA C++ Programming Guide, WMMA API.
- NVIDIA. "NVIDIA Turing GPU Architecture." Whitepaper, 2018.
