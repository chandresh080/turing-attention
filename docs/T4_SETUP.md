# Reproducible NVIDIA T4 (SM75) setup

This guide provisions a machine, builds the `turing_attention_cuda` extension
with `-arch=sm_75`, verifies that the binary really targets Turing, and runs the
Phase 2 correctness and benchmark suites.

It is written for an **NVIDIA T4, compute capability 7.5 (SM75), 16 GB**.  Every
command is meant to be copied literally.  Nothing here asserts that a build or
test has already happened on a T4; the [checklist](#hardware-dependent-checklist)
at the end lists what must still be executed on the GPU host.

---

## 1. Provision the GPU host

Use any provider or on-prem machine that exposes a T4 to the operating system.
The GPU must be visible to the container/VM (PCI passthrough or vGPU), not only
listed by the provider console.

Recommended baseline image:

- Ubuntu 22.04 LTS (20.04 also works)
- NVIDIA driver **>= 525** (CUDA 12.x capable; 550.x is a good choice)
- ~20 GB free disk for CUDA toolkit, PyTorch and the build
- At least 16 GB host RAM

Verify the GPU *before* installing anything else:

```bash
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap \
           --format=csv
```

Expected values:

```text
name, Tesla T4
compute_cap, 7.5
memory.total, 15360 MiB (approximately; 16 GB class)
driver_version, >= 525
```

If `compute_cap` is not `7.5`, stop: the rest of this guide assumes SM75.

---

## 2. Understand CUDA runtime vs CUDA toolkit

These are different things and the distinction matters for this project:

| Piece | What it is | How to check |
|---|---|---|
| CUDA **runtime** | The user-mode CUDA libraries shipped with the PyTorch wheel (`+cu124` means CUDA 12.4). | `python -c "import torch; print(torch.version.cuda)"` |
| CUDA **toolkit** | `nvcc`, headers and linker needed to compile `.cu` files. | `nvcc --version` and `echo $CUDA_HOME` |
| NVIDIA **driver** | Kernel driver; must support the runtime/toolkit version. | `nvidia-smi` |

A PyTorch wheel can execute without `nvcc`, but this repository compiles a CUDA
extension and therefore **requires the toolkit**.  Install a toolkit whose major
version matches the PyTorch build (CUDA 12.4 for `torch==2.5.0+cu124`).

---

## 3. Install the CUDA toolkit

Pick one method.  The runfile is the least surprising on a clean Ubuntu image.

### Option A — NVIDIA runfile

```bash
cd /tmp
wget https://developer.download.nvidia.com/compute/cuda/12.4.1/local_installers/cuda_12.4.1_550.54.15_linux.run
sudo sh cuda_12.4.1_550.54.15_linux.run --toolkit --silent --override
```

### Option B — distribution packages

Follow NVIDIA's official CUDA 12.4 repository instructions for your Ubuntu
release, then:

```bash
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-4
```

After either method, export the toolkit location (add to `~/.bashrc` to make it
persistent):

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
```

Verify the compiler:

```bash
nvcc --version
# should report release 12.4
echo "$CUDA_HOME"
```

If `nvcc --version` reports a different major version, either install the
matching toolkit or install a PyTorch wheel built for the toolkit you have.

---

## 4. Create a Python environment and install dependencies

Python 3.10–3.12 is supported (`python_requires>=3.10`).

```bash
python3 -m venv ~/.venvs/turing-attention
source ~/.venvs/turing-attention/bin/activate
python -m pip install --upgrade pip wheel setuptools
```

Install PyTorch with the CUDA 12.4 build and the test dependencies:

```bash
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install pytest numpy ninja
```

Confirm that PyTorch can see the T4:

```bash
python - <<'PY'
import torch
print("torch     :", torch.__version__)
print("cuda rt   :", torch.version.cuda)
print("available :", torch.cuda.is_available())
print("device    :", torch.cuda.get_device_name(0))
print("cc        :", torch.cuda.get_device_capability(0))
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
assert torch.cuda.get_device_capability(0) == (7, 5), "target is not SM75/T4"
PY
```

---

## 5. Clone and build

```bash
git clone <repository-url> turing-attention
cd turing-attention
git rev-parse HEAD          # record this for the results metadata
```

The build configuration is fixed in `setup.py`:

```text
nvcc: -O3 -arch=sm_75 --use_fast_math -lineinfo
cxx : -O3
```

Build in editable mode (recommended, so `import turing_attention` works from any
directory in the environment):

```bash
python -m pip install -e . -v
```

Or build in place:

```bash
python setup.py build_ext --inplace -v
```

A source build may take a few minutes.  Watch the verbose output for the `nvcc`
invocation and confirm the flag `-arch=sm_75` is present.

### Verify the compiled binary targets SM75

```bash
SO=$(python - <<'PY'
import importlib.util
spec = importlib.util.find_spec("turing_attention_cuda")
print(spec.origin if spec else "")
PY
)
echo "$SO"
cuobjdump --list-elf "$SO"          # expect an sm_75 entry
cuobjdump -sass "$SO" | grep -m1 -E "sm_75|SM75" || true
```

If `cuobjdump` is not on `PATH`, use `$CUDA_HOME/bin/cuobjdump`.

### Import and smoke test

```bash
python - <<'PY'
import math, torch
from turing_attention import flash_attention_forward

Q = torch.randn(1, 8, 128, 64, dtype=torch.float16, device="cuda")
K = torch.randn_like(Q)
V = torch.randn_like(Q)
O = flash_attention_forward(Q, K, V, causal=True, scale=1 / math.sqrt(64))
assert O.shape == Q.shape and O.dtype == torch.float16
print("smoke forward OK", O.shape, O.abs().mean().item())
PY
```

---

## 6. Run the correctness suite

Phase 2 adds `unittest`-style suites that skip cleanly when the GPU or extension
is missing.  On the T4 the GPU-dependent cases must run, not skip.

```bash
# Phase 2 suites
python -m pytest tests/test_core_correctness.py \
                 tests/test_irregular_lengths.py \
                 tests/test_gqa_mqa.py \
                 tests/test_input_validation.py \
                 tests/test_repeated_calls.py \
                 tests/test_cuda_integration.py -v
```

Legacy script-style checks are run directly:

```bash
python tests/test_correctness.py
python tests/test_flash_forward.py
python tests/test_flash_d128.py
python tests/test_flash_wmma_qk.py
python tests/test_flash_wmma_qk_pv.py
python tests/test_api.py
```

The Phase 2 suites write one CSV per suite to `results/`
(`correctness_<suite>_<run_id>.csv`).  Keep those files with the benchmark
output.  GPU-only tests report `SKIP` on a CPU-only machine; that is **not**
evidence that they pass on a T4.

Optional end-to-end check (downloads a small model):

```bash
python -m pip install transformers
python tests/test_prefill_correctness.py
```

---

## 7. Run the baseline benchmark

```bash
python benchmarks/benchmark_baseline.py --preset standard
```

Useful variants:

```bash
# Quick sanity pass while bringing the machine up
python benchmarks/benchmark_baseline.py --preset quick

# Full matrix (larger sequences, more batch/head combinations)
python benchmarks/benchmark_baseline.py --preset full

# Fixed iteration counts and a recognizable run id
python benchmarks/benchmark_baseline.py \
    --preset standard --warmup 10 --iters 50 --run-id t4_phase2_baseline
```

Raw output is written to `benchmarks/results/` as
`baseline_<run_id>.csv` and `baseline_<run_id>.json`.  Existing files are never
overwritten; a numeric suffix is appended if the name already exists.

Check that the run is valid before trusting it:

- `environment.compute_capability == "7.5"` and `environment.gpu` contains `T4`;
- `environment.git_commit` matches the commit under test and `git_dirty` is
  `false`;
- `environment.nvcc` reports the same toolkit used for the build;
- `status == "completed"`;
- skipped rows have a `policy_reason`;
- for `sdpa_default`, `sdpa_selected` / `sdpa_kernel_names` show which SDPA
  backend PyTorch actually chose on SM75 (FlashAttention SDPA is generally not
  available below SM80, so efficient or math is expected).

`gpu_ms` is CUDA-event time on the default stream; `e2e_ms` additionally
includes Python dispatch, allocations and `torch.cuda.synchronize()`.  Compare
like with like.

---

## 8. Optional profile (Nsight Compute)

Nsight Compute may be unavailable in some containers.  If it is installed:

```bash
ncu --version
ncu --set full \
    --kernel-name regex:flash_attention_forward \
    --launch-count 1 \
    -o benchmarks/results/turing_d64_ncu \
    python benchmarks/benchmark_baseline.py --preset quick --warmup 1 --iters 1
```

If `ncu` is missing or permissions block profiling, record that limitation in
the results instead of guessing counters.  Do not infer measured values from
source code.

Metrics to collect for the active d=64 and d=128 kernels (Phase 2 preparation
only; none are measured yet):

- Tensor Core utilisation / pipe utilisation (`sm__pipe_tensor_cycles_active`).
- Achieved occupancy and theoretical occupancy (block size 128, 40 KB dynamic
  shared memory, register count per thread).
- Registers per thread and shared memory per block (static resource report).
- Global memory throughput and DRAM bandwidth utilisation.
- Shared memory throughput and bank-conflict counters.
- Warp execution efficiency / divergence.
- Launch overhead and grid/block geometry.
- Effective TFLOPS from the benchmark harness for cross-checking.
- d=128 specifically: whether the duplicated PV work on warps 1 and 3 appears
  as wasted tensor-pipe cycles.

---

## 9. Export the run

```bash
RUN_ID=t4_phase2_baseline
tar czf "${RUN_ID}.tar.gz" \
    benchmarks/results/baseline_${RUN_ID}.* \
    results/correctness_*_*.csv
sha256sum "${RUN_ID}.tar.gz"
```

Attach the archive (or its contents) to the Phase 2 report together with the
commit hash.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `nvcc: command not found` | Toolkit not installed or not on `PATH` | Install CUDA 12.4 toolkit; `export PATH="$CUDA_HOME/bin:$PATH"` |
| `CUDA_HOME` unset during build | Torch cannot locate `nvcc` | Export `CUDA_HOME=/usr/local/cuda-12.4` |
| `Unsupported gpu architecture 'compute_XX'` | Building for the wrong arch | This repo hardcodes `sm_75`; use a toolkit that supports SM75 (CUDA <= 12.x) |
| `undefined symbol` on import | Extension built against a different PyTorch/CUDA than the runtime | Rebuild in the active venv with `pip install -e . --no-build-isolation` |
| `torch.cuda.is_available()` is `False` | Driver/container issue | Check `nvidia-smi`; pass the GPU into the container |
| `CUDA out of memory` | Long sequences plus the naive/SDPA-math workspace | Use a smaller matrix / `--preset quick`; record the skipped workload |
| Driver/runtime mismatch | Driver too old for CUDA 12.4 | Upgrade driver to >= 525 |
| Build succeeds but tests skip | Running on CPU or extension not importable | Confirm `turing_attention_cuda` import and `torch.cuda.is_available()` |

---

## Hardware-dependent checklist

The following items are **incomplete until executed on an actual T4**.  The
repository contains the scripts and tests, but this document does not claim
they have run on SM75 hardware.

- [ ] `nvidia-smi` reports a Tesla T4 with compute capability 7.5.
- [ ] `nvcc --version` matches the PyTorch CUDA build (12.4 recommended).
- [ ] `pip install -e .` completes and `-arch=sm_75` is visible in the log.
- [ ] `cuobjdump --list-elf` shows an `sm_75` image.
- [ ] Smoke forward pass returns finite FP16 output of the right shape.
- [ ] `test_core_correctness.py` passes for d=64 and d=128.
- [ ] `test_irregular_lengths.py` passes for the boundary lengths.
- [ ] `test_gqa_mqa.py` passes and the memory-increment assertion holds.
- [ ] `test_input_validation.py` GPU cases pass with understandable errors.
- [ ] `test_repeated_calls.py` shows no growth beyond the documented limits.
- [ ] `test_cuda_integration.py` records the stream/synchronisation behaviour.
- [ ] `benchmark_baseline.py --preset standard` completes and writes CSV+JSON.
- [ ] Actual SDPA backend selection on SM75 is recorded in the results.
- [ ] Nsight Compute profile collected, or the limitation documented.
