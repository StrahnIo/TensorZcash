# Phase 0 — Baseline CUDA BLS12-381 MSM

This implements a conventional CUDA Pippenger MSM for BLS12-381 (G1) that runs
on Hopper H100 GPUs.  It serves as the performance baseline that Phase 1–3
(WGMMA Tensor-Core accelerated approaches) will be compared against.

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

This builds every `.cu` in `benchmark/` as a separate executable.

## Run Correctness Test

Quick smoke-test that verifies the GPU Pippenger MSM against a CPU naive
(scalar·point one-by-one) implementation:

```bash
./benchmark/test_msm_correctness
```

Expected: all tests PASS at sizes up to n=1024.

## Run Benchmarks

### Point operation throughput

```bash
./benchmark/bench_bls12_381_point_ops
```

Reports batch point-addition and to-affine throughput at log-scales 16, 18, 20.

### Pippenger MSM

```bash
./benchmark/bench_msm_pippenger
```

Reports full Pippenger MSM wall-clock time at log-scales 12, 14, 16, 18, 20.

### Per-stage profiler

```bash
./benchmark/profile_msm_pippenger [log_n]
```

Drills into each Pippenger stage (extract → sort → accumulate → reduce →
combine).  Default log_n = 18.

## Syncing to a Worker GPU

If you are developing on a machine without CUDA:

```bash
# On dev machine
git add -A && git commit -m "..."
git push <worker-remote> <branch>

# On worker (H100 GPU)
git clone <repo> && cd Zc && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc) test_msm_correctness bench_msm_pippenger profile_msm_pippenger
./benchmark/test_msm_correctness
./benchmark/bench_msm_pippenger
./benchmark/profile_msm_pippenger 20
```

## Project Structure (Phase 0 additions)

```
include/msm/
  config.h          — Type aliases (scalar_t, point_t, affine_t, field_t) and MSM constants
  point_ops.cuh     — GPU kernels: batch_add, batch_to_affine
  pippenger.cuh     — Pippenger MSM kernels + PippengerResources runner
  runner.cuh        — Host utilities: random data generation, CPU naive MSM, test runner
benchmark/
  bench_bls12_381_point_ops.cu  — Point operation throughput benchmarks
  bench_msm_pippenger.cu        — Pippenger MSM wall-clock benchmarks
  test_msm_correctness.cu       — GPU-vs-CPU correctness validation
  profile_msm_pippenger.cu      — Per-stage profiler
```

## Algorithm Notes

- **Window size:** 16 bits → 65536 buckets
- **Number of windows:** ceil(255/16) = 16
- **Pippenger flow per window:**
  1. `extract_window_kernel` — extract c-bit window digit from each 255-bit scalar
  2. `cub::DeviceRadixSort::SortPairs` — sort (bucket_id, point_idx) pairs
  3. `segmented_bucket_accumulate_kernel` — first thread of each bucket-run sums all its points
  4. `bucket_reduce_kernel` — running-sum: R_k = Σ j·bucket[j]
  5. `window_combine_kernel` — combine windows with weight 2^{k·c}
- **Coordinates:** Projective throughout (no inversions during accumulation)
- **Scalar representation:** Natural (non-Montgomery), as returned by `Field::rand_host()`
