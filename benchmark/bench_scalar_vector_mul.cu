#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/scalar_vector_mul.cuh"
#include "timer.h"
#include "field/primitives/babybear.cuh"

#include <benchmark/benchmark.h>

#include <cstdio>

#include "compact_reporter.h"


// Correctness test for d[i] = r * f[i] (scalar-vector multiplication).
// Compares CUDA-core reference against the tensor-core wgmma kernel for
// the same (f, r); expects byte-identical d output.
static void BM_SCALAR_VECTOR_MUL_TEST(benchmark::State& state) {
  constexpr uint32_t LOG_Scale = 14;
  constexpr uint32_t Batches   = 1024;
  constexpr uint32_t SeedF     = 0xC0FFEEu;
  constexpr uint32_t SeedR     = 0xA5A5A5A5u;

  for (int w = 0; w < 2; ++w) {
    (void)scalar_vector_mul::compare_with_cuda<LOG_Scale, Batches>(SeedF, SeedR);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  bool ok = false;
  for (auto _ : state) {
    GpuTimer timer;
    timer.start();
    auto r = scalar_vector_mul::compare_with_cuda<LOG_Scale, Batches>(SeedF, SeedR);
    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000.0f);

    if (r.kind == -1) {
      ok = true;
    } else {
      char msg[160];
      std::snprintf(msg, sizeof(msg),
                    "scalar-vector-mul tensor-vs-cuda mismatch: batch=%u, idx=%llu",
                    r.batch, (unsigned long long)r.idx);
      state.SkipWithError(msg);
      break;
    }
  }
  if (ok) state.SetLabel("cuda == tensor");
}

BENCHMARK(BM_SCALAR_VECTOR_MUL_TEST)->UseManualTime()->Iterations(1);


// Pure-throughput benchmark for the scalar-vector multiplication tensor
// kernel, swept over LOG_Scale = 20..28.  Measures the kernel launch only
// — all buffer allocation and device initialization happen outside the
// timed region.  Inputs are zero-filled on-device (content doesn't affect
// MMA latency, only the shape, which is fixed at compile time per
// (LOG_Scale, Batches) pair).
//
// **Reported time is per-batch wall-clock in ms** (the GPU runs all
// Batches batches concurrently; we divide total launch time by Batches),
// and bytes_per_second is also normalized per-batch — both remain
// physically meaningful because per-batch bytes / per-batch time equals
// the true effective HBM bandwidth of the launch.
//
// Memory budget per launch (f + d) = 2·Scale·Batches·Fsize.  H100 has
// 80 GB; we target ~32 GB working set and pick Batches = 2^(29-LOG_Scale)
// so the working set stays constant across the sweep.  Total work
// (Scale·Batches = 2^29 BabyBear8 mults) and Blocks_per_Batch · Batches
// (= 1024 blocks total) are also constant, so wall-clock should be
// roughly the same across all rows; only per-batch time scales as
// 1/Batches.
template <uint32_t LOG_Scale, uint32_t Batches>
static void run_scalar_vector_mul_fixed_perf(benchmark::State& state) {
  constexpr uint32_t Scale = 1u << LOG_Scale;
  constexpr uint32_t Fsize = sizeof(BabyBear8);

  BabyBear8* f_gpu    = nullptr;
  BabyBear8* d_gpu    = nullptr;
  uint8_t*   r_ex_gpu = nullptr;

  CUDA_CALL(cudaMalloc(&f_gpu,    sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&d_gpu,    sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&r_ex_gpu, (size_t)2 * Fsize * Fsize * Batches));

  CUDA_CALL(cudaMemset(f_gpu,    0, sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMemset(r_ex_gpu, 0, (size_t)2 * Fsize * Fsize * Batches));

  // Warmup: JIT, kernel cache, GPU clock boost.
  for (int w = 0; w < 2; ++w) {
    scalar_vector_mul::scalar_vector_mul_tensor_kernel<LOG_Scale, Batches>(
        f_gpu, d_gpu, r_ex_gpu);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  for (auto _ : state) {
    CUDA_CALL(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    scalar_vector_mul::scalar_vector_mul_tensor_kernel<LOG_Scale, Batches>(
        f_gpu, d_gpu, r_ex_gpu);
    timer.stop();
    // Per-batch time: wall-clock ms divided by Batches, then converted to
    // seconds for SetIterationTime (Unit(kMillisecond) below renders ms).
    state.SetIterationTime((timer.elapsed_ms() / Batches) / 1000.0f);
  }

  cudaFree(f_gpu);
  cudaFree(d_gpu);
  cudaFree(r_ex_gpu);

  // Per-batch byte traffic: f read + d written = 2·Scale·Fsize.  Combined
  // with per-batch time, bytes_per_second equals the true effective HBM
  // bandwidth of the launch.
  state.SetBytesProcessed(
      static_cast<int64_t>(state.iterations()) *
      2ll * (int64_t)Scale * (int64_t)Fsize);
  state.counters["log_N"] = benchmark::Counter(static_cast<double>(LOG_Scale));
}

// (LOG_Scale → Batches) chosen so f+d = 2·Scale·Batches·Fsize ≈ 32 GB.
// H100 has 80 GB; the remaining headroom covers driver/runtime + r_ex
// (negligible at ≤ 8 KB · Batches).
#define DISPATCH_SCALAR_VECTOR_MUL_PERF(LS, BS) \
  case LS: run_scalar_vector_mul_fixed_perf<LS, BS>(state); return

static void BM_SCALAR_VECTOR_MUL_FIXED_PERF(benchmark::State& state) {
  switch (static_cast<int>(state.range(0))) {
    DISPATCH_SCALAR_VECTOR_MUL_PERF(20, 512);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(21, 256);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(22, 128);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(23,  64);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(24,  32);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(25,  16);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(26,   8);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(27,   4);
    DISPATCH_SCALAR_VECTOR_MUL_PERF(28,   2);
    default:
      state.SkipWithError("unsupported LOG_Scale (allowed: 20..28)");
  }
}
#undef DISPATCH_SCALAR_VECTOR_MUL_PERF

static void ScalarVectorMulPerfArgs(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 28; ++log_n) b->Args({log_n});
}

BENCHMARK(BM_SCALAR_VECTOR_MUL_FIXED_PERF)
    ->Apply(ScalarVectorMulPerfArgs)
    ->UseManualTime()
    ->Iterations(5)
    ->Unit(benchmark::kMillisecond);

int main(int argc, char** argv) {
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  CompactReporter reporter;
  benchmark::RunSpecifiedBenchmarks(&reporter);
  benchmark::Shutdown();
  return 0;
}
