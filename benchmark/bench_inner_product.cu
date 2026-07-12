#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/inner_product.cuh"
#include "timer.h"
#include "field/primitives/babybear.cuh"

#include <benchmark/benchmark.h>

#include <cstdio>

#include "compact_reporter.h"


// Correctness test for h = Σ_i f[i] · g[i] (BabyBear8 vector inner product).
// Compares CUDA-core reference against the tensor-core wgmma kernel for
// the same (f, g) and asserts byte-identical 8-lane BabyBear8 result per batch.
static void BM_INNER_PRODUCT_TEST(benchmark::State& state) {
  constexpr uint32_t LOG_Scale = 14;
  constexpr uint32_t Batches   = 1024;
  constexpr uint32_t SeedF     = 0xC0FFEEu;
  constexpr uint32_t SeedG     = 0xDEADBEEFu;

  for (int w = 0; w < 2; ++w) {
    (void)inner_product::compare_with_cuda<LOG_Scale, Batches>(SeedF, SeedG);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  bool ok = false;
  for (auto _ : state) {
    GpuTimer timer;
    timer.start();
    auto r = inner_product::compare_with_cuda<LOG_Scale, Batches>(SeedF, SeedG);
    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000.0f);

    if (r.kind == -1) {
      ok = true;
    } else {
      char msg[160];
      std::snprintf(msg, sizeof(msg),
                    "inner-product tensor-vs-cuda mismatch: batch=%u",
                    r.batch);
      state.SkipWithError(msg);
      break;
    }
  }
  if (ok) state.SetLabel("cuda == tensor");
}

BENCHMARK(BM_INNER_PRODUCT_TEST)->UseManualTime()->Iterations(1);


// Pure-throughput benchmark for the inner-product tensor kernel, swept over
// LOG_Scale = 20..28.  Same accounting as BM_SCALAR_VECTOR_MUL_FIXED_PERF:
// per-batch wall-clock in ms, bytes_per_second normalized per batch.  H100
// budget = 32 GB working set; (LOG_Scale, Batches) chosen so f + g =
// 2·Scale·Batches·Fsize ≈ 32 GB and Scale·Batches = 2^29 (constant work).
template <uint32_t LOG_Scale, uint32_t Batches>
static void run_inner_product_fixed_perf(benchmark::State& state) {
  constexpr uint32_t Scale = 1u << LOG_Scale;
  constexpr uint32_t Fsize = sizeof(BabyBear8);

  uint8_t*  f_bt_gpu   = nullptr;
  uint8_t*  g_bt_gpu   = nullptr;
  uint64_t* h_data_gpu = nullptr;

  CUDA_CALL(cudaMalloc(&f_bt_gpu,   (size_t)Scale * Batches * Fsize));
  CUDA_CALL(cudaMalloc(&g_bt_gpu,   (size_t)Scale * Batches * Fsize));
  CUDA_CALL(cudaMalloc(&h_data_gpu, sizeof(uint64_t) * 8 * Batches));

  CUDA_CALL(cudaMemset(f_bt_gpu,   0, (size_t)Scale * Batches * Fsize));
  CUDA_CALL(cudaMemset(g_bt_gpu,   0, (size_t)Scale * Batches * Fsize));
  CUDA_CALL(cudaMemset(h_data_gpu, 0, sizeof(uint64_t) * 8 * Batches));

  // Warmup: JIT, kernel cache, GPU clock boost.
  for (int w = 0; w < 2; ++w) {
    inner_product::inner_product_tensor_kernel<LOG_Scale, Batches>(
        f_bt_gpu, g_bt_gpu, h_data_gpu);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  for (auto _ : state) {
    // Re-zero h_data so accumulation starts clean each iteration; tiny
    // (8 · Batches · 8 B) so this is well below the kernel runtime.
    CUDA_CALL(cudaMemset(h_data_gpu, 0, sizeof(uint64_t) * 8 * Batches));
    CUDA_CALL(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    inner_product::inner_product_tensor_kernel<LOG_Scale, Batches>(
        f_bt_gpu, g_bt_gpu, h_data_gpu);
    timer.stop();
    state.SetIterationTime((timer.elapsed_ms() / Batches) / 1000.0f);
  }

  cudaFree(f_bt_gpu);
  cudaFree(g_bt_gpu);
  cudaFree(h_data_gpu);

  // Per-batch byte traffic: f read + g read = 2·Scale·Fsize.  h_data writes
  // are negligible (8 atomicAdds per block).
  state.SetBytesProcessed(
      static_cast<int64_t>(state.iterations()) *
      2ll * (int64_t)Scale * (int64_t)Fsize);
  state.counters["log_N"] = benchmark::Counter(static_cast<double>(LOG_Scale));
}

#define DISPATCH_INNER_PRODUCT_PERF(LS, BS) \
  case LS: run_inner_product_fixed_perf<LS, BS>(state); return

static void BM_INNER_PRODUCT_FIXED_PERF(benchmark::State& state) {
  switch (static_cast<int>(state.range(0))) {
    DISPATCH_INNER_PRODUCT_PERF(20, 512);
    DISPATCH_INNER_PRODUCT_PERF(21, 256);
    DISPATCH_INNER_PRODUCT_PERF(22, 128);
    DISPATCH_INNER_PRODUCT_PERF(23,  64);
    DISPATCH_INNER_PRODUCT_PERF(24,  32);
    DISPATCH_INNER_PRODUCT_PERF(25,  16);
    DISPATCH_INNER_PRODUCT_PERF(26,   8);
    DISPATCH_INNER_PRODUCT_PERF(27,   4);
    DISPATCH_INNER_PRODUCT_PERF(28,   2);
    default:
      state.SkipWithError("unsupported LOG_Scale (allowed: 20..28)");
  }
}
#undef DISPATCH_INNER_PRODUCT_PERF

static void InnerProductPerfArgs(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 28; ++log_n) b->Args({log_n});
}

BENCHMARK(BM_INNER_PRODUCT_FIXED_PERF)
    ->Apply(InnerProductPerfArgs)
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
