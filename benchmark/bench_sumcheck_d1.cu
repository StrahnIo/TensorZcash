#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_tensor_test.cuh"
#include "timer.h"
#include "field/primitives/babybear.cuh"

#include <benchmark/benchmark.h>

#include <cstdio>


// Correctness test: CUDA-core D1 vs fixed tensor-core D1 on the same (f, r).
// One round of degree-1 sumcheck; asserts byte-identical h message
// (2 BabyBear8 evaluated at X=0,1) and folded f (Scale/2 values per batch).
static void BM_SUMCHECK_D1_TEST(benchmark::State& state) {
  constexpr uint32_t LOG_Scale = 14;
  constexpr uint32_t Batches   = 1024;
  constexpr uint32_t SeedF     = 0xC0FFEEu;
  constexpr uint32_t SeedR     = 0xA5A5A5A5u;  // random BabyBear8 r

  // Warmup: force JIT / kernel cache / clock boost.
  for (int w = 0; w < 2; ++w) {
    (void)sumcheck_d1_tensor_test::compare_with_cuda<LOG_Scale, Batches>(SeedF, SeedR);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  bool ok = false;
  for (auto _ : state) {
    GpuTimer timer;
    timer.start();
    auto r = sumcheck_d1_tensor_test::compare_with_cuda<LOG_Scale, Batches>(SeedF, SeedR);
    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000.0f);

    if (r.kind == -1) {
      ok = true;
    } else {
      char msg[160];
      const char* where = (r.kind == 0) ? "h[0]"
                          : (r.kind == 1) ? "h[1]"
                          : "folded-f";
      std::snprintf(msg, sizeof(msg),
                    "tensor-vs-cuda mismatch: %s, batch=%u, idx=%llu",
                    where, r.batch, (unsigned long long)r.idx);
      state.SkipWithError(msg);
      break;
    }
  }
  if (ok) state.SetLabel("cuda == tensor");
}

BENCHMARK(BM_SUMCHECK_D1_TEST)->UseManualTime()->Iterations(1);

BENCHMARK_MAIN();
