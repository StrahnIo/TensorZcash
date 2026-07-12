#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d2_tensor_test.cuh"
#include "spmm/wgspmm/sumcheck_d2_hybrid.cuh"
#include "timer.h"
#include "field/primitives/babybear.cuh"

#include <benchmark/benchmark.h>

#include <cstdio>
#include <vector>

#include "compact_reporter.h"


// Correctness test: CUDA-core D2 vs fixed tensor-core D2 on the same (f, g, r).
// One round of degree-2 sumcheck; asserts byte-identical h message
// (3 BabyBear8 evaluated at X=0,1,2) and folded f, g (Scale/2 values per
// batch, each).
static void BM_SUMCHECK_D2_TEST(benchmark::State& state) {
  constexpr uint32_t LOG_Scale = 14;
  constexpr uint32_t Batches   = 1024;
  constexpr uint32_t SeedF     = 0xC0FFEEu;
  constexpr uint32_t SeedG     = 0xDEADBEEFu;
  constexpr uint32_t SeedR     = 0xA5A5A5A5u;

  for (int w = 0; w < 2; ++w) {
    (void)sumcheck_d2_tensor_test::compare_with_cuda<LOG_Scale, Batches>(
        SeedF, SeedG, SeedR);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  bool ok = false;
  for (auto _ : state) {
    GpuTimer timer;
    timer.start();
    auto r = sumcheck_d2_tensor_test::compare_with_cuda<LOG_Scale, Batches>(
        SeedF, SeedG, SeedR);
    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000.0f);

    if (r.kind == -1) {
      ok = true;
    } else {
      char msg[160];
      const char* where = (r.kind == 0) ? "h[0]"
                          : (r.kind == 1) ? "h[1]"
                          : (r.kind == 2) ? "h[2]"
                          : (r.kind == 3) ? "folded-f"
                          : "folded-g";
      std::snprintf(msg, sizeof(msg),
                    "d2 tensor-vs-cuda mismatch: %s, batch=%u, idx=%llu",
                    where, r.batch, (unsigned long long)r.idx);
      state.SkipWithError(msg);
      break;
    }
  }
  if (ok) state.SetLabel("cuda == tensor");
}

BENCHMARK(BM_SUMCHECK_D2_TEST)->UseManualTime()->Iterations(1);


// Parametric D2 hybrid sumcheck: total time + build_r_ex_only time per iter.
// LOG_Scale_Tensor clamps to 21 so the workspace constraints hold for
// LOG_Scale >= 22.
template <uint32_t LOG_Scale, uint32_t OuterBatches_ = 8>
static void run_hybrid_d2_blake3(benchmark::State& state) {
  constexpr uint32_t GPUBatches       = 1024;
  constexpr uint32_t OuterBatches     = OuterBatches_;
  constexpr uint32_t LOG_Scale_Tensor = (LOG_Scale > 22u) ? 22u : (LOG_Scale - 1u);
  constexpr uint32_t LOG_Scale_GPU    = 14u;
  // TensorBatches scaled to keep Scale_Tensor × TensorBatches = 2^28 (anchor
  // is LOG_Scale_Tensor=22 → 64).  At LOG_Scale=20 this gives TB=512, at
  // LOG_Scale=21 → TB=256, at LOG_Scale=22 → TB=128, at LOG_Scale ≥ 23 → TB=64.
  // Smaller tensor-entry scale needs more batches to saturate the kernel.
  constexpr uint32_t TensorBatches    = 1u << (28u - LOG_Scale_Tensor);
  constexpr uint32_t Scale            = 1u << LOG_Scale;
  constexpr uint32_t BaseSeedF        = 0xC0FFEEu;
  constexpr uint32_t BaseSeedG        = 0xDEADBEEFu;

  static_assert(LOG_Scale > LOG_Scale_Tensor, "LOG_Scale must exceed LOG_Scale_Tensor");
  static_assert(LOG_Scale_Tensor > LOG_Scale_GPU, "LOG_Scale_Tensor must exceed LOG_Scale_GPU");

  if (!sumcheck_d1_blake3::blake3_self_check()) {
    state.SkipWithError("blake3 self-check failed (empty-input vector mismatch)");
    return;
  }

  using WS = sumcheck_d2_hybrid::Workspace<LOG_Scale, GPUBatches, TensorBatches,
                                           OuterBatches, LOG_Scale_Tensor, LOG_Scale_GPU>;
  WS ws;
  ws.alloc();

  {
    std::vector<BabyBear8> buf(Scale);
    for (uint32_t b = 0; b < OuterBatches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, BaseSeedF + b);
      CUDA_CALL(cudaMemcpy(ws.f1_init + (uint64_t)b * Scale, buf.data(),
                           sizeof(BabyBear8) * Scale, cudaMemcpyHostToDevice));
    }
    for (uint32_t b = 0; b < OuterBatches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, BaseSeedG + b);
      CUDA_CALL(cudaMemcpy(ws.g1_init + (uint64_t)b * Scale, buf.data(),
                           sizeof(BabyBear8) * Scale, cudaMemcpyHostToDevice));
    }
  }

  for (int w = 0; w < 2; ++w) {
    ws.reset_f_from_init();
    ws.zero_h_data();
    sumcheck_d2_hybrid::run(ws);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  double total_ms_sum = 0.0;
  double post_ms_sum  = 0.0;
  int64_t iter_count  = 0;
  for (auto _ : state) {
    ws.reset_f_from_init();
    ws.zero_h_data();

    // Reset the device-global ns accumulator before the timed region.
    uint64_t zero_ns = 0;
    CUDA_CALL(cudaMemcpyToSymbol(sumcheck_d2_tensor_test::post_region_ns_sum,
                                 &zero_ns, sizeof(uint64_t)));
    CUDA_CALL(cudaDeviceSynchronize());

    GpuTimer t_total;
    t_total.start();
    sumcheck_d2_hybrid::run(ws);
    t_total.stop();
    const float total_ms = t_total.elapsed_ms();

    CUDA_CALL(cudaDeviceSynchronize());
    uint64_t post_ns = 0;
    CUDA_CALL(cudaMemcpyFromSymbol(&post_ns,
                                   sumcheck_d2_tensor_test::post_region_ns_sum,
                                   sizeof(uint64_t)));
    const double post_ms = static_cast<double>(post_ns) / 1.0e6;

    total_ms_sum += total_ms;
    post_ms_sum  += post_ms;
    ++iter_count;
    // Per-batch time so the Time column matches the per-launch byte budget.
    state.SetIterationTime((total_ms / GPUBatches) / 1000.0f);
  }

  ws.free();

  constexpr uint32_t Rounds = LOG_Scale - 1;
  uint64_t fg_traffic_per_batch = 0;
  for (uint32_t r = 0; r < Rounds; ++r) {
    const uint64_t cur_scale = (uint64_t)Scale >> r;
    fg_traffic_per_batch += cur_scale * 3 * sizeof(BabyBear8);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          fg_traffic_per_batch);
  // total_ms / post_ms reported as per-batch ms to match the Time column.
  state.counters["log_N"]     = benchmark::Counter(static_cast<double>(LOG_Scale));
  state.counters["scale"]     = benchmark::Counter(static_cast<double>(Scale));
  state.counters["total_ms"]  = benchmark::Counter((total_ms_sum / iter_count) / GPUBatches);
  state.counters["post_ms"]   = benchmark::Counter((post_ms_sum  / iter_count) / GPUBatches);
  state.counters["post_frac"] = benchmark::Counter(post_ms_sum / total_ms_sum);
}

static void BM_SpMM_SUMCHECK_D2_HYBRID_BLAKE3_SWEEP(benchmark::State& state) {
  switch (state.range(0)) {
    case 20: run_hybrid_d2_blake3<20, 8>(state); break;
    case 21: run_hybrid_d2_blake3<21, 8>(state); break;
    case 22: run_hybrid_d2_blake3<22, 8>(state); break;
    case 23: run_hybrid_d2_blake3<23, 8>(state); break;
    case 24: run_hybrid_d2_blake3<24, 8>(state); break;
    case 25: run_hybrid_d2_blake3<25, 4>(state); break;
    default: state.SkipWithError("unsupported LOG_Scale"); break;
  }
}

static void HybridD2SweepArgs(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 25; ++log_n) b->Args({log_n});
}

BENCHMARK(BM_SpMM_SUMCHECK_D2_HYBRID_BLAKE3_SWEEP)
    ->Apply(HybridD2SweepArgs)
    ->UseManualTime()
    ->Iterations(3)
    ->Unit(benchmark::kMillisecond);


int main(int argc, char** argv) {
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  CompactReporter reporter;
  benchmark::RunSpecifiedBenchmarks(&reporter);
  benchmark::Shutdown();
  return 0;
}
