#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d3_tensor_test.cuh"
#include "spmm/wgspmm/sumcheck_d3_hybrid.cuh"
#include "timer.h"
#include "field/primitives/babybear.cuh"

#include <benchmark/benchmark.h>

#include <cstdio>
#include <vector>

#include "compact_reporter.h"


// Correctness test: CUDA-core D3 vs fixed tensor-core D3 on the same (f,g,m,r).
// One round of degree-3 sumcheck; asserts byte-identical 4-point h message
// (h(0), h(1), h(2), h(3)) plus folded f, g, m (Scale/2 values per batch each).
//
// Three seed tuples are rotated across iterations to rule out accidental
// matches:
//   Iter 0 — random r (general case).
//   Iter 1 — r = 0 (only the `(1-r)·qX0` half contributes, so f_folded should
//            equal qf0 exactly; analogous for g, m).
//   Iter 2 — r = 1 (only the `r·qX2` half, so f_folded = qf2; analogous).
// Running all three rules out "both sides happen to be broken identically"
// failure modes.
static void BM_SUMCHECK_D3_TEST(benchmark::State& state) {
  constexpr uint32_t LOG_Scale = 14;
  constexpr uint32_t Batches   = 1024;
  constexpr uint32_t Seeds[][4] = {
    {0xC0FFEEu, 0xDEADBEEFu, 0xBADC0DE5u, 0xA5A5A5A5u},
    {0x1111u,   0x2222u,     0x3333u,     0u        },
    {0x4444u,   0x5555u,     0x6666u,     1u        },
  };

  // Warmup: force JIT / kernel cache / clock boost.  Use Seeds[0] for both
  // warmup iters; the timed loop rotates through all three.
  for (int w = 0; w < 2; ++w) {
    (void)sumcheck_d3_tensor_test::compare_with_cuda<LOG_Scale, Batches>(
        Seeds[0][0], Seeds[0][1], Seeds[0][2], Seeds[0][3]);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  bool ok = false;
  int iter_count = 0;
  for (auto _ : state) {
    const auto& S = Seeds[iter_count % 3];
    ++iter_count;
    GpuTimer timer;
    timer.start();
    auto r = sumcheck_d3_tensor_test::compare_with_cuda<LOG_Scale, Batches>(
        S[0], S[1], S[2], S[3]);
    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000.0f);

    if (r.kind == -1) {
      ok = true;
    } else {
      char msg[192];
      const char* where = (r.kind == 0) ? "h[0]"
                          : (r.kind == 1) ? "h[1]"
                          : (r.kind == 2) ? "h[2]"
                          : (r.kind == 3) ? "h[3]"
                          : (r.kind == 4) ? "folded-f"
                          : (r.kind == 5) ? "folded-g"
                          : "folded-m";
      std::snprintf(msg, sizeof(msg),
                    "d3 tensor-vs-cuda mismatch: %s, batch=%u, idx=%llu",
                    where, r.batch, (unsigned long long)r.idx);
      state.SkipWithError(msg);
      break;
    }
  }
  if (ok) state.SetLabel("cuda == tensor");
}

BENCHMARK(BM_SUMCHECK_D3_TEST)->UseManualTime()->Iterations(3);


// Pure-throughput benchmark for the fixed D3 tensor kernel, swept over
// LOG_Scale = 20..28.  Per-batch ms / per-batch bytes_per_second accounting
// (matches BM_SUMCHECK_D2_FIXED_PERF).
//
// Memory per launch: f+g+m read (3·Scale·Batches·Fsize) + df+dg+dm written
// (3·(Scale/2)·Batches·Fsize) = 4.5·Scale·Batches·Fsize.  For
// Scale·Batches = 2^29 (constant work) the total working set is ~72 GB on H100.
// Wrapper hardcodes Blocks = 4096, so Batches must divide 4096 (all picks
// below are powers of 2 from 2..512).
template <uint32_t LOG_Scale, uint32_t Batches>
static void run_d3_tensor_fixed_perf(benchmark::State& state) {
  constexpr uint32_t Scale = 1u << LOG_Scale;
  constexpr uint32_t Fsize = sizeof(BabyBear8);

  BabyBear8* f_gpu       = nullptr;
  BabyBear8* g_gpu       = nullptr;
  BabyBear8* m_gpu       = nullptr;
  BabyBear8* df_gpu      = nullptr;
  BabyBear8* dg_gpu      = nullptr;
  BabyBear8* dm_gpu      = nullptr;
  uint8_t*   r_ex_gpu    = nullptr;
  uint8_t*   ir_ex_gpu   = nullptr;
  uint64_t*  h_data_gpu  = nullptr;

  CUDA_CALL(cudaMalloc(&f_gpu,      sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&g_gpu,      sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&m_gpu,      sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&df_gpu,     sizeof(BabyBear8) * (uint64_t)(Scale / 2) * Batches));
  CUDA_CALL(cudaMalloc(&dg_gpu,     sizeof(BabyBear8) * (uint64_t)(Scale / 2) * Batches));
  CUDA_CALL(cudaMalloc(&dm_gpu,     sizeof(BabyBear8) * (uint64_t)(Scale / 2) * Batches));
  CUDA_CALL(cudaMalloc(&r_ex_gpu,   (size_t)2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&ir_ex_gpu,  (size_t)2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&h_data_gpu, sizeof(uint64_t) * 64 * Batches));

  CUDA_CALL(cudaMemset(f_gpu,      0, sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMemset(g_gpu,      0, sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMemset(m_gpu,      0, sizeof(BabyBear8) * (uint64_t)Scale * Batches));
  CUDA_CALL(cudaMemset(r_ex_gpu,   0, (size_t)2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMemset(ir_ex_gpu,  0, (size_t)2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMemset(h_data_gpu, 0, sizeof(uint64_t) * 64 * Batches));

  // Warmup: JIT, kernel cache, GPU clock boost.
  for (int w = 0; w < 2; ++w) {
    sumcheck_d3_tensor_test::sumcheck_d3_tensor_kernel_fixed<LOG_Scale, Batches>(
        f_gpu, g_gpu, m_gpu, df_gpu, dg_gpu, dm_gpu, r_ex_gpu, ir_ex_gpu, h_data_gpu);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  for (auto _ : state) {
    CUDA_CALL(cudaMemset(h_data_gpu, 0, sizeof(uint64_t) * 64 * Batches));
    CUDA_CALL(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    sumcheck_d3_tensor_test::sumcheck_d3_tensor_kernel_fixed<LOG_Scale, Batches>(
        f_gpu, g_gpu, m_gpu, df_gpu, dg_gpu, dm_gpu, r_ex_gpu, ir_ex_gpu, h_data_gpu);
    timer.stop();
    state.SetIterationTime((timer.elapsed_ms() / Batches) / 1000.0f);
  }

  cudaFree(f_gpu);   cudaFree(g_gpu);   cudaFree(m_gpu);
  cudaFree(df_gpu);  cudaFree(dg_gpu);  cudaFree(dm_gpu);
  cudaFree(r_ex_gpu); cudaFree(ir_ex_gpu);
  cudaFree(h_data_gpu);

  // Per-batch byte traffic: (f+g+m) read 3·Scale·Fsize + (df+dg+dm) written
  // 3·(Scale/2)·Fsize = 4.5·Scale·Fsize.  r_ex / ir_ex / h_data negligible.
  state.SetBytesProcessed(
      static_cast<int64_t>(state.iterations()) *
      9ll / 2 * (int64_t)Scale * (int64_t)Fsize);
  state.counters["log_N"] = benchmark::Counter(static_cast<double>(LOG_Scale));
}

#define DISPATCH_D3_TENSOR_PERF(LS, BS) \
  case LS: run_d3_tensor_fixed_perf<LS, BS>(state); return

static void BM_SUMCHECK_D3_FIXED_PERF(benchmark::State& state) {
  switch (static_cast<int>(state.range(0))) {
    DISPATCH_D3_TENSOR_PERF(20, 512);
    DISPATCH_D3_TENSOR_PERF(21, 256);
    DISPATCH_D3_TENSOR_PERF(22, 128);
    DISPATCH_D3_TENSOR_PERF(23,  64);
    DISPATCH_D3_TENSOR_PERF(24,  32);
    DISPATCH_D3_TENSOR_PERF(25,  16);
    DISPATCH_D3_TENSOR_PERF(26,   8);
    DISPATCH_D3_TENSOR_PERF(27,   4);
    DISPATCH_D3_TENSOR_PERF(28,   2);
    default:
      state.SkipWithError("unsupported LOG_Scale (allowed: 20..28)");
  }
}
#undef DISPATCH_D3_TENSOR_PERF

static void D3TensorPerfArgs(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 28; ++log_n) b->Args({log_n});
}

BENCHMARK(BM_SUMCHECK_D3_FIXED_PERF)
    ->Apply(D3TensorPerfArgs)
    ->UseManualTime()
    ->Iterations(5)
    ->Unit(benchmark::kMillisecond);


// Parametric D3 hybrid sumcheck across LOG_Scale.  Mirrors run_hybrid_d2_blake3
// in bench_sumcheck_d2.cu, with a third polynomial m, a 4-point h message,
// and tighter memory caps (3 polys × Outer/Tensor/GPU buffers).  We cap
// LOG_Scale_Tensor at 21 (vs. d2's 22) so the 6 Phase-B buffers
// (f/g/m × ping-pong) stay at TensorBatches·Scale_Tensor = 2^27 — matching
// BM_SpMM_SUMCHECK_D3_HYBRID_BLAKE3's working point.  No post_ms counter:
// sumcheck_d3_tensor_test doesn't expose post_region_ns_sum.
template <uint32_t LOG_Scale, uint32_t OuterBatches_ = 4>
static void run_hybrid_d3_blake3(benchmark::State& state) {
  constexpr uint32_t GPUBatches       = 1024;
  constexpr uint32_t OuterBatches     = OuterBatches_;
  constexpr uint32_t LOG_Scale_Tensor = (LOG_Scale > 21u) ? 21u : (LOG_Scale - 1u);
  constexpr uint32_t LOG_Scale_GPU    = 14u;
  // TensorBatches anchored at Scale_Tensor × TensorBatches = 2^25 (4x smaller
  // than the original 2^27 anchor).  Phase B memory drops 24 GB → 6 GB across
  // all L.  Trade: each Phase B tensor-kernel launch processes 4x less data,
  // so launch overhead is relatively larger but total grid (= Blocks=4096) is
  // unchanged.
  constexpr uint32_t TensorBatches    = 1u << (25u - LOG_Scale_Tensor);
  constexpr uint32_t Scale            = 1u << LOG_Scale;
  constexpr uint32_t BaseSeedF        = 0xC0FFEEu;
  constexpr uint32_t BaseSeedG        = 0xDEADBEEFu;
  constexpr uint32_t BaseSeedM        = 0xBADC0DE5u;

  static_assert(LOG_Scale > LOG_Scale_Tensor, "LOG_Scale must exceed LOG_Scale_Tensor");
  static_assert(LOG_Scale_Tensor > LOG_Scale_GPU, "LOG_Scale_Tensor must exceed LOG_Scale_GPU");

  if (!sumcheck_d1_blake3::blake3_self_check()) {
    state.SkipWithError("blake3 self-check failed (empty-input vector mismatch)");
    return;
  }

  using WS = sumcheck_d3_hybrid::Workspace<LOG_Scale, GPUBatches, TensorBatches,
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
    for (uint32_t b = 0; b < OuterBatches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, BaseSeedM + b);
      CUDA_CALL(cudaMemcpy(ws.m1_init + (uint64_t)b * Scale, buf.data(),
                           sizeof(BabyBear8) * Scale, cudaMemcpyHostToDevice));
    }
  }

  for (int w = 0; w < 2; ++w) {
    ws.reset_f_from_init();
    ws.zero_h_data();
    sumcheck_d3_hybrid::run(ws);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  double total_ms_sum = 0.0;
  int64_t iter_count  = 0;
  for (auto _ : state) {
    ws.reset_f_from_init();
    ws.zero_h_data();
    CUDA_CALL(cudaDeviceSynchronize());

    GpuTimer t_total;
    t_total.start();
    sumcheck_d3_hybrid::run(ws);
    t_total.stop();
    const float total_ms = t_total.elapsed_ms();

    total_ms_sum += total_ms;
    ++iter_count;
    // Per-batch time so this column lines up with BM_SUMCHECK_D3_FIXED_PERF.
    state.SetIterationTime((total_ms / GPUBatches) / 1000.0f);
  }

  ws.free();

  // Per-round traffic per batch: 4.5 · CurScale · sizeof(BabyBear8) (three
  // polynomials × 1.5 × CurScale BB8 each, matching BM_SpMM_SUMCHECK_D3_HYBRID_BLAKE3).
  constexpr uint32_t Rounds = LOG_Scale - 1;
  uint64_t fgm_traffic_per_batch = 0;
  for (uint32_t r = 0; r < Rounds; ++r) {
    const uint64_t cur_scale = (uint64_t)Scale >> r;
    fgm_traffic_per_batch += (cur_scale * 9 / 2) * sizeof(BabyBear8);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          fgm_traffic_per_batch);
  state.counters["log_N"]    = benchmark::Counter(static_cast<double>(LOG_Scale));
  state.counters["scale"]    = benchmark::Counter(static_cast<double>(Scale));
  state.counters["total_ms"] = benchmark::Counter((total_ms_sum / iter_count) / GPUBatches);
}

static void BM_SpMM_SUMCHECK_D3_HYBRID_BLAKE3_SWEEP(benchmark::State& state) {
  switch (state.range(0)) {
    case 20: run_hybrid_d3_blake3<20, 4>(state); break;
    case 21: run_hybrid_d3_blake3<21, 4>(state); break;
    case 22: run_hybrid_d3_blake3<22, 4>(state); break;
    case 23: run_hybrid_d3_blake3<23, 4>(state); break;
    case 24: run_hybrid_d3_blake3<24, 4>(state); break;
    case 25: run_hybrid_d3_blake3<25, 4>(state); break;
    default: state.SkipWithError("unsupported LOG_Scale"); break;
  }
}

static void HybridD3SweepArgs(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 25; ++log_n) b->Args({log_n});
}

BENCHMARK(BM_SpMM_SUMCHECK_D3_HYBRID_BLAKE3_SWEEP)
    ->Apply(HybridD3SweepArgs)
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
