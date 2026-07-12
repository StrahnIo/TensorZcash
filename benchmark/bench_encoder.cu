#include <benchmark/benchmark.h>
#include <cuda_runtime.h>
#include <glog/logging.h>
#include <cstdio>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/encoder_next.h"
#include "spmm/wgspmm/expander.h"
#include "timer.h"
#include "utils/matrix_utils.h"

using F = BabyBear8;


// -----------------------------------------------------------------------------
// Benchmark: encoder on BipartiteExpander – variable lhs_nodes **and** batch BATCH
// -----------------------------------------------------------------------------
static void BM_Encoder(benchmark::State& state) {

  const int log_n = state.range(0);
  const int n = 1 << log_n;
  const int lhs_nodes = n >> 11;  // keep n / lhs_nodes = 2048
  constexpr int BATCH_SIZE = 64;   // = BLOCK_M (= MMA_M, 1 warpgroup coverage)
  constexpr int BLOCK_EXTEND = 1;
  constexpr int BATCH_NUM = 32;    // = (n / lhs_nodes) / BATCH_SIZE = 2048/64

  const double alpha = 0.238;
  const int c = 10;
  const int pad = 64;
  const int seed = 55;

  const int M = static_cast<int>(alpha * lhs_nodes);
  using Config = ExpanderConfig<F, BATCH_SIZE, BATCH_NUM, BLOCK_EXTEND, pad, 2>;

  // 1. Expander graph
  auto G_host = BipartiteExpander<F>::generate_host_graph(lhs_nodes, M, c, pad, seed);
  auto G_dev  = G_host.to_device();
  const int64_t nnz = G_host.nnz();

  // 2. X buffer filled with valid BabyBear8 elements (each lane < P).
  // X gmem is addressed by the kernel as (lhs_nodes * BATCH_NUM * BLOCK_M) rows
  // of BLOCK_K bytes — not n_bench, which is just the bench-side length param.
  const size_t x_bytes  = static_cast<size_t>(lhs_nodes) * BATCH_NUM *
                          Config::BLOCK_M * Config::BLOCK_K;
  const size_t num_x_el = static_cast<size_t>(lhs_nodes) * BATCH_NUM * Config::BLOCK_M;
  uint8_t* X_host = nullptr;
  CUDA_CALL(cudaMallocHost((void**)&X_host, x_bytes));
  {
    BabyBear8* X_view = reinterpret_cast<BabyBear8*>(X_host);
    std::mt19937 rng(0xC0FFEEu);
    for (size_t i = 0; i < num_x_el; ++i) {
      uint32_t lanes[8];
      for (int j = 0; j < 8; ++j) lanes[j] = rng() % BabyBear::P;
      X_view[i] = Utils::from_poly_coeffs(lanes);
    }
  }
  uint8_t* X_dev = nullptr;
  CUDA_CALL(cudaMalloc(&X_dev, x_bytes));
  CUDA_CALL(cudaMemcpy(X_dev, X_host, x_bytes, cudaMemcpyHostToDevice));

  // 3. Y buffer: (M * BATCH_NUM) rows × (BLOCK_M * FSIZE) cols
  const size_t y_bytes = static_cast<size_t>(M) * BATCH_NUM *
                         Config::BLOCK_M * Config::FSIZE;
  uint32_t* Y_dev = nullptr;
  CUDA_CALL(cudaMalloc(&Y_dev, y_bytes));

  encoder<Config, F>(G_dev, X_dev, Y_dev);
  CUDA_CALL(cudaDeviceSynchronize());

  // ---- CPU reference + cuda == tensor check (log_n=20 only) -----------------
  if (log_n == 20) {
    std::vector<BabyBear8> Y_host(static_cast<size_t>(M) * BATCH_NUM * Config::BLOCK_M);
    CUDA_CALL(cudaMemcpy(Y_host.data(),
                         reinterpret_cast<uint8_t*>(Y_dev),
                         y_bytes, cudaMemcpyDeviceToHost));
    const BabyBear8* X_view = reinterpret_cast<const BabyBear8*>(X_host);
    bool ok = true;
    int mism_r = -1, mism_b = -1, mism_m = -1;
    for (int r = 0; r < M && ok; ++r) {
      for (int b = 0; b < BATCH_NUM && ok; ++b) {
        for (int m = 0; m < (int)Config::BLOCK_M && ok; ++m) {
          BabyBear8 acc{};
          for (int i = 0; i < pad; ++i) {
            int idx = G_host.d_indices[r * pad + i];
            if (idx < 0) continue;
            BabyBear8 g = G_host.d_weights[r * pad + i];
            size_t x_off = ((size_t)idx + (size_t)b * lhs_nodes) * Config::BLOCK_M + m;
            BabyBear8 x = X_view[x_off];
            acc = acc + g * x;
          }
          size_t y_off = ((size_t)r * BATCH_NUM + b) * Config::BLOCK_M + m;
          if (!(Y_host[y_off] == acc)) {
            ok = false; mism_r = r; mism_b = b; mism_m = m;
          }
        }
      }
    }
    if (ok) {
      state.SetLabel("cuda == tensor");
      std::printf("cuda == tensor\n");
    } else {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "MISMATCH at (r=%d, b=%d, m=%d)",
                    mism_r, mism_b, mism_m);
      state.SkipWithError(buf);
    }
  }
  // ---------------------------------------------------------------------------

  for (auto _ : state) {
    GpuTimer timer;
    timer.start();
    encoder<Config, F>(G_dev, X_dev, Y_dev);
    timer.stop();
    state.SetIterationTime((timer.elapsed_ms()) / 1000.0);
  }

  state.SetBytesProcessed(
      static_cast<int64_t>(state.iterations()) *
      ( nnz * 2 * Config::FSIZE * Config::FSIZE      // d_weights_ext (conv-format)
      + nnz * sizeof(int)                            // indices
      + static_cast<int64_t>(x_bytes)                // X full buffer
      ));

  CUDA_CALL(cudaFreeHost(X_host));
  CUDA_CALL(cudaFree(X_dev));
  CUDA_CALL(cudaFree(Y_dev));
  G_host.destroy();
  G_dev.destroy_device();
}


static void CustomArguments(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 27; ++log_n) {
    b->Args({log_n});
  }
}


BENCHMARK(BM_Encoder)
    ->Apply(CustomArguments)
    ->ArgName("log_N")
    ->UseManualTime();
BENCHMARK_MAIN();