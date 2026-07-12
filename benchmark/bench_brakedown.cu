#include <benchmark/benchmark.h>
#include <cuda_runtime.h>
#include <glog/logging.h>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/encoder_next.h"
#include "spmm/wgspmm/expander.h"
#include "spmm/wgspmm/merkle_blake3.cuh"
#include "timer.h"
#include "utils/matrix_utils.h"

using F = BabyBear8;

// Round n up to the next power of two. If n is already a power of 2, returns n.
static inline uint64_t next_pow2_u64(uint64_t n) {
  if (n <= 1) return 1;
  return 1ULL << (64 - __builtin_clzll(n - 1));
}

// -----------------------------------------------------------------------------
// Benchmark: Brakedown commit = encoder(X) → Y, then ONE BLAKE3 Merkle tree
// over the concatenation [X | Y | zero-padding] (padded up to next pow2 leaves).
// -----------------------------------------------------------------------------
static void BM_Brakedown(benchmark::State& state) {

  const int log_n = state.range(0);
  const int n = 1 << log_n;
  const int lhs_nodes = n >> 11;  // keep n / lhs_nodes = 2048
  constexpr int BATCH_SIZE = 64;
  constexpr int BLOCK_EXTEND = 1;
  constexpr int BATCH_NUM = 32;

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

  // 2. Merkle leaf counts:
  //    N_X = encoder input  (kernel addresses lhs_nodes * BATCH_NUM * BLOCK_M elements)
  //    N_Y = encoder output (M * BATCH_NUM * BLOCK_M BabyBear8 outputs)
  //    N_total = next_pow2(N_X + N_Y), padded leaves are zero.
  const size_t N_X     = static_cast<size_t>(lhs_nodes) * BATCH_NUM * Config::BLOCK_M;
  const size_t N_Y     = static_cast<size_t>(M)         * BATCH_NUM * Config::BLOCK_M;
  const size_t N_total = next_pow2_u64(N_X + N_Y);

  const size_t leaves_bytes = N_total * Config::FSIZE;
  const size_t x_bytes      = N_X     * Config::FSIZE;
  const size_t y_bytes      = N_Y     * Config::FSIZE;

  // 3. Single shared leaf buffer: [X | Y | zero-padding].
  uint8_t* merkle_leaves_gpu = nullptr;
  CUDA_CALL(cudaMalloc(&merkle_leaves_gpu, leaves_bytes));
  // Zero padding region once (X is filled below, Y is written by encoder).
  if (N_total > N_X + N_Y) {
    CUDA_CALL(cudaMemset(merkle_leaves_gpu + (N_X + N_Y) * Config::FSIZE,
                         0,
                         (N_total - N_X - N_Y) * Config::FSIZE));
  }
  uint8_t*  X_dev = merkle_leaves_gpu;
  uint32_t* Y_dev = reinterpret_cast<uint32_t*>(merkle_leaves_gpu + x_bytes);

  // 4. Fill X with valid BabyBear8 elements (each lane < P).
  uint8_t* X_host = nullptr;
  CUDA_CALL(cudaMallocHost((void**)&X_host, x_bytes));
  {
    BabyBear8* X_view = reinterpret_cast<BabyBear8*>(X_host);
    std::mt19937 rng(0xC0FFEEu);
    for (size_t i = 0; i < N_X; ++i) {
      uint32_t lanes[8];
      for (int j = 0; j < 8; ++j) lanes[j] = rng() % BabyBear::P;
      X_view[i] = Utils::from_poly_coeffs(lanes);
    }
  }
  CUDA_CALL(cudaMemcpy(X_dev, X_host, x_bytes, cudaMemcpyHostToDevice));

  // 5. Merkle scratch buffers.
  uint8_t* scratch_a = nullptr;
  uint8_t* scratch_b = nullptr;
  CUDA_CALL(cudaMalloc(&scratch_a, N_total * merkle_blake3::DIGEST_BYTES));
  CUDA_CALL(cudaMalloc(&scratch_b, (N_total / 2 + 1) * merkle_blake3::DIGEST_BYTES));

  // 6. Warm-up encoder + Merkle once.
  encoder<Config, F>(G_dev, X_dev, Y_dev);
  (void)merkle_blake3::build(
      reinterpret_cast<const BabyBear8*>(merkle_leaves_gpu),
      N_total, scratch_a, scratch_b);
  CUDA_CALL(cudaDeviceSynchronize());

  // ---- CPU reference for encoder (log_n=20 only). Merkle not checked. -------
  if (log_n == 20) {
    std::vector<BabyBear8> Y_host(N_Y);
    CUDA_CALL(cudaMemcpy(Y_host.data(),
                         merkle_leaves_gpu + x_bytes,  // Y region inside leaf buffer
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
      std::printf("cuda == tensor (encoder verified at log_n=20)\n");
    } else {
      char buf[128];
      std::snprintf(buf, sizeof(buf), "MISMATCH at (r=%d, b=%d, m=%d)",
                    mism_r, mism_b, mism_m);
      state.SkipWithError(buf);
    }
  }
  // ---------------------------------------------------------------------------

  // 7. Timing loop: encoder + Merkle (single wall-clock).
  for (auto _ : state) {
    GpuTimer timer;
    timer.start();
    encoder<Config, F>(G_dev, X_dev, Y_dev);
    (void)merkle_blake3::build(
        reinterpret_cast<const BabyBear8*>(merkle_leaves_gpu),
        N_total, scratch_a, scratch_b);
    timer.stop();
    state.SetIterationTime(timer.elapsed_ms() / 1000.0);
  }

  state.SetBytesProcessed(
      static_cast<int64_t>(state.iterations()) *
      ( nnz * 2 * Config::FSIZE * Config::FSIZE          // d_weights_ext (conv-format)
      + nnz * sizeof(int)                                // indices
      + static_cast<int64_t>(x_bytes)                    // X
      + static_cast<int64_t>(leaves_bytes)               // Merkle leaves scanned once
      ));

  CUDA_CALL(cudaFreeHost(X_host));
  CUDA_CALL(cudaFree(merkle_leaves_gpu));
  CUDA_CALL(cudaFree(scratch_a));
  CUDA_CALL(cudaFree(scratch_b));
  G_host.destroy();
  G_dev.destroy_device();
}


static void CustomArguments(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 27; ++log_n) {
    b->Args({log_n});
  }
}


BENCHMARK(BM_Brakedown)
    ->Apply(CustomArguments)
    ->ArgName("log_N")
    ->UseManualTime();
BENCHMARK_MAIN();
