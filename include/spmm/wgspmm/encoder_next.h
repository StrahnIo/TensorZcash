#pragma once

#include <cuda.h>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/fast_math.h>
#include <driver_types.h>
#include <cstdint>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>
#include <cute/numeric/numeric_types.hpp>
#include "expander.h"
#include "spmm/wgspmm/eq.h"  // exchange() helper for BabyBear8 reconstruction
#include "spmm/wgspmm/mma_utils.h"
#include "spmm/wgspmm/scheduler.h"
#include "spmm/wgspmm/tma_utils.h"
#include "spmm/wgspmm/wgmma_utils.h"
#include "utils/basic_utils.h"

// Encoder Config — names match scalar_vector_mul convention:
//   BLOCK_M : output column count per block per stage (= number of BabyBear8 outputs)
//   BLOCK_N : conv-format scalar matrix width (= 2 * FSIZE)
//   BLOCK_K : MMA K dim (= FSIZE)
template <typename F, uint32_t batch_size, uint32_t batch_num, uint32_t block_extend, uint32_t degree, uint32_t stages>
struct ExpanderConfig {
  static constexpr uint32_t FSIZE = sizeof(F);
  static constexpr uint32_t R_IN_DEG = degree;
  static constexpr uint32_t BATCH_SIZE = batch_size;
  static constexpr uint32_t BATCH_NUM = batch_num;
  static constexpr uint32_t BLOCK_EXTEND = block_extend;

  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = 1;
  // Producer streams (smem_g[s], smem_b[s]) once per non-zero in the sparse row.
  // BATCH_NUM batches handled in serial via blockIdx.y on the grid.
  static constexpr uint32_t kNumIterations = ceil_div(R_IN_DEG, stages);

  static constexpr uint32_t BLOCK_M = BATCH_SIZE;   // 64 with user's choice
  static constexpr uint32_t BLOCK_N = 2 * FSIZE;    // 64 for BabyBear8 (conv-format scalar)
  static constexpr uint32_t BLOCK_K = FSIZE;        // 32 for BabyBear8

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = 16;
  static constexpr uint32_t MMA_K = 32;
  static constexpr uint32_t kNumAccum = MMA_M * MMA_N / 128;  // = 8

  // smem_g[s]: ONE conv-format scalar = BLOCK_N * BLOCK_K bytes
  static constexpr uint32_t SMEM_G_SIZE_PER_STAGE  = BLOCK_N * BLOCK_K * sizeof(uint8_t);  // 2048
  static constexpr uint32_t SMEM_G_SIZE_DATA       = kNumStages * SMEM_G_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_G_SIZE_INDICES    = R_IN_DEG * sizeof(int);
  static constexpr uint32_t SMEM_G_SIZE            = SMEM_G_SIZE_DATA +
                                                     std::max(1024u, SMEM_G_SIZE_INDICES);

  // smem_b[s]: X[idx, b, :BLOCK_M] = BLOCK_M * BLOCK_K bytes (BLOCK_M BabyBear8 elements)
  static constexpr uint32_t SMEM_B_SIZE_PER_STAGE  = BLOCK_M * BLOCK_K * sizeof(uint8_t);  // 2048
  static constexpr uint32_t SMEM_B_SIZE            = kNumStages * SMEM_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

  // smem_d: BLOCK_M BabyBear8 outputs reconstructed as uint32 lanes
  // Mirror scalar_vector_mul's quarter layout: BLOCK_M * (BLOCK_K/4) * 4 uint32 per chunk
  static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_K * sizeof(uint32_t);  // 8192
  static constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE = SMEM_G_SIZE + SMEM_B_SIZE + SMEM_D_SIZE + SMEM_BARRIER_SIZE;

  static_assert(SMEM_SIZE <= 232448);

  static constexpr uint32_t kNumTMAThreads     = 32;
  static constexpr uint32_t kNumComputeThreads = 128;  // 1 warpgroup
  static constexpr uint32_t kNumComputeWarps   = kNumComputeThreads / 32;
};


template <typename Config>
__global__ void encoder_kernel(
    const __grid_constant__ CUtensorMap tensor_map_g_ext,
    const __grid_constant__ CUtensorMap tensor_map_g_indices,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_d,
    const __grid_constant__ uint32_t n
  ) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  const uint32_t x_grid_idx = blockIdx.x;  // output row r
  const uint32_t batch_idx  = blockIdx.y;  // batch in [0, BATCH_NUM)

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g_ext));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g_indices));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  static_assert(Config::SMEM_D_SIZE % 1024 == 0);

  // smem layout (offsets):
  //   [0, SMEM_G_SIZE_DATA)         : smem_g[kNumStages]  (conv-format scalars, one per stage)
  //   [SMEM_G_SIZE_DATA, SMEM_G_SIZE) : smem_g_indices    (resident)
  //   [SMEM_G_SIZE, +SMEM_B_SIZE)   : smem_b[kNumStages]  (X row slices)
  //   [..., +SMEM_D_SIZE)           : smem_d              (output accumulator)
  //   [..., +SMEM_BARRIER_SIZE)     : barriers
  uint8_t* smem_g[Config::kNumStages];
  uint8_t* smem_b[Config::kNumStages];
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_g[i] = smem_buffer + i * Config::SMEM_G_SIZE_PER_STAGE;
    smem_b[i] = smem_buffer + Config::SMEM_G_SIZE + i * Config::SMEM_B_SIZE_PER_STAGE;
  }
  int* smem_g_indices = reinterpret_cast<int*>(smem_buffer + Config::SMEM_G_SIZE_DATA);

  uint32_t* smem_d = reinterpret_cast<uint32_t*>(
      smem_buffer + Config::SMEM_G_SIZE + Config::SMEM_B_SIZE);

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_G_SIZE + Config::SMEM_B_SIZE + Config::SMEM_D_SIZE);
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    full_barriers[i]  = barrier + i;
    empty_barriers[i] = barrier + Config::kNumStages + i;
  }

  static_assert(Config::kNumTMAMulticast <= 32, "Too many TMA multicast");
  if (threadIdx.x == Config::kNumComputeThreads) {
#pragma unroll
    for (int i = 0; i < Config::kNumStages; i++) {
      full_barriers[i]->init(1);
      empty_barriers[i]->init(
          Config::kNumTMAMulticast * Config::kNumComputeThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
    (Config::kNumTMAMulticast > 1) ? cutlass::arch::fence_barrier_init() : void();
  }
  (Config::kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

  struct DivisibleK {};
  struct NotDivisibleK {};
  auto launch_n_iterations = [](const auto& func) {
    if constexpr (Config::R_IN_DEG % Config::kNumStages == 0) {
      for (int n_iter = 0; n_iter < Config::kNumIterations; ++n_iter)
        func(n_iter, DivisibleK{});
    } else {
      for (int n_iter = 0; n_iter < Config::kNumIterations - 1; ++n_iter)
        func(n_iter, DivisibleK{});
      func(Config::kNumIterations - 1, NotDivisibleK{});
    }
  };

  if (threadIdx.x >= Config::kNumComputeThreads) {
    // ===== TMA producer warp =====
    if (threadIdx.x == Config::kNumComputeThreads) {
      // One-time TMA fetch for sparse-row indices (resident throughout block).
      __shared__ uint64_t full_barrier_a;
      Barrier* full_barrier_ap = reinterpret_cast<Barrier*>(&full_barrier_a);
      full_barrier_ap->init(1);
      tma_copy(
          &tensor_map_g_indices, reinterpret_cast<uint64_t*>(full_barrier_ap),
          smem_g_indices, 0, x_grid_idx);
      full_barrier_ap->arrive_and_expect_tx(Config::SMEM_G_SIZE_INDICES);
      full_barrier_ap->wait(0);

      // Pipeline over the R_IN_DEG sparse non-zeros for THIS (row, batch).
      launch_n_iterations([&](int n_iter, auto type) {
        constexpr bool kHasDivisibleStages =
            std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages =
            kHasDivisibleStages ? Config::kNumStages
                                : (Config::R_IN_DEG % Config::kNumStages);
        static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((n_iter + 1) & 1);
          auto& full_barrier = *full_barriers[s];

          uint32_t tx_bytes = 0;
          uint32_t i_outer  = n_iter * Config::kNumStages + s;  // 0..R_IN_DEG-1
          int      idx      = smem_g_indices[i_outer];

          // Always TMA-load smem_g[s] (the conv-extended weight for edge i_outer):
          // even for padding edges (idx == -1) the weight is zero so MMA picks
          // up correct partial product; this also keeps the pipeline regular.
          uint32_t edge_id = x_grid_idx * Config::R_IN_DEG + i_outer;
          tma_copy(&tensor_map_g_ext, reinterpret_cast<uint64_t*>(&full_barrier),
                   smem_g[s], 0, edge_id * Config::BLOCK_N);
          tx_bytes += Config::SMEM_G_SIZE_PER_STAGE;

          if (idx != -1) {
            // X is viewed as (n*BATCH_NUM*BLOCK_M) rows of BLOCK_K bytes; one
            // tile = BLOCK_M consecutive rows. Coord = (idx + batch * n) * BLOCK_M.
            tma_copy(&tensor_map_b, reinterpret_cast<uint64_t*>(&full_barrier),
                     smem_b[s], 0,
                     (static_cast<uint32_t>(idx) + batch_idx * n) *
                         Config::BLOCK_M);
            tx_bytes += Config::SMEM_B_SIZE_PER_STAGE;
          }
          full_barrier.arrive_and_expect_tx(tx_bytes);
        }
      });
    }
  } else {
    // ===== Compute warpgroup (Phase 7b: 4 i_strips per stage + reduce, no
    //       cross-stage accumulation yet) =====
    // Lane-mapping mirrors scalar_vector_mul.cuh:245-256, 286-288.
    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    // BabyBear8 reconstruction coefficients per lane group
    // (cf. scalar_vector_mul.cuh:206-209).
    uint32_t b0, b1, b2, b3;
    if (lane_idx % 4 == 0) { b0 = 0xFFDDDDE; b1 = 0xFFFFFFE; b2 = 0x10000;   b3 = 0x1;       }
    if (lane_idx % 4 == 1) { b0 = 0x1;       b1 = 0xFFDDDDE; b2 = 0xFFFFFFE; b3 = 0x10000;   }
    if (lane_idx % 4 == 2) { b0 = 0x10000;   b1 = 0x1;       b2 = 0xFFDDDDE; b3 = 0xFFFFFFE; }
    if (lane_idx % 4 == 3) { b0 = 0xFFFFFFE; b1 = 0x10000;   b2 = 1;         b3 = 0xFFDDDDE; }

    // Cross-stage accumulator: one BabyBear running sum per i_strip per lane.
    // After R_IN_DEG iterations these hold Σ_i g[i] · X[idx[i]] (coeff-wise).
    constexpr uint32_t P = 0x78000001;  // BabyBear modulus
    uint32_t running_sum[4] = {0, 0, 0, 0};

    launch_n_iterations([&](int n_iter, auto type) {
      constexpr bool kHasDivisibleStages =
          std::is_same_v<decltype(type), DivisibleK>;
      constexpr int kNumInnerStages =
          kHasDivisibleStages ? Config::kNumStages
                              : (Config::R_IN_DEG % Config::kNumStages);
      static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(n_iter & 1);

        // Load A operand (RS) from smem_b[s] once per stage.
        int m = (warp_idx * 16) + (lane_idx >> 2);
        int k = (lane_idx % 4) * 4;
        auto load_a = [&](int mm, int kk) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_b[s]);
          auto offset = mm * Config::BLOCK_K + kk;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
              ptr, offset / 4);
        };
        uint32_t a00 = load_a(m + 0, k + 0);
        uint32_t a01 = load_a(m + 8, k + 0);
        uint32_t a10 = load_a(m + 0, k + 16);
        uint32_t a11 = load_a(m + 8, k + 16);

        // 4 i_strips through smem_g[s] (BLOCK_N=64 cols = 4 × MMA_N=16).
        // Each strip yields one (kk-position) coefficient of one BabyBear8.
#pragma unroll
        for (int i = 0; i < 4; i++) {
          uint32_t accum[Config::kNumAccum] = {0};
#pragma unroll
          for (int j = 0; j < Config::kNumAccum; j++)
            warpgroup_fence_operand(accum[j]);
          warpgroup_arrive();

          auto desc_g = make_smem_desc(
              smem_g[s] + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              a00, a01, a10, a11, desc_g,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < Config::kNumAccum; j++)
            warpgroup_fence_operand(accum[j]);
          warpgroup_wait<0>();

          // Byte-shift consolidate + lane shuffle + b0..b3 dot → one
          // BabyBear coefficient mod P per lane.
#pragma unroll
          for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);
          uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                       + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
          uint32_t rmod = Utils::mod(val);

          // Phase 7c: accumulate into per-i_strip BabyBear running sum.
          uint32_t sum = running_sum[i] + rmod;
          if (sum >= P) sum -= P;
          running_sum[i] = sum;
        }

        empty_barrier_arrive(s);
      }
    });

    // Flush running_sum[0..3] to smem_d at (m_out, kk_out) positions.
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int m_out  = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
      int kk_out = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
      smem_d[m_out * 8 + kk_out] = running_sum[i];
    }

    cute::tma_store_fence();
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // TMA store smem_d → Y_dev[r=x_grid_idx, batch_idx, :BLOCK_M].
    if (threadIdx.x == 0) {
      cute::SM90_TMA_STORE_2D::copy(
          &tensor_map_d, reinterpret_cast<uint8_t*>(smem_d), 0,
          (x_grid_idx * Config::BATCH_NUM + batch_idx) * Config::BLOCK_M);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();
  }
}

template <typename Config, typename F>
void encoder(const BipartiteExpander<F>& G_dev, uint8_t* dense2_gpu, uint32_t* output_gpu) {
  const uint32_t m = G_dev.num_right();
  const uint32_t k = G_dev.max_rhs_degree();
  const uint32_t n = G_dev.num_left();
  const uint32_t nnz = static_cast<uint32_t>(G_dev.nnz());

  // Conv-format extended weights:
  //   gmem layout : (nnz * BLOCK_N) rows × BLOCK_K cols (uint8, row-major)
  //   tma tile    : BLOCK_N rows × BLOCK_K cols = ONE Utils::extend output (2048 B)
  // Coord (0, edge_id * BLOCK_N) picks the conv matrix for edge edge_id.
  auto tma_g_ext_desc = make_2d_tma_desc(
      G_dev.d_weights_ext, Layout::RowMajor,
      nnz * Config::BLOCK_N, Config::BLOCK_K,
      Config::BLOCK_N,      Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  // Indices: m rows × k cols int, tile = 1 × R_IN_DEG (full row of indices)
  auto tma_g_indices_desc = make_2d_tma_desc(
      G_dev.d_indices, Layout::RowMajor, m, k, 1, Config::R_IN_DEG,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  // X (dense2_gpu) layout — mirrors scalar_vector_mul's f layout:
  //   gmem : (n * BATCH_NUM * BLOCK_M) rows × BLOCK_K cols (uint8, row-major).
  //          Each "row" = one BabyBear8 element (FSIZE=BLOCK_K bytes).
  //   tile : BLOCK_M rows × BLOCK_K cols (one X row's slice for one batch).
  // Coord (0, (idx + batch * n) * BLOCK_M) picks BLOCK_M consecutive elements.
  auto tma_b_desc = make_2d_tma_desc(
      dense2_gpu, Layout::RowMajor,
      n * Config::BATCH_NUM * Config::BLOCK_M, Config::BLOCK_K,
      Config::BLOCK_M,                          Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  // Output Y layout:
  //   gmem : (M * BATCH_NUM * BLOCK_M) rows × FSIZE cols (uint8, row-major)
  //          Each row = one BabyBear8 element.
  //   tile : BLOCK_M rows × FSIZE cols (one (row, batch) result block).
  // Coord (0, (r * BATCH_NUM + b) * BLOCK_M) targets output[r, b, :BLOCK_M].
  auto tma_d_desc = make_2d_tma_desc(
      reinterpret_cast<uint8_t*>(output_gpu), Layout::RowMajor,
      m * Config::BATCH_NUM * Config::BLOCK_M, Config::FSIZE,
      Config::BLOCK_M,                          Config::FSIZE,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(m, Config::BATCH_NUM);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = encoder_kernel<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

  printf("m: %u\n", m);
  printf("share: %u\n", Config::SMEM_SIZE);

  cudaLaunchConfig_t config;
  config.gridDim         = grid_dim;
  config.blockDim        = block_dim;
  config.dynamicSmemBytes = Config::SMEM_SIZE;
  config.stream          = nullptr;

  cudaLaunchAttribute attr;
  attr.id             = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {Config::kNumTMAMulticast, 1, 1};
  config.attrs        = &attr;
  config.numAttrs     = 1;

  CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_g_ext_desc, tma_g_indices_desc,
                               tma_b_desc, tma_d_desc, n));
  CUDA_CALL(cudaDeviceSynchronize());
}