#ifndef __WGSPMM_SCALAR_VECTOR_MUL_CUH__
#define __WGSPMM_SCALAR_VECTOR_MUL_CUH__

#include <cstdint>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "utils/basic_utils.h"

namespace scalar_vector_mul {

// =========================================================================
// Scalar-vector multiplication: d[i] = r * f[i] for all i in [0, Scale).
//
// Per batch: r is one BabyBear8 scalar, f and d are length-Scale BabyBear8
// vectors.  At the BabyBear8 (tower-field) level each "scalar multiply"
// expands into a 32x32 byte matrix-vector product (extend(r) · bytes(f[i])).
// We exploit this by feeding the kernel the same kind of 4-quarter f layout
// as sumcheck_d1_tensor_kernel_fixed_impl: per stage we load qf0..qf3 and
// run one wgmma per quarter (vs. two per pair in the sumcheck-fold version).
// Output d mirrors f's 4-quarter layout (df0..df3, each QuarScale = Scale/4).
//
// Diff vs. sumcheck_d1_tensor_kernel_fixed_impl:
//   * No (1-r) buffer / smem_ir / desc_ir / accum2 — only one MMA per
//     i-iteration with desc_r = extend(r).
//   * 4 d-chunks (smem_d0..smem_d3) instead of 2 d-halves; output is the
//     same size as input (no folding).
//   * No h-message accumulation; the kernel only writes d.
// =========================================================================

template <uint32_t Fsize, uint32_t Scale, uint32_t Blocks_pre_Batch,
          uint32_t Batches, uint32_t stages>
struct ScalarVectorMul_Config {
  static constexpr uint32_t SHAPE_M = Scale;
  static constexpr uint32_t SHAPE_N = 2 * Fsize;
  static constexpr uint32_t SHAPE_K = Fsize;

  static constexpr uint32_t BLOCK_M = 128;
  static constexpr uint32_t BLOCK_N = 2 * Fsize;
  static constexpr uint32_t BLOCK_K = Fsize;

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = 16;
  static constexpr uint32_t MMA_K = 32;

  static constexpr uint32_t kNumStages       = stages;
  static constexpr uint32_t kNumTMAMulticast = 1;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_M;
  static constexpr uint32_t kNumIterations    =
      ceil_div(SHAPE_M / Blocks_pre_Batch, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum         = MMA_M * MMA_N / 128;

  static constexpr uint32_t SMEM_QF0_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_QF1_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_QF2_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_QF3_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);

  static constexpr uint32_t SMEM_R_SIZE                 = BLOCK_N * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

  static constexpr uint32_t SMEM_D_SIZE_PER_CHUNK = BLOCK_M * (BLOCK_K / 4) * sizeof(uint32_t);
  static constexpr uint32_t SMEM_D_SIZE           = 4 * SMEM_D_SIZE_PER_CHUNK;

  static constexpr uint32_t SMEM_QF0_SIZE = kNumStages * SMEM_QF0_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_QF1_SIZE = kNumStages * SMEM_QF1_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_QF2_SIZE = kNumStages * SMEM_QF2_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_QF3_SIZE = kNumStages * SMEM_QF3_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_F_SIZE       = SMEM_QF0_SIZE + SMEM_QF1_SIZE + SMEM_QF2_SIZE + SMEM_QF3_SIZE;
  static constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE = SMEM_F_SIZE + SMEM_R_SIZE + SMEM_BARRIER_SIZE + SMEM_D_SIZE;

  static constexpr uint32_t GRID_DIM_X = Blocks_pre_Batch;
  static constexpr uint32_t GRID_DIM_Y = Batches;

  static constexpr uint32_t kNumTMAThreads     = 32;
  static constexpr uint32_t kNumComputeThreads = 256;
  static constexpr uint32_t kNumComputeWarps   = kNumComputeThreads / 32;
};

template <typename Config>
__global__ void scalar_vector_mul_tensor_kernel_impl(
    const __grid_constant__ CUtensorMap tensor_map_r,
    const __grid_constant__ CUtensorMap tensor_map_f,
    const __grid_constant__ CUtensorMap tensor_map_d) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx  = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx  = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;

  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  uint8_t*  smem_r  = reinterpret_cast<uint8_t*>(smem_buffer);
  uint32_t* smem_d0 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE);
  uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + 1 * Config::SMEM_D_SIZE_PER_CHUNK);
  uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + 2 * Config::SMEM_D_SIZE_PER_CHUNK);
  uint32_t* smem_d3 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + 3 * Config::SMEM_D_SIZE_PER_CHUNK);
  uint32_t* smem_dc[4] = {smem_d0, smem_d1, smem_d2, smem_d3};

  uint8_t* smem_qf0[Config::kNumStages];
  uint8_t* smem_qf1[Config::kNumStages];
  uint8_t* smem_qf2[Config::kNumStages];
  uint8_t* smem_qf3[Config::kNumStages];

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

  const uint32_t base_after_d = Config::SMEM_R_SIZE + Config::SMEM_D_SIZE;
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_qf0[i] = reinterpret_cast<uint8_t*>(smem_buffer + base_after_d + i * Config::SMEM_QF0_SIZE_PER_STAGE);
    smem_qf1[i] = reinterpret_cast<uint8_t*>(smem_buffer + base_after_d + i * Config::SMEM_QF1_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE);
    smem_qf2[i] = reinterpret_cast<uint8_t*>(smem_buffer + base_after_d + i * Config::SMEM_QF2_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE + Config::SMEM_QF1_SIZE);
    smem_qf3[i] = reinterpret_cast<uint8_t*>(smem_buffer + base_after_d + i * Config::SMEM_QF3_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE + Config::SMEM_QF1_SIZE + Config::SMEM_QF2_SIZE);
  }

  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_F_SIZE + Config::SMEM_D_SIZE);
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
      empty_barriers[i]->init(Config::kNumTMAMulticast *
                              Config::kNumComputeThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
    (Config::kNumTMAMulticast > 1) ? cutlass::arch::fence_barrier_init() : void();
  }
  (Config::kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

  struct DivisibleK {};
  struct NotDivisibleK {};
  auto launch_k_iterations = [](const auto& func) {
    for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter)
      func(k_iter, DivisibleK{});
  };

  uint32_t k_grid_idx = blockIdx.x;
  if (threadIdx.x >= Config::kNumComputeThreads) {
    // ----- TMA producer warp -----
    if (threadIdx.x == Config::kNumComputeThreads) {
      launch_k_iterations([&](int k_iter, auto /*type*/) {
        constexpr int kNumInnerStages = Config::kNumStages;
#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);
          auto& full_barrier = *full_barriers[s];
          int global_stage = k_iter * Config::kNumStages + s;
          int tx_size = 0;

          if (global_stage == 0) {
            tma_copy(&tensor_map_r, reinterpret_cast<uint64_t*>(&full_barrier),
                     smem_r, 0, batch_idx * Config::SHAPE_N);
            tx_size += Config::SMEM_R_SIZE;
          }

          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf0[s], 0,
                   global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
                   + 0 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf1[s], 0,
                   global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
                   + 1 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf2[s], 0,
                   global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
                   + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf3[s], 0,
                   global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
                   + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tx_size += 4 * Config::SMEM_QF0_SIZE_PER_STAGE;

          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  } else {
    // ----- Compute warp group (8 warps) -----
    uint32_t accum[Config::kNumAccum] = {};

    // Per-lane BabyBear8 reconstruction coefficients (same table as eq.h /
    // sumcheck_d1_tensor_kernel_fixed_impl).
    uint32_t b0, b1, b2, b3;
    if (lane_idx % 4 == 0) { b0 = 0xFFDDDDE; b1 = 0xFFFFFFE; b2 = 0x10000;   b3 = 0x1;       }
    if (lane_idx % 4 == 1) { b0 = 0x1;       b1 = 0xFFDDDDE; b2 = 0xFFFFFFE; b3 = 0x10000;   }
    if (lane_idx % 4 == 2) { b0 = 0x10000;   b1 = 0x1;       b2 = 0xFFDDDDE; b3 = 0xFFFFFFE; }
    if (lane_idx % 4 == 3) { b0 = 0xFFFFFFE; b1 = 0x10000;   b2 = 1;         b3 = 0xFFDDDDE; }

    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    // Bring per-stage qf pointers into a [chunk][stage] table for the
    // unrolled chunk loop below.
    uint8_t* smem_qfc[4][Config::kNumStages];
#pragma unroll
    for (int s = 0; s < Config::kNumStages; s++) {
      smem_qfc[0][s] = smem_qf0[s];
      smem_qfc[1][s] = smem_qf1[s];
      smem_qfc[2][s] = smem_qf2[s];
      smem_qfc[3][s] = smem_qf3[s];
    }

    launch_k_iterations([&](int k_iter, auto /*type*/) {
      constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        // For each of the 4 quarters: load qfc, run 4 wgmmas (one per
        // i-iteration), reconstruct BabyBear8, write into smem_dc[c].
#pragma unroll
        for (int c = 0; c < 4; c++) {
          uint32_t a00, a01, a10, a11;
          {
            int m = (warp_idx * 16) + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;
            auto load = [&](int mm, int kk) {
              auto ptr = reinterpret_cast<const uint32_t*>(smem_qfc[c][s]);
              auto offset = mm * Config::BLOCK_K + kk;
              return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
            };
            a00 = load(m + 0, k + 0);
            a01 = load(m + 8, k + 0);
            a10 = load(m + 0, k + 16);
            a11 = load(m + 8, k + 16);
          }

#pragma unroll
          for (size_t i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
            warpgroup_arrive();

            auto desc_r = make_smem_desc(smem_r + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);

            // Single MMA: accum += qfc · extend(r)_i.  No (1-r) pair.
            MMA_64x16x32_S32U8U8_RS_TN::fma(
                a00, a01, a10, a11,
                desc_r,
                accum[0], accum[1], accum[2], accum[3],
                accum[4], accum[5], accum[6], accum[7]);
            warpgroup_commit_batch();
#pragma unroll
            for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
            warpgroup_wait<0>();

            // Reconstruct one BabyBear8 element from the 8 i32 accumulators
            // (byte-pack + warp shuffle + tower-field coefficient dot product).
#pragma unroll
            for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
            exchange(accum[0], accum[2], accum[4], accum[6]);
            uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                         + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
            uint32_t rmod = Utils::mod(val);

            int m  = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
            int kk = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
            smem_dc[c][m * 8 + kk] = rmod;

#pragma unroll
            for (int j = 0; j < 8; j++) accum[j] = 0;
          }
        }

        cute::tma_store_fence();
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        if (threadIdx.x == 0) {
          int global_stage = k_iter * Config::kNumStages + s;
          // Output d mirrors f's 4-quarter layout: dfc lives at
          //   batch_idx * 4 * SHAPE_M + c * SHAPE_M + (block strip) + (stage offset)
#pragma unroll
          for (int c = 0; c < 4; c++) {
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_dc[c], 0,
                global_stage * Config::BLOCK_M
                + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
                + c * Config::SHAPE_M
                + batch_idx * 4 * Config::SHAPE_M);
          }
          cute::tma_store_arrive();
          cute::tma_store_wait<0>();
        }
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();
        empty_barrier_arrive(s);
      }
    });
  }
}

// =========================================================================
// Host wrapper (mirrors sumcheck_d1_tensor_kernel_fixed).
//
// Caller provides:
//   f_data_gpu : [Scale * Batches] BabyBear8         (input; not modified)
//   d_data_gpu : [Scale * Batches] BabyBear8         (output: r * f, same size as f)
//   r_ex_gpu   : [2*Fsize*Fsize * Batches] uint8_t  (extend(r) per batch)
// =========================================================================
template <uint32_t LOG_Scale, uint32_t Batches>
void scalar_vector_mul_tensor_kernel(BabyBear8* f_data_gpu,
                                     BabyBear8* d_data_gpu,
                                     uint8_t*   r_ex_gpu) {
  static_assert(LOG_Scale > 8, "scalar_vector_mul kernel requires LOG_Scale > 8");

  constexpr uint32_t Fsize     = sizeof(BabyBear8);
  constexpr uint32_t Scale     = 1u << LOG_Scale;
  constexpr uint32_t QuarScale = Scale / 4;
  constexpr uint32_t Blocks    = 1024;

  using Config = ScalarVectorMul_Config<Fsize, QuarScale, Blocks / Batches, Batches, 2>;

  auto tma_r_desc = make_2d_tma_desc(
      r_ex_gpu, Layout::RowMajor,
      Config::SHAPE_N * Batches, Config::SHAPE_K,
      Config::BLOCK_N, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_f_desc = make_2d_tma_desc(
      (uint8_t*)f_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 4 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  // d has the same shape as f (no folding); 4 quarters per batch.
  auto tma_d_desc = make_2d_tma_desc(
      (uint8_t*)d_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 4 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = scalar_vector_mul_tensor_kernel_impl<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

  cudaLaunchConfig_t config;
  config.gridDim          = grid_dim;
  config.blockDim         = block_dim;
  config.dynamicSmemBytes = Config::SMEM_SIZE;
  config.stream           = nullptr;

  cudaLaunchAttribute attr;
  attr.id              = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim  = {1, 1, 1};
  config.attrs         = &attr;
  config.numAttrs      = 1;

  CUDA_CALL(cudaLaunchKernelEx(&config, kernel,
                               tma_r_desc, tma_f_desc, tma_d_desc));
}

// Build extend(r) byte tables (one per batch).  Single buffer — no (1-r).
inline void build_extended_r_bytes_for_mul(const BabyBear8* r_host,
                                           uint8_t*         r_ex_host,
                                           uint32_t         batches) {
  constexpr uint32_t Fsize = sizeof(BabyBear8);
  for (uint32_t b = 0; b < batches; ++b) {
    Utils::extend(r_host[b], r_ex_host + (size_t)b * 2 * Fsize * Fsize);
  }
}

// CUDA-core reference: d[b*Scale + i] = r[b] * f[b*Scale + i].
__global__ void scalar_vector_mul_cuda_ref_kernel(
    const BabyBear8* __restrict__ f,
    BabyBear8*       __restrict__ d,
    const BabyBear8* __restrict__ r,
    uint64_t scale) {
  uint64_t idx   = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint32_t batch = blockIdx.y;
  if (idx >= scale) return;
  d[(uint64_t)batch * scale + idx] = r[batch] * f[(uint64_t)batch * scale + idx];
}

struct CompareResult {
  // -1: passed; 0: r·f mismatch at (batch, idx)
  int32_t  kind  = -1;
  uint32_t batch = 0;
  uint64_t idx   = 0;
};

// Test harness: same (f, r) through CUDA-core ref and tensor kernel; assert
// byte-identical d output.
template <uint32_t LOG_Scale, uint32_t Batches>
CompareResult compare_with_cuda(uint32_t seed_f, uint32_t seed_r) {
  static_assert(LOG_Scale > 8, "tensor kernel requires LOG_Scale > 8");
  static_assert(Batches >= 64, "tensor kernel requires Blocks_per_Batch <= 16");

  constexpr uint32_t Fsize = sizeof(BabyBear8);
  constexpr uint32_t Scale = 1u << LOG_Scale;
  constexpr uint32_t P     = 0x78000001u;

  std::vector<BabyBear8> f_host((size_t)Scale * Batches);
  {
    std::vector<BabyBear8> fb(Scale);
    for (uint32_t b = 0; b < Batches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(fb.data(), Scale, seed_f + b);
      std::memcpy(f_host.data() + (size_t)b * Scale, fb.data(),
                  sizeof(BabyBear8) * Scale);
    }
  }

  std::vector<BabyBear8> r_host(Batches);
  if (seed_r == 0) {
    for (uint32_t b = 0; b < Batches; ++b)
      r_host[b] = Utils::from_poly_coeffs((uint32_t)0);
  } else if (seed_r == 1) {
    for (uint32_t b = 0; b < Batches; ++b)
      r_host[b] = Utils::from_poly_coeffs((uint32_t)1);
  } else {
    std::mt19937 rng(seed_r);
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t lanes[8];
      for (int j = 0; j < 8; ++j) lanes[j] = rng() % P;
      r_host[b] = Utils::from_poly_coeffs(lanes);
    }
  }

  BabyBear8* f_cuda_gpu   = nullptr;
  BabyBear8* f_tensor_gpu = nullptr;
  BabyBear8* d_cuda_gpu   = nullptr;
  BabyBear8* d_tensor_gpu = nullptr;
  BabyBear8* r_gpu        = nullptr;
  uint8_t*   r_ex_gpu     = nullptr;

  CUDA_CALL(cudaMalloc(&f_cuda_gpu,   sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&f_tensor_gpu, sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&d_cuda_gpu,   sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&d_tensor_gpu, sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&r_gpu,        sizeof(BabyBear8) * Batches));
  CUDA_CALL(cudaMalloc(&r_ex_gpu,     2 * Fsize * Fsize * Batches));

  CUDA_CALL(cudaMemcpy(f_cuda_gpu,   f_host.data(),
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(f_tensor_gpu, f_host.data(),
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(r_gpu, r_host.data(),
                       sizeof(BabyBear8) * Batches,
                       cudaMemcpyHostToDevice));

  std::vector<uint8_t> r_ex_host((size_t)2 * Fsize * Fsize * Batches);
  build_extended_r_bytes_for_mul(r_host.data(), r_ex_host.data(), Batches);
  CUDA_CALL(cudaMemcpy(r_ex_gpu, r_ex_host.data(), r_ex_host.size(),
                       cudaMemcpyHostToDevice));

  // ---- CUDA-core reference -------------------------------------------------
  {
    uint32_t threads = 256;
    uint64_t blocks_x = (Scale + threads - 1) / threads;
    dim3 grid((uint32_t)blocks_x, Batches);
    dim3 block(threads);
    scalar_vector_mul_cuda_ref_kernel<<<grid, block>>>(
        f_cuda_gpu, d_cuda_gpu, r_gpu, (uint64_t)Scale);
    CUDA_CALL(cudaGetLastError());
  }

  // ---- Tensor-core kernel --------------------------------------------------
  scalar_vector_mul_tensor_kernel<LOG_Scale, Batches>(
      f_tensor_gpu, d_tensor_gpu, r_ex_gpu);
  CUDA_CALL(cudaGetLastError());

  CUDA_CALL(cudaDeviceSynchronize());

  // ---- Pull both d back and compare ---------------------------------------
  std::vector<BabyBear8> d_cuda_host  ((size_t)Scale * Batches);
  std::vector<BabyBear8> d_tensor_host((size_t)Scale * Batches);
  CUDA_CALL(cudaMemcpy(d_cuda_host.data(), d_cuda_gpu,
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(d_tensor_host.data(), d_tensor_gpu,
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyDeviceToHost));

  cudaFree(f_cuda_gpu);   cudaFree(f_tensor_gpu);
  cudaFree(d_cuda_gpu);   cudaFree(d_tensor_gpu);
  cudaFree(r_gpu);        cudaFree(r_ex_gpu);

  CompareResult out;
  for (uint32_t b = 0; b < Batches; ++b) {
    for (uint64_t i = 0; i < Scale; ++i) {
      BabyBear8 a = d_cuda_host  [(size_t)b * Scale + i];
      BabyBear8 c = d_tensor_host[(size_t)b * Scale + i];
      if (!(a == c)) {
        out.kind = 0; out.batch = b; out.idx = i; return out;
      }
    }
  }
  return out;
}

}  // namespace scalar_vector_mul

#endif  // __WGSPMM_SCALAR_VECTOR_MUL_CUH__
