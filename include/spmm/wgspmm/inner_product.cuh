#ifndef __WGSPMM_INNER_PRODUCT_CUH__
#define __WGSPMM_INNER_PRODUCT_CUH__

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "utils/basic_utils.h"

namespace inner_product {

// =========================================================================
// BabyBear8 vector inner product:  h[batch] = Σ_i f[batch][i] · g[batch][i]
// for i ∈ [0, Scale) per batch.  Output is one BabyBear8 per batch.
//
// Hardware mapping: this is the "outer-MMA + tower-field reduce" half of
// the D2 sumcheck kernel, peeled off as a standalone kernel.  Inputs f, g
// are PRE-BYTE-TRANSPOSED on the host into 32-element chunks (each chunk
// is a 32×32 byte tile: row = byte position within BabyBear8, col =
// element index in chunk), so the kernel does no in-kernel transpose.
//
// Per stage we load 64 BB8 elements of g and 64 of f (= 2 chunks each, =
// 2048 bytes each) and issue two MMA_64x32x32_S32U8U8_SS_TN ops sharing
// A=g.  Useful output rows of each MMA cover one chunk:
//     MMA1 (B = f_chunkA): C[ 0..31, 0..31] = byte-correlation summed
//                          over 32 element pairs (g_chunkA, f_chunkA).
//     MMA2 (B = f_chunkB): C[32..63, 0..31] = (g_chunkB, f_chunkB).
// Both MMAs accumulate into thread-local C registers that PERSIST across
// all stages (wgmma's "scale-D=1" mode).  After the entire k-iter / stage
// loop, we scatter wg0's C registers to smem and run the same 7-term
// anti-diagonal byte-convolution + tower-field NR LUT as D2 to combine
// the byte cross-correlations into a true BabyBear8 inner product;
// 128 threads handle the 2 sub-products × 64 (g_lane, f_lane) pair grid.
// Both sub-products atomic-add into the SAME 8 BB8 output lanes (one
// inner product result per block), and the block atomic-adds into
// h_data[batch * 8 + 0..7] (uint64_t to avoid pre-mod overflow).
// =========================================================================

template <uint32_t Fsize, uint32_t Scale, uint32_t Blocks_per_Batch,
          uint32_t Batches, uint32_t stages>
struct InnerProduct_Config {
  // SHAPE_M = total flat byte-rows per batch in the byte-transposed input.
  // Each batch's data is (Scale/32) chunks × 32 byte-pos rows × 32 cols.
  static constexpr uint32_t SHAPE_M = Scale;
  static constexpr uint32_t SHAPE_K = Fsize;     // 32

  static constexpr uint32_t BLOCK_M = 64;        // 2 chunks per stage tile
  static constexpr uint32_t BLOCK_K = Fsize;     // 32

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = 32;
  static constexpr uint32_t MMA_K = 32;

  static constexpr uint32_t kNumStages       = stages;
  static constexpr uint32_t kNumTMAMulticast = 1;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_M;
  static constexpr uint32_t kNumIterations    =
      ceil_div(SHAPE_M / Blocks_per_Batch, kFullKOfAllStages);
  // wgmma m64n32k32: 64*32 / 128 = 16 i32 accumulators per thread.
  static constexpr uint32_t kNumAccum         = MMA_M * MMA_N / 128;

  static constexpr uint32_t SMEM_G_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);  // 2048
  static constexpr uint32_t SMEM_F_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);  // 2048
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

  static constexpr uint32_t SMEM_G_SIZE       = kNumStages * SMEM_G_PER_STAGE;
  static constexpr uint32_t SMEM_F_SIZE       = kNumStages * SMEM_F_PER_STAGE;
  static constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  // Reduction smem (used after the stage loop):
  //   smem_d  : 2 sub-products × 64×32 i32 = 16 KB scratch for scatter
  //   smem_dh : 8 uint64 = 64 B per-block BB8 output accumulator
  static constexpr uint32_t SMEM_D_SIZE  = 2 * MMA_M * MMA_N * sizeof(uint32_t);
  static constexpr uint32_t SMEM_DH_SIZE = 8 * sizeof(uint64_t);

  static constexpr uint32_t SMEM_SIZE =
      SMEM_G_SIZE + SMEM_F_SIZE + SMEM_BARRIER_SIZE + SMEM_D_SIZE + SMEM_DH_SIZE;

  static constexpr uint32_t GRID_DIM_X = Blocks_per_Batch;
  static constexpr uint32_t GRID_DIM_Y = Batches;

  static constexpr uint32_t kNumTMAThreads     = 32;
  static constexpr uint32_t kNumComputeThreads = 256;
  static constexpr uint32_t kNumComputeWarps   = kNumComputeThreads / 32;
};

template <typename Config>
__global__ void inner_product_tensor_kernel_impl(
    const __grid_constant__ CUtensorMap tensor_map_f,
    const __grid_constant__ CUtensorMap tensor_map_g,
    uint64_t* h_data) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx  = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx  = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;

  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  uint8_t* smem_g[Config::kNumStages];
  uint8_t* smem_f[Config::kNumStages];

#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_g[i] = smem_buffer + i * Config::SMEM_G_PER_STAGE;
    smem_f[i] = smem_buffer + Config::SMEM_G_SIZE + i * Config::SMEM_F_PER_STAGE;
  }

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_G_SIZE + Config::SMEM_F_SIZE);
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    full_barriers[i]  = barrier + i;
    empty_barriers[i] = barrier + Config::kNumStages + i;
  }

  uint32_t* smem_d  = reinterpret_cast<uint32_t*>(
      smem_buffer + Config::SMEM_G_SIZE + Config::SMEM_F_SIZE + Config::SMEM_BARRIER_SIZE);
  uint64_t* smem_dh = reinterpret_cast<uint64_t*>(
      smem_buffer + Config::SMEM_G_SIZE + Config::SMEM_F_SIZE + Config::SMEM_BARRIER_SIZE
      + Config::SMEM_D_SIZE);

  static_assert(Config::kNumTMAMulticast <= 32, "Too many TMA multicast");
  if (threadIdx.x == Config::kNumComputeThreads) {
#pragma unroll
    for (int i = 0; i < Config::kNumStages; i++) {
      full_barriers[i]->init(1);
      empty_barriers[i]->init(Config::kNumComputeThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
  }
  __syncthreads();

  uint32_t k_grid_idx = blockIdx.x;

  if (threadIdx.x >= Config::kNumComputeThreads) {
    // ---- TMA producer warp ----
    if (threadIdx.x == Config::kNumComputeThreads) {
      for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter) {
#pragma unroll
        for (uint32_t s = 0; s < Config::kNumStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);
          auto& full_barrier = *full_barriers[s];
          int global_stage = k_iter * Config::kNumStages + s;

          // Each TMA load fetches 64 byte-rows (= 2 chunks of 32 elements
          // each) × 32 cols = 2048 bytes from the byte-transposed buffer.
          int row_offset = global_stage * Config::BLOCK_M
                         + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
                         + batch_idx * Config::SHAPE_M;

          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier),
                   smem_f[s], 0, row_offset);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier),
                   smem_g[s], 0, row_offset);

          int tx_size = Config::SMEM_F_PER_STAGE + Config::SMEM_G_PER_STAGE;
          full_barrier.arrive_and_expect_tx(tx_size);
        }
      }
    }
  } else {
    // ---- Compute warps (8 warps = 2 warpgroups) ----
    // Persistent thread-local accumulators (wgmma "scale-D = 1" → these
    // accumulate byte cross-correlations across every stage).
    //   accum1 = MMA(g, f_chunkA) — useful rows 0..31 → sub-product 0
    //   accum2 = MMA(g, f_chunkB) — useful rows 32..63 → sub-product 1
    uint32_t accum1[Config::kNumAccum] = {};
    uint32_t accum2[Config::kNumAccum] = {};

    auto empty_barrier_arrive = [&](int s) {
      lane_idx == 0 ? empty_barriers[s]->arrive() : void();
    };

    for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter) {
#pragma unroll
      for (int s = 0; s < Config::kNumStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        // SS-TN MMA descriptors (same swizzle params as D2 outer MMA).
        auto desc_A  = make_smem_desc(smem_g[s],          3, 0, 256);
        auto desc_B0 = make_smem_desc(smem_f[s],          3, 0, 256);
        auto desc_B1 = make_smem_desc(smem_f[s] + 1024,   3, 0, 256);

#pragma unroll
        for (int j = 0; j < Config::kNumAccum; j++) warpgroup_fence_operand(accum1[j]);
#pragma unroll
        for (int j = 0; j < Config::kNumAccum; j++) warpgroup_fence_operand(accum2[j]);
        warpgroup_arrive();

        MMA_64x32x32_S32U8U8_SS_TN::fma(
            desc_A, desc_B0,
            accum1[ 0], accum1[ 1], accum1[ 2], accum1[ 3],
            accum1[ 4], accum1[ 5], accum1[ 6], accum1[ 7],
            accum1[ 8], accum1[ 9], accum1[10], accum1[11],
            accum1[12], accum1[13], accum1[14], accum1[15]);
        MMA_64x32x32_S32U8U8_SS_TN::fma(
            desc_A, desc_B1,
            accum2[ 0], accum2[ 1], accum2[ 2], accum2[ 3],
            accum2[ 4], accum2[ 5], accum2[ 6], accum2[ 7],
            accum2[ 8], accum2[ 9], accum2[10], accum2[11],
            accum2[12], accum2[13], accum2[14], accum2[15]);

        warpgroup_commit_batch();
#pragma unroll
        for (int j = 0; j < Config::kNumAccum; j++) warpgroup_fence_operand(accum1[j]);
#pragma unroll
        for (int j = 0; j < Config::kNumAccum; j++) warpgroup_fence_operand(accum2[j]);
        warpgroup_wait<0>();

        empty_barrier_arrive(s);
      }
    }

    // ---- Scatter wg0's accumulators to smem_d (16 KB scratch) ----
    if ((warp_idx >> 2) == 0) {
      int row_base = warp_idx * 16 + (lane_idx >> 2);
      int col_base = (lane_idx & 3) * 2;

      auto scatter_one = [&](uint32_t* D, const uint32_t fg[16]) {
        D[(row_base    ) * 32 + col_base +  0] = fg[ 0];
        D[(row_base    ) * 32 + col_base +  1] = fg[ 1];
        D[(row_base + 8) * 32 + col_base +  0] = fg[ 2];
        D[(row_base + 8) * 32 + col_base +  1] = fg[ 3];
        D[(row_base    ) * 32 + col_base +  8] = fg[ 4];
        D[(row_base    ) * 32 + col_base +  9] = fg[ 5];
        D[(row_base + 8) * 32 + col_base +  8] = fg[ 6];
        D[(row_base + 8) * 32 + col_base +  9] = fg[ 7];
        D[(row_base    ) * 32 + col_base + 16] = fg[ 8];
        D[(row_base    ) * 32 + col_base + 17] = fg[ 9];
        D[(row_base + 8) * 32 + col_base + 16] = fg[10];
        D[(row_base + 8) * 32 + col_base + 17] = fg[11];
        D[(row_base    ) * 32 + col_base + 24] = fg[12];
        D[(row_base    ) * 32 + col_base + 25] = fg[13];
        D[(row_base + 8) * 32 + col_base + 24] = fg[14];
        D[(row_base + 8) * 32 + col_base + 25] = fg[15];
      };
      scatter_one(smem_d + 0,    accum1);
      scatter_one(smem_d + 2048, accum2);
    }
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // Init smem_dh accumulator (8 BB8 lanes).
    if (threadIdx.x < 8) smem_dh[threadIdx.x] = 0ull;
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // ---- BB8 tower-field reduction (mirrors D2's nr_slot/nr_weight LUT) ----
    static constexpr uint32_t nr_slot[64] = {
      0, 1, 2, 3, 4, 5, 6, 7,
      1, 0, 3, 2, 5, 4, 7, 6,
      2, 3, 1, 0, 6, 7, 5, 4,
      3, 2, 0, 1, 7, 6, 4, 5,
      4, 5, 6, 7, 2, 3, 1, 0,
      5, 4, 7, 6, 3, 2, 0, 1,
      6, 7, 5, 4, 1, 0, 3, 2,
      7, 6, 4, 5, 0, 1, 2, 3,
    };
    static constexpr uint32_t nr_weight[64] = {
      1,  1,  1,  1,  1,  1,  1,  1,
      1, 11,  1, 11,  1, 11,  1, 11,
      1,  1,  1, 11,  1,  1,  1, 11,
      1, 11, 11, 11,  1, 11, 11, 11,
      1,  1,  1,  1,  1,  1,  1, 11,
      1, 11,  1, 11,  1, 11, 11, 11,
      1,  1,  1, 11,  1, 11,  1, 11,
      1, 11, 11, 11, 11, 11, 11, 11,
    };

    // 128 threads = 2 sub-products × 64 (g_lane, f_lane) pairs; the other
    // 128 threads idle.  Each thread reads a 4×4 i32 byte-correlation block,
    // does the 7-term anti-diagonal byte convolution + weighted reduce to
    // get one BB scalar, then atomic-adds (with NR weight) into the output
    // BB8 lane indicated by the LUT.  Both sub-products contribute to the
    // SAME smem_dh slot — they are partial sums of the same Σ g[k]·f[k].
    if (threadIdx.x < 128) {
      uint32_t p        = threadIdx.x >> 6;        // 0 or 1: sub-product
      uint32_t tid_in_p = threadIdx.x & 0x3F;
      uint32_t abc      = tid_in_p >> 3;           // 0..7 = f BB lane (N axis)
      uint32_t def      = tid_in_p & 7;            // 0..7 = g BB lane (M axis)

      uint32_t* D     = smem_d + p * 2048;          // p=0 → MMA1 region, p=1 → MMA2
      uint32_t m_off  = (p == 0) ? 0u : 32u;        // useful rows: [0,32) for p=0, [32,64) for p=1
      uint32_t m_base = m_off + def * 4;
      uint32_t n_base = abc * 4;

      uint64_t m_val[7];
      m_val[0] = (uint64_t)D[(m_base    ) * 32 + n_base    ];
      m_val[1] = (uint64_t)D[(m_base    ) * 32 + n_base + 1]
               + (uint64_t)D[(m_base + 1) * 32 + n_base    ];
      m_val[2] = (uint64_t)D[(m_base    ) * 32 + n_base + 2]
               + (uint64_t)D[(m_base + 1) * 32 + n_base + 1]
               + (uint64_t)D[(m_base + 2) * 32 + n_base    ];
      m_val[3] = (uint64_t)D[(m_base    ) * 32 + n_base + 3]
               + (uint64_t)D[(m_base + 1) * 32 + n_base + 2]
               + (uint64_t)D[(m_base + 2) * 32 + n_base + 1]
               + (uint64_t)D[(m_base + 3) * 32 + n_base    ];
      m_val[4] = (uint64_t)D[(m_base + 1) * 32 + n_base + 3]
               + (uint64_t)D[(m_base + 2) * 32 + n_base + 2]
               + (uint64_t)D[(m_base + 3) * 32 + n_base + 1];
      m_val[5] = (uint64_t)D[(m_base + 2) * 32 + n_base + 3]
               + (uint64_t)D[(m_base + 3) * 32 + n_base + 2];
      m_val[6] = (uint64_t)D[(m_base + 3) * 32 + n_base + 3];

      uint64_t val = m_val[0] * 1ull
                   + m_val[1] * 0x100ull
                   + m_val[2] * 0x10000ull
                   + m_val[3] * 0x1000000ull
                   + m_val[4] * 0xFFFFFFEull
                   + m_val[5] * 0xFFFFDDEull
                   + m_val[6] * 0xFFDDDDEull;
      uint32_t r = Utils::mod(val);

      uint32_t lut_idx  = abc * 8 + def;
      uint32_t out_slot = nr_slot[lut_idx];
      uint32_t out_w    = nr_weight[lut_idx];
      atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[out_slot]),
                static_cast<unsigned long long>(r) * out_w);
    }
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // Flush 8 BB8 lanes to global h_data[batch * 8 + 0..7].
    if (threadIdx.x < 8) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[batch_idx * 8 + threadIdx.x]),
                static_cast<unsigned long long>(smem_dh[threadIdx.x]));
    }
  }
}

// =========================================================================
// Host wrapper.
//
// Caller provides:
//   f_data_gpu : [Scale * Batches] BabyBear8-equivalent bytes,
//                BYTE-TRANSPOSED in 32-element chunks (use byte_transpose_host).
//   g_data_gpu : same layout as f.
//   h_data_gpu : [8 * Batches] uint64_t, MUST be zero before launch.
//
// After launch (and any caller-side mod): h_lane[b][k] = Utils::mod(h_data[b*8+k])
// reconstructs the BabyBear8 inner product result h[b] = Σ_i f[b][i]·g[b][i].
// =========================================================================
template <uint32_t LOG_Scale, uint32_t Batches>
void inner_product_tensor_kernel(uint8_t*  f_data_gpu_bt,
                                 uint8_t*  g_data_gpu_bt,
                                 uint64_t* h_data_gpu) {
  static_assert(LOG_Scale > 8, "inner_product kernel requires LOG_Scale > 8");

  constexpr uint32_t Fsize  = sizeof(BabyBear8);  // 32
  constexpr uint32_t Scale  = 1u << LOG_Scale;
  constexpr uint32_t Blocks = 1024;

  using Config = InnerProduct_Config<Fsize, Scale, Blocks / Batches, Batches, 2>;

  // Byte-transposed f / g per batch: Scale rows × 32 cols.
  // (Each chunk of 32 BB8 elements occupies 32 byte-rows × 32 cols = 1024 bytes;
  // Scale/32 chunks per batch ⇒ Scale rows total per batch.)
  auto tma_f_desc = make_2d_tma_desc(
      f_data_gpu_bt, Layout::RowMajor,
      Scale * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_g_desc = make_2d_tma_desc(
      g_data_gpu_bt, Layout::RowMajor,
      Scale * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = inner_product_tensor_kernel_impl<Config>;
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
                               tma_f_desc, tma_g_desc, h_data_gpu));
}

// =========================================================================
// Host helper: byte-transpose a length-N BabyBear8 vector in 32-element
// chunks.  Output layout: chunks of 1024 bytes each (32 byte-pos rows × 32
// cols).  N must be a multiple of 32.
// =========================================================================
inline void byte_transpose_host(const BabyBear8* src, uint8_t* dst, uint64_t N) {
  const uint8_t* src_bytes = reinterpret_cast<const uint8_t*>(src);
  uint64_t num_chunks = N / 32;
  for (uint64_t c = 0; c < num_chunks; ++c) {
    uint8_t* chunk_dst = dst + c * 1024;
    for (uint32_t e = 0; e < 32; ++e) {
      const uint8_t* elem_bytes = src_bytes + (c * 32 + e) * 32;
      for (uint32_t b = 0; b < 32; ++b) {
        chunk_dst[b * 32 + e] = elem_bytes[b];
      }
    }
  }
}

// CUDA-core reference inner product.  One block per batch; threads stride
// through Scale, accumulate a partial BB8 sum, then tree-reduce in smem.
__global__ void inner_product_cuda_ref_kernel(
    const BabyBear8* __restrict__ f,
    const BabyBear8* __restrict__ g,
    BabyBear8*       __restrict__ h_out,
    uint64_t scale) {
  uint32_t batch     = blockIdx.x;
  uint32_t tid       = threadIdx.x;
  uint32_t block_dim = blockDim.x;

  BabyBear8 partial = Utils::from_poly_coeffs((uint32_t)0);
  for (uint64_t i = tid; i < scale; i += block_dim) {
    partial = partial + g[(uint64_t)batch * scale + i] * f[(uint64_t)batch * scale + i];
  }

  extern __shared__ BabyBear8 ipref_shared[];
  ipref_shared[tid] = partial;
  __syncthreads();

  for (uint32_t stride = block_dim / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      ipref_shared[tid] = ipref_shared[tid] + ipref_shared[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    h_out[batch] = ipref_shared[0];
  }
}

struct CompareResult {
  // -1: passed; 0: lane mismatch at (batch, lane)
  int32_t  kind  = -1;
  uint32_t batch = 0;
  uint64_t idx   = 0;  // lane index when kind == 0
};

// Test harness: same (f, g) through CUDA-core ref and tensor kernel; assert
// byte-identical 8-lane BabyBear8 inner product per batch.
template <uint32_t LOG_Scale, uint32_t Batches>
CompareResult compare_with_cuda(uint32_t seed_f, uint32_t seed_g) {
  static_assert(LOG_Scale > 8, "tensor kernel requires LOG_Scale > 8");

  constexpr uint32_t Fsize = sizeof(BabyBear8);
  constexpr uint32_t Scale = 1u << LOG_Scale;
  static_assert(Scale % 32 == 0, "Scale must be a multiple of 32 (chunk size)");

  // Host-side raw f, g.
  std::vector<BabyBear8> f_host((size_t)Scale * Batches);
  std::vector<BabyBear8> g_host((size_t)Scale * Batches);
  {
    std::vector<BabyBear8> fb(Scale);
    for (uint32_t b = 0; b < Batches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(fb.data(), Scale, seed_f + b);
      std::memcpy(f_host.data() + (size_t)b * Scale, fb.data(),
                  sizeof(BabyBear8) * Scale);
      sumcheck_d1_blake3::fill_batch_f_host(fb.data(), Scale, seed_g + b);
      std::memcpy(g_host.data() + (size_t)b * Scale, fb.data(),
                  sizeof(BabyBear8) * Scale);
    }
  }

  // Byte-transpose f, g per batch (host prep — no in-kernel transpose).
  std::vector<uint8_t> f_bt_host((size_t)Scale * Batches * Fsize);
  std::vector<uint8_t> g_bt_host((size_t)Scale * Batches * Fsize);
  for (uint32_t b = 0; b < Batches; ++b) {
    byte_transpose_host(f_host.data() + (size_t)b * Scale,
                        f_bt_host.data() + (size_t)b * Scale * Fsize, Scale);
    byte_transpose_host(g_host.data() + (size_t)b * Scale,
                        g_bt_host.data() + (size_t)b * Scale * Fsize, Scale);
  }

  // Device buffers.
  BabyBear8* f_raw_gpu  = nullptr;
  BabyBear8* g_raw_gpu  = nullptr;
  BabyBear8* h_ref_gpu  = nullptr;
  uint8_t*   f_bt_gpu   = nullptr;
  uint8_t*   g_bt_gpu   = nullptr;
  uint64_t*  h_ten_gpu  = nullptr;

  CUDA_CALL(cudaMalloc(&f_raw_gpu, sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&g_raw_gpu, sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&h_ref_gpu, sizeof(BabyBear8) * Batches));
  CUDA_CALL(cudaMalloc(&f_bt_gpu,  (size_t)Scale * Batches * Fsize));
  CUDA_CALL(cudaMalloc(&g_bt_gpu,  (size_t)Scale * Batches * Fsize));
  CUDA_CALL(cudaMalloc(&h_ten_gpu, sizeof(uint64_t) * 8 * Batches));

  CUDA_CALL(cudaMemcpy(f_raw_gpu, f_host.data(),
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(g_raw_gpu, g_host.data(),
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(f_bt_gpu, f_bt_host.data(),
                       (size_t)Scale * Batches * Fsize,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(g_bt_gpu, g_bt_host.data(),
                       (size_t)Scale * Batches * Fsize,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemset(h_ten_gpu, 0, sizeof(uint64_t) * 8 * Batches));

  // CUDA-core reference (one block per batch, 256 threads, smem tree reduce).
  {
    uint32_t threads = 256;
    dim3 grid(Batches);
    dim3 block(threads);
    inner_product_cuda_ref_kernel<<<grid, block, sizeof(BabyBear8) * threads>>>(
        f_raw_gpu, g_raw_gpu, h_ref_gpu, (uint64_t)Scale);
    CUDA_CALL(cudaGetLastError());
  }

  // Tensor-core kernel (byte-transposed inputs).
  inner_product_tensor_kernel<LOG_Scale, Batches>(f_bt_gpu, g_bt_gpu, h_ten_gpu);
  CUDA_CALL(cudaGetLastError());

  CUDA_CALL(cudaDeviceSynchronize());

  // Pull both results back.
  std::vector<BabyBear8> h_ref_host(Batches);
  std::vector<uint64_t>  h_ten_raw ((size_t)8 * Batches);
  CUDA_CALL(cudaMemcpy(h_ref_host.data(), h_ref_gpu,
                       sizeof(BabyBear8) * Batches, cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(h_ten_raw.data(), h_ten_gpu,
                       sizeof(uint64_t) * 8 * Batches, cudaMemcpyDeviceToHost));

  cudaFree(f_raw_gpu); cudaFree(g_raw_gpu); cudaFree(h_ref_gpu);
  cudaFree(f_bt_gpu);  cudaFree(g_bt_gpu);  cudaFree(h_ten_gpu);

  // Reduce h_ten_raw[8 lanes] → BabyBear8 per batch and compare with ref.
  // The kernel's LUT writes slot k = MEMORY LANE k of the output BB8, so
  // construct the BB8 directly from memory-order lanes (do NOT pass through
  // Utils::from_poly_coeffs, which uses an arr-index → memory-lane PERM and
  // would mis-place lanes 1..6).
  CompareResult out;
  for (uint32_t b = 0; b < Batches; ++b) {
    BabyBear lanes_mem[8];
    for (int k = 0; k < 8; ++k) {
      lanes_mem[k] = BabyBear(Utils::mod(h_ten_raw[(size_t)b * 8 + k]));
    }
    BabyBear8 h_tensor = {
      { {lanes_mem[0], lanes_mem[1]}, {lanes_mem[2], lanes_mem[3]} },
      { {lanes_mem[4], lanes_mem[5]}, {lanes_mem[6], lanes_mem[7]} },
    };
    BabyBear8 h_ref = h_ref_host[b];
    if (!(h_tensor == h_ref)) {
      out.kind = 0; out.batch = b; out.idx = 0; return out;
    }
  }
  return out;
}

}  // namespace inner_product

#endif  // __WGSPMM_INNER_PRODUCT_CUH__
