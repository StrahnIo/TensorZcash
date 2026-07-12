#ifndef __WGSPMM_SUMCHECK_D1_TENSOR_TEST_CUH__
#define __WGSPMM_SUMCHECK_D1_TENSOR_TEST_CUH__

#include <cstdint>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "utils/basic_utils.h"

namespace sumcheck_d1_tensor_test {

// =========================================================================
// Fixed variant of sumcheck_d1_tensor_kernel (include/spmm/wgspmm/sumcheck.h:100).
//
// Diffs vs. the original, all required for correctness:
//
//   1. Quarter pairing changed from {(qf0, qf2), (qf1, qf3)} (which folds the
//      MSB of the per-batch index) to {(qf0, qf1), (qf2, qf3)} (which folds
//      bit log2(QuarScale), matching sumcheck_d1_gpu_kernel's convention).
//
//   2. MMA descriptors swapped (desc_r ↔ desc_ir).  With the new pairing,
//      "left quarter" should take weight (1-r) and "right quarter" weight r:
//        d1[i] = (1-r) * qf0[i] + r * qf1[i]
//        d2[i] = (1-r) * qf2[i] + r * qf3[i]
//      which matches the CUDA-core kernel's   f0 = r*(hf1-hf0) + hf0.
//
//   3. smem_d2 tree reduction line fixed — the original read
//      `smem_d2[tid + blockDim.x]` TWICE on the RHS (adding a value to
//      itself, while also running off the end of the smem region).  Now it
//      reads `smem_d2[tid]` and `smem_d2[tid + stride]` analogously to the
//      smem_d1 reduction.
//
//   4. atomicAdd range for h[1] widened from `>= 9 && < 16` to `>= 8 && < 16`
//      so that lane 0 of h[1] (smem_d2[0]) gets written.  The original would
//      leave that lane at its pre-zeroed value.
//
//   5. The wrapper accepts pre-allocated workspace + pre-extended r / ir byte
//      buffers, eliminating the original's uninitialized-r bug and its
//      cudaMalloc leaks.
//
//   6. `batch_idx = blockDim.y` (original line 109) is a typo: blockDim.y
//      is always 1 because the block is 1D, so every block reads/writes batch
//      index 1.  Fixed to `blockIdx.y` (the Y grid coordinate).
//
//   7. The h-reduction loop started at `blockDim.x / 4`, but blockDim.x is
//      kNumTMAThreads + kNumComputeThreads = 32 + 256 = 288 (includes the
//      TMA producer warp), giving stride = 72 — not a power of two, and out
//      of range relative to smem_d1 which holds 128 BabyBear8 slots.  The
//      correct tree-reduction start is 128 / 2 = 64 (= kNumComputeThreads/4).
//
//   8. (this file uses two separate accumulators, accum1/accum2, mirroring
//      eq.h's pattern, to avoid any ambiguity about whether two MMAs writing
//      into the same accumulator registers is safe.)
//
//   The r / (1-r) byte tables are built via `Utils::extend` (babybear.cuh),
//   whose `extend_bear` encodes the tower field BabyBear8 = F_p[α]/(α^8 - 11)
//   correctly: for output coefficient n_out and A-matrix X-lane column j,
//       ext[n_out*8 + j] = z_{(n_out − PERM[j]) mod 8} · (11 if PERM[j] > n_out else 1)
//   where PERM = {0,4,2,6,1,5,3,7} maps MMA lane order → arr[] index.  The 4
//   MMA tiles × 256 threads × 4 i-iterations distribute the 8×8 X*Z partial-
//   product matrix into the 64 output positions of the folded f buffer.
// =========================================================================

template <typename Config>
__global__ void sumcheck_d1_tensor_kernel_fixed_impl(
    const __grid_constant__ CUtensorMap tensor_map_r,
    const __grid_constant__ CUtensorMap tensor_map_ir,
    const __grid_constant__ CUtensorMap tensor_map_f,
    const __grid_constant__ CUtensorMap tensor_map_d,
    uint64_t* h_data) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx  = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx  = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;  // Fix #6: was blockDim.y (== 1 always)

  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_ir));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  uint8_t*  smem_r  = reinterpret_cast<uint8_t*>(smem_buffer);
  uint8_t*  smem_ir = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE);
  uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE);
  uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE);
  uint8_t* smem_qf0[Config::kNumStages];
  uint8_t* smem_qf1[Config::kNumStages];
  uint8_t* smem_qf2[Config::kNumStages];
  uint8_t* smem_qf3[Config::kNumStages];

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_qf0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF0_SIZE_PER_STAGE);
    smem_qf1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF1_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE);
    smem_qf2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF2_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE + Config::SMEM_QF1_SIZE);
    smem_qf3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF3_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE + Config::SMEM_QF1_SIZE + Config::SMEM_QF2_SIZE);
  }

  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE);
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
    // TMA warp group — identical to the original kernel.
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
            tma_copy(&tensor_map_r,  reinterpret_cast<uint64_t*>(&full_barrier), smem_r,  0, batch_idx * Config::SHAPE_N);
            tma_copy(&tensor_map_ir, reinterpret_cast<uint64_t*>(&full_barrier), smem_ir, 0, batch_idx * Config::SHAPE_N);
            tx_size += Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE;
          }

          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 0 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 1 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tx_size += Config::SMEM_QF0_SIZE_PER_STAGE + Config::SMEM_QF1_SIZE_PER_STAGE + Config::SMEM_QF2_SIZE_PER_STAGE + Config::SMEM_QF3_SIZE_PER_STAGE;

          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  } else {
    // Compute warp group.
    // Fix #8: use two separate accumulators for the two MMAs (mirrors eq.h's
    // pattern) and sum them scalar-wise AFTER the wgmma batch completes.
    // Reusing a single accumulator across two wgmmas gives wrong results for
    // non-trivial r (r != 0 and r != 1) despite the individual ops being fine.
    uint32_t accum [Config::kNumAccum] = {};
    uint32_t accum1[Config::kNumAccum] = {};
    uint32_t accum2[Config::kNumAccum] = {};
    uint64_t hval_0[4] = {};
    uint64_t hval_1[4] = {};

    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    uint32_t b0, b1, b2, b3;
    if (lane_idx % 4 == 0) { b0 = 0xFFDDDDE; b1 = 0xFFFFFFE; b2 = 0x10000;   b3 = 0x1;       }
    if (lane_idx % 4 == 1) { b0 = 0x1;       b1 = 0xFFDDDDE; b2 = 0xFFFFFFE; b3 = 0x10000;   }
    if (lane_idx % 4 == 2) { b0 = 0x10000;   b1 = 0x1;       b2 = 0xFFDDDDE; b3 = 0xFFFFFFE; }
    if (lane_idx % 4 == 3) { b0 = 0xFFFFFFE; b1 = 0x10000;   b2 = 1;         b3 = 0xFFDDDDE; }

    launch_k_iterations([&](int k_iter, auto /*type*/) {
      constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        // --- First compute loop: pair (qf0, qf1) → d1 -----------------------
        auto load_qf0 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf0[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        auto load_qf1 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf1[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };

        uint32_t a00, a01, a10, a11;
        {
          int m = (warp_idx * 16) + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          a00 = load_qf0(m + 0, k + 0);
          a01 = load_qf0(m + 8, k + 0);
          a10 = load_qf0(m + 0, k + 16);
          a11 = load_qf0(m + 8, k + 16);
        }
        uint32_t b00, b01, b10, b11;
        {
          int m = (warp_idx * 16) + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          b00 = load_qf1(m + 0, k + 0);
          b01 = load_qf1(m + 8, k + 0);
          b10 = load_qf1(m + 0, k + 16);
          b11 = load_qf1(m + 8, k + 16);
        }

#pragma unroll
        for (size_t i = 0; i < 4; i++) {
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum1[j]);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum2[j]);
          warpgroup_arrive();

          auto desc_r  = make_smem_desc(smem_r  + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          auto desc_ir = make_smem_desc(smem_ir + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);

          // Caller convention: r_slot holds extend(1-r), ir_slot holds extend(r).
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              a00, a01, a10, a11,
              desc_r,
              accum1[0], accum1[1], accum1[2], accum1[3],
              accum1[4], accum1[5], accum1[6], accum1[7]);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              b00, b01, b10, b11,
              desc_ir,
              accum2[0], accum2[1], accum2[2], accum2[3],
              accum2[4], accum2[5], accum2[6], accum2[7]);
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum1[j]);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum2[j]);
          warpgroup_wait<0>();

          // Reconstruct each accumulator INDEPENDENTLY (eq.h pattern), then
          // sum the two resulting field elements.  Summing accum1+accum2 at
          // the int32 level and reconstructing once gives wrong results.
#pragma unroll
          for (int j = 0; j < 4; j++) accum1[j * 2] += (accum1[j * 2 + 1] << 8);
          exchange(accum1[0], accum1[2], accum1[4], accum1[6]);
          uint64_t val1 = (uint64_t)accum1[0] * b0 + (uint64_t)accum1[2] * b1
                        + (uint64_t)accum1[4] * b2 + (uint64_t)accum1[6] * b3;
          uint32_t rmod_a = Utils::mod(val1);

#pragma unroll
          for (int j = 0; j < 4; j++) accum2[j * 2] += (accum2[j * 2 + 1] << 8);
          exchange(accum2[0], accum2[2], accum2[4], accum2[6]);
          uint64_t val2 = (uint64_t)accum2[0] * b0 + (uint64_t)accum2[2] * b1
                        + (uint64_t)accum2[4] * b2 + (uint64_t)accum2[6] * b3;
          uint32_t rmod_b = Utils::mod(val2);

          uint64_t rsum = (uint64_t)rmod_a + (uint64_t)rmod_b;
          uint32_t rmod = Utils::mod(rsum);
          hval_0[i] += rmod;

          int m  = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int kk = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
          smem_d1[m * 8 + kk] = rmod;

#pragma unroll
          for (int j = 0; j < 8; j++) { accum1[j] = 0; accum2[j] = 0; }
        }

        // --- Second compute loop: pair (qf2, qf3) → d2 ----------------------
        auto load_qf2 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf2[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        auto load_qf3 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf3[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        {
          int m = (warp_idx * 16) + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          a00 = load_qf2(m + 0, k + 0);
          a01 = load_qf2(m + 8, k + 0);
          a10 = load_qf2(m + 0, k + 16);
          a11 = load_qf2(m + 8, k + 16);
        }
        {
          int m = (warp_idx * 16) + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          b00 = load_qf3(m + 0, k + 0);
          b01 = load_qf3(m + 8, k + 0);
          b10 = load_qf3(m + 0, k + 16);
          b11 = load_qf3(m + 8, k + 16);
        }

#pragma unroll
        for (size_t i = 0; i < 4; i++) {
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum1[j]);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum2[j]);
          warpgroup_arrive();

          auto desc_r  = make_smem_desc(smem_r  + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          auto desc_ir = make_smem_desc(smem_ir + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);

          MMA_64x16x32_S32U8U8_RS_TN::fma(
              a00, a01, a10, a11,
              desc_r,
              accum1[0], accum1[1], accum1[2], accum1[3],
              accum1[4], accum1[5], accum1[6], accum1[7]);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              b00, b01, b10, b11,
              desc_ir,
              accum2[0], accum2[1], accum2[2], accum2[3],
              accum2[4], accum2[5], accum2[6], accum2[7]);
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum1[j]);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum2[j]);
          warpgroup_wait<0>();

#pragma unroll
          for (int j = 0; j < 4; j++) accum1[j * 2] += (accum1[j * 2 + 1] << 8);
          exchange(accum1[0], accum1[2], accum1[4], accum1[6]);
          uint64_t val1 = (uint64_t)accum1[0] * b0 + (uint64_t)accum1[2] * b1
                        + (uint64_t)accum1[4] * b2 + (uint64_t)accum1[6] * b3;
          uint32_t rmod_a = Utils::mod(val1);

#pragma unroll
          for (int j = 0; j < 4; j++) accum2[j * 2] += (accum2[j * 2 + 1] << 8);
          exchange(accum2[0], accum2[2], accum2[4], accum2[6]);
          uint64_t val2 = (uint64_t)accum2[0] * b0 + (uint64_t)accum2[2] * b1
                        + (uint64_t)accum2[4] * b2 + (uint64_t)accum2[6] * b3;
          uint32_t rmod_b = Utils::mod(val2);

          uint64_t rsum = (uint64_t)rmod_a + (uint64_t)rmod_b;
          uint32_t rmod = Utils::mod(rsum);
          hval_1[i] += rmod;

          int m  = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int kk = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
          smem_d2[m * 8 + kk] = rmod;

#pragma unroll
          for (int j = 0; j < 8; j++) { accum1[j] = 0; accum2[j] = 0; }
        }

        cute::tma_store_fence();
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        if (threadIdx.x == 0) {
          int global_stage = k_iter * Config::kNumStages + s;
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d1, 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + 2 * batch_idx * Config::SHAPE_M);
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d2, 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
          cute::tma_store_arrive();
          cute::tma_store_wait<0>();
        }
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();
        empty_barrier_arrive(s);
      }
    });

    // Final h aggregation: spread each thread's partial into smem, reduce,
    // then atomicAdd to h_data[batch_idx * 16 + 0..15].
    for (size_t i = 0; i < 4; i++) {
      uint32_t h0 = Utils::mod(hval_0[i]);
      uint32_t h1 = Utils::mod(hval_1[i]);
      int m  = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
      int kk = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
      smem_d1[m * 8 + kk] = h0;
      smem_d2[m * 8 + kk] = h1;
    }
    __syncthreads();

    // Fix #7: stride must be kNumComputeThreads / 4 = 64 (= smem_d1 BB8-count
    // / 2), not blockDim.x / 4 (= 72) which includes the TMA warp and both
    // breaks power-of-two tree reduction AND reads out of the 128-slot smem.
    for (size_t stride = Config::kNumComputeThreads / 4; stride > 0; stride /= 2) {
      if (threadIdx.x < stride) {
        ((BabyBear8*)smem_d1)[threadIdx.x] =
            ((BabyBear8*)smem_d1)[threadIdx.x] +
            ((BabyBear8*)smem_d1)[threadIdx.x + stride];
        // Fix #4: this was `smem_d2[tid + blockDim.x] + smem_d2[tid + blockDim.x]`
        // (same value added to itself, and read out-of-bounds).  Mirror the
        // smem_d1 pattern.
        ((BabyBear8*)smem_d2)[threadIdx.x] =
            ((BabyBear8*)smem_d2)[threadIdx.x] +
            ((BabyBear8*)smem_d2)[threadIdx.x + stride];
      }
      __syncthreads();
    }

    // Fix #4: second condition was `>= 9 && < 16`, which left lane 0 of h[1]
    // (= h_data[batch*16 + 8]) unwritten.  Widened to `>= 8`.
    if (threadIdx.x < 8) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 16]),
                static_cast<unsigned long long>(smem_d1[threadIdx.x]));
    }
    if (threadIdx.x >= 8 && threadIdx.x < 16) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 16]),
                static_cast<unsigned long long>(smem_d2[threadIdx.x - 8]));
    }
  }
}

// =========================================================================
// Host wrapper with pre-allocated workspace — no leaks, no uninitialized-r.
//
// Caller provides:
//   f_data_gpu  : [Scale    * Batches] BabyBear8    (input; not modified)
//   d_data_gpu  : [Scale/2  * Batches] BabyBear8    (output: folded f)
//   r_ex_gpu    : [2*Fsize*Fsize * Batches] uint8_t (extend(r),   per batch)
//   ir_ex_gpu   : [2*Fsize*Fsize * Batches] uint8_t (extend(1-r), per batch)
//   h_data_gpu  : [16 * Batches] uint64_t           (workspace; must be zero)
// =========================================================================
template <uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d1_tensor_kernel_fixed(BabyBear8* f_data_gpu,
                         BabyBear8* d_data_gpu,
                         uint8_t*   r_ex_gpu,
                         uint8_t*   ir_ex_gpu,
                         uint64_t*  h_data_gpu) {
  static_assert(LOG_Scale > 8, "sumcheck_d1_tensor_kernel requires LOG_Scale > 8");

  constexpr uint32_t Fsize     = sizeof(BabyBear8);
  constexpr uint32_t Scale     = 1u << LOG_Scale;
  constexpr uint32_t QuarScale = Scale / 4;
  constexpr uint32_t Blocks    = 1024;

  using Config = SumCheck_D1_Config<Fsize, QuarScale, Blocks / Batches, Batches, 2>;

  auto tma_r_desc = make_2d_tma_desc(
      r_ex_gpu, Layout::RowMajor,
      Config::SHAPE_N * Batches, Config::SHAPE_K,
      Config::BLOCK_N, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_ir_desc = make_2d_tma_desc(
      ir_ex_gpu, Layout::RowMajor,
      Config::SHAPE_N * Batches, Config::SHAPE_K,
      Config::BLOCK_N, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_f_desc = make_2d_tma_desc(
      (uint8_t*)f_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 4 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_d_desc = make_2d_tma_desc(
      (uint8_t*)d_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 2 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = sumcheck_d1_tensor_kernel_fixed_impl<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

  cudaLaunchConfig_t config;
  config.gridDim         = grid_dim;
  config.blockDim        = block_dim;
  config.dynamicSmemBytes = Config::SMEM_SIZE;
  config.stream          = nullptr;

  cudaLaunchAttribute attr;
  attr.id              = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim  = {1, 1, 1};
  config.attrs         = &attr;
  config.numAttrs      = 1;

  CUDA_CALL(cudaLaunchKernelEx(&config, kernel,
                               tma_r_desc, tma_ir_desc, tma_f_desc, tma_d_desc,
                               h_data_gpu));
}

// =========================================================================
// Host helper: build the (r_ex, ir_ex) uint8 byte tables via Utils::extend,
// which encodes the tower-field BabyBear8 multiplication (with non-residue
// 11 at BabyBear2, α at BabyBear4, β at BabyBear8) into a 64×32 byte matrix
// suitable for the kernel's MMA_64x16x32_S32U8U8_RS_TN path.
//
// **Buffer-swap convention** (matches the fixed kernel):
//   r_ex_host  ← extend(1 - r)
//   ir_ex_host ← extend(    r)
// so that the kernel's `accum += a * r_slot + b * ir_slot` evaluates to
// `a · (1-r) + b · r`, which is the standard sumcheck fold at challenge r.
// =========================================================================
inline void build_extended_r_bytes(const BabyBear8* r_host,
                                   uint8_t*         r_ex_host,
                                   uint8_t*         ir_ex_host,
                                   uint32_t         batches) {
  constexpr uint32_t Fsize = sizeof(BabyBear8);
  const BabyBear8 one = Utils::from_poly_coeffs((uint32_t)1);
  for (uint32_t b = 0; b < batches; ++b) {
    Utils::extend(one - r_host[b], r_ex_host  + (size_t)b * 2 * Fsize * Fsize);
    Utils::extend(r_host[b],       ir_ex_host + (size_t)b * 2 * Fsize * Fsize);
  }
}

// =========================================================================
// Test harness: runs a single round of sumcheck on the same (f, r) through
// two paths and asserts equality of both the h message and the folded-f output.
//
//   Path A (CUDA core):  sumcheck_d1_gpu_kernel_strided  →  h_cuda, f_cuda[0..Scale/2)
//   Path B (Tensor core, fixed): sumcheck_d1_tensor_kernel_fixed      →  h_tensor, d_tensor[0..Scale/2)
//
// For the same (f, r) the two paths should produce byte-identical outputs.
// =========================================================================
struct CompareResult {
  // -1: passed
  // 0 : h[0] mismatch at (batch)
  // 1 : h[1] mismatch at (batch)
  // 2 : folded-f mismatch at (batch, idx)
  int32_t  kind  = -1;
  uint32_t batch = 0;
  uint64_t idx   = 0;
};

template <uint32_t LOG_Scale, uint32_t Batches>
CompareResult compare_with_cuda(uint32_t seed_f, uint32_t seed_r) {
  static_assert(LOG_Scale > 8, "tensor kernel requires LOG_Scale > 8");
  static_assert(Batches >= 64, "tensor kernel requires Blocks_per_Batch <= 16");

  constexpr uint32_t Fsize = sizeof(BabyBear8);
  constexpr uint32_t Scale = 1u << LOG_Scale;
  constexpr uint32_t P     = 0x78000001u;

  // ---- Host-side seeded f and r --------------------------------------------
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
    // Debug mode: r = 0 → fold reduces to "take the left quarter".
    for (uint32_t b = 0; b < Batches; ++b) {
      r_host[b] = Utils::from_poly_coeffs((uint32_t)0);
    }
  } else if (seed_r == 1) {
    // Debug mode: r = 1 → fold reduces to "take the right quarter".
    for (uint32_t b = 0; b < Batches; ++b) {
      r_host[b] = Utils::from_poly_coeffs((uint32_t)1);
    }
  } else if (seed_r < 0x01000000u) {
    // Debug: scalar r (only c0.c0.c0 = seed_r, other 7 lanes zero).
    for (uint32_t b = 0; b < Batches; ++b) {
      r_host[b] = Utils::from_poly_coeffs((uint32_t)seed_r);
    }
  } else if (seed_r == 0xDEADBEEFu) {
    // Debug: all-ones BabyBear8 (all 8 polynomial coefficients = 1).
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t ones[8] = {1, 1, 1, 1, 1, 1, 1, 1};
      r_host[b] = Utils::from_poly_coeffs(ones);
    }
  } else if (seed_r == 0xBADC0DE1u) {
    // Debug: only arr[0]=1 and arr[1]=1 non-zero.
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t arr[8] = {1, 1, 0, 0, 0, 0, 0, 0};
      r_host[b] = Utils::from_poly_coeffs(arr);
    }
  } else {
    std::mt19937 rng(seed_r);
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t lanes[8];
      for (int j = 0; j < 8; ++j) lanes[j] = rng() % P;
      r_host[b] = Utils::from_poly_coeffs(lanes);
    }
  }

  // ---- Device buffers ------------------------------------------------------
  BabyBear8* f_cuda_gpu   = nullptr;
  BabyBear8* f_tensor_gpu = nullptr;
  BabyBear8* d_tensor_gpu = nullptr;
  BabyBear8* r_gpu        = nullptr;
  uint8_t*   r_ex_gpu     = nullptr;
  uint8_t*   ir_ex_gpu    = nullptr;
  uint64_t*  h_cuda_gpu   = nullptr;
  uint64_t*  h_tensor_gpu = nullptr;

  CUDA_CALL(cudaMalloc(&f_cuda_gpu,   sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&f_tensor_gpu, sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&d_tensor_gpu, sizeof(BabyBear8) * (size_t)(Scale / 2) * Batches));
  CUDA_CALL(cudaMalloc(&r_gpu,        sizeof(BabyBear8) * Batches));
  CUDA_CALL(cudaMalloc(&r_ex_gpu,     2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&ir_ex_gpu,    2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&h_cuda_gpu,   sizeof(uint64_t) * 16 * Batches));
  CUDA_CALL(cudaMalloc(&h_tensor_gpu, sizeof(uint64_t) * 16 * Batches));

  CUDA_CALL(cudaMemcpy(f_cuda_gpu,   f_host.data(),
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(f_tensor_gpu, f_host.data(),
                       sizeof(BabyBear8) * (size_t)Scale * Batches,
                       cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(r_gpu, r_host.data(),
                       sizeof(BabyBear8) * Batches,
                       cudaMemcpyHostToDevice));

  // Extended r and (1-r) bytes — needed by the tensor kernel's TMA.
  std::vector<uint8_t> r_ex_host ((size_t)2 * Fsize * Fsize * Batches);
  std::vector<uint8_t> ir_ex_host((size_t)2 * Fsize * Fsize * Batches);
  build_extended_r_bytes(r_host.data(), r_ex_host.data(), ir_ex_host.data(), Batches);
  CUDA_CALL(cudaMemcpy(r_ex_gpu,  r_ex_host.data(),  r_ex_host.size(),  cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(ir_ex_gpu, ir_ex_host.data(), ir_ex_host.size(), cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMemset(h_cuda_gpu,   0, sizeof(uint64_t) * 16 * Batches));
  CUDA_CALL(cudaMemset(h_tensor_gpu, 0, sizeof(uint64_t) * 16 * Batches));

  // ---- Run CUDA-core kernel -----------------------------------------------
  constexpr uint32_t QuarScale = Scale / 4;
  constexpr uint32_t Blocks    = 1024;
  constexpr uint32_t BlocksPerBatch = Blocks / Batches;

  uint32_t Threads = QuarScale > 128 ? 128u : QuarScale;
  if (Threads < 8) Threads = 8;

  {
    dim3 grid(BlocksPerBatch, Batches);
    dim3 block(Threads);
    sumcheck_d1_blake3::sumcheck_d1_gpu_kernel_strided<<<grid, block,
        sizeof(BabyBear8) * Threads * 2>>>(
        f_cuda_gpu, h_cuda_gpu, r_gpu, QuarScale, /*batch_stride=*/Scale);
    CUDA_CALL(cudaGetLastError());
  }

  // ---- Run fixed tensor kernel --------------------------------------------
  sumcheck_d1_tensor_kernel_fixed<LOG_Scale, Batches>(
      f_tensor_gpu, d_tensor_gpu, r_ex_gpu, ir_ex_gpu, h_tensor_gpu);
  CUDA_CALL(cudaGetLastError());

  CUDA_CALL(cudaDeviceSynchronize());

  // ---- Pull h_data back and collapse into BabyBear8 per batch -------------
  auto load_h_back = [&](uint64_t* h_gpu, std::vector<BabyBear8>& h_out) {
    std::vector<uint64_t> h_raw((size_t)16 * Batches);
    CUDA_CALL(cudaMemcpy(h_raw.data(), h_gpu,
                         sizeof(uint64_t) * 16 * Batches,
                         cudaMemcpyDeviceToHost));
    h_out.assign((size_t)2 * Batches, BabyBear8{});
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t red[16];
      for (int i = 0; i < 16; ++i) red[i] = Utils::mod(h_raw[b * 16 + i]);
      h_out[b * 2 + 0] = reinterpret_cast<BabyBear8*>(red)[0];
      h_out[b * 2 + 1] = reinterpret_cast<BabyBear8*>(red)[1];
    }
  };
  std::vector<BabyBear8> h_cuda_host, h_tensor_host;
  load_h_back(h_cuda_gpu,   h_cuda_host);
  load_h_back(h_tensor_gpu, h_tensor_host);

  // ---- Pull folded f back --------------------------------------------------
  // CUDA layout: f_cuda_gpu[b*Scale + 0 .. Scale/2)   (leftover [Scale/2..Scale) is stale)
  // Tensor layout: d_tensor_gpu[b * (Scale/2) + 0 .. Scale/2)
  std::vector<BabyBear8> f_cuda_folded  ((size_t)(Scale / 2) * Batches);
  std::vector<BabyBear8> d_tensor_folded((size_t)(Scale / 2) * Batches);
  for (uint32_t b = 0; b < Batches; ++b) {
    CUDA_CALL(cudaMemcpy(f_cuda_folded.data() + (size_t)b * (Scale / 2),
                         f_cuda_gpu + (size_t)b * Scale,  // only first half
                         sizeof(BabyBear8) * (Scale / 2),
                         cudaMemcpyDeviceToHost));
  }
  CUDA_CALL(cudaMemcpy(d_tensor_folded.data(), d_tensor_gpu,
                       sizeof(BabyBear8) * (size_t)(Scale / 2) * Batches,
                       cudaMemcpyDeviceToHost));

  // ---- Free ---------------------------------------------------------------
  cudaFree(f_cuda_gpu);   cudaFree(f_tensor_gpu); cudaFree(d_tensor_gpu);
  cudaFree(r_gpu);        cudaFree(r_ex_gpu);     cudaFree(ir_ex_gpu);
  cudaFree(h_cuda_gpu);   cudaFree(h_tensor_gpu);

  // ---- Compare -------------------------------------------------------------
  CompareResult out;
  for (uint32_t b = 0; b < Batches; ++b) {
    if (!(h_cuda_host[b * 2 + 0] == h_tensor_host[b * 2 + 0])) {
      out.kind = 0; out.batch = b; return out;
    }
    if (!(h_cuda_host[b * 2 + 1] == h_tensor_host[b * 2 + 1])) {
      out.kind = 1; out.batch = b; return out;
    }
  }
  for (uint32_t b = 0; b < Batches; ++b) {
    for (uint64_t i = 0; i < Scale / 2; ++i) {
      BabyBear8 a = f_cuda_folded  [(size_t)b * (Scale / 2) + i];
      BabyBear8 c = d_tensor_folded[(size_t)b * (Scale / 2) + i];
      if (!(a == c)) {
        out.kind = 2; out.batch = b; out.idx = i; return out;
      }
    }
  }
  return out;
}

}  // namespace sumcheck_d1_tensor_test

#endif  // __WGSPMM_SUMCHECK_D1_TENSOR_TEST_CUH__
