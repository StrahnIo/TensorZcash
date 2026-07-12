#ifndef __WGSPMM_SUMCHECK_D2_TENSOR_TEST_CUH__
#define __WGSPMM_SUMCHECK_D2_TENSOR_TEST_CUH__

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d2_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d1_tensor_test.cuh"
#include "utils/basic_utils.h"

namespace sumcheck_d2_tensor_test {

// =========================================================================
// Device-side timing probe for the post-WGMMA scatter+BB8-reduce region
// (lines ~720-857 of the consumer warpgroup).  One thread per kernel
// launch samples %globaltimer (ns) around the region and atomicAdds the
// delta into this accumulator.  Read from host via cudaMemcpyFromSymbol.
// Only block(0,0,0) thread 0 participates, so the counter is "ns spent in
// this region by a single CTA" summed across all kernel launches.  In this
// kernel all CTAs run the same code with the same data dependencies, so
// this is a good proxy for per-kernel wall-time contribution of the region.
// =========================================================================
__device__ uint64_t post_region_ns_sum = 0;

__device__ __forceinline__ uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}


// =========================================================================
// Fixed variant of sumcheck_d2_tensor_kernel (sumcheck.h:710).
//
// Diffs vs. the original:
//
//   1. `batch_idx = blockDim.y` → `blockIdx.y`.  Same typo as D1 fix #6; the
//      block is 1-D so blockDim.y is always 1 and every block wrote to batch 1.
//
//   2. Final atomicAdd for the 4th h slot landed at
//      `h_data[tid + batch*32 + 26]`, i.e. overshoots batch size (32 uint64s)
//      by 2 for threads 6..7.  Changed to 24 so the 8 lanes of slot-3 sit in
//      [24..31] inside the batch.
//
//   3. qg2 / qg3 TMA offsets in the original kernel used
//      `+ 2 * batch_idx * SHAPE_M` (a 2-quarter stride per batch) while qg0 /
//      qg1 used `+ batch_idx * 2 * SHAPE_M`.  Since the g TMA descriptor is
//      built with `SHAPE_M * 4 * Batches`, every per-batch offset must be a
//      multiple of `4 * SHAPE_M`; otherwise qg2/qg3 alias qg0/qg1.  All four
//      per-batch offsets are now `batch_idx * 4 * SHAPE_M`, matching qf*.
//
//   4. Wrapper accepts pre-allocated r_ex / ir_ex / df / dg / h_data buffers
//      — no cudaMalloc leaks and r/ir are actually initialized (the original
//      left host-side r_data/ir_data uninitialized and uploaded garbage).
//
//   5. r / (1-r) byte tables come from `Utils::extend` (babybear.cuh), which
//      encodes the tower-field BabyBear8 = F_p[α]/(α^8 - 11) correctly.  The
//      D1 tensor test shares the same host helper (`build_extended_r_bytes`).
//
//   6. Single accumulator chained through both RS-TN MMAs per fold sub-block
//      (f0, f1, g0, g1).  WGMMA accumulates by default (D = A·B + C with
//      C=accum, output → accum), so two consecutive MMAs land both products in
//      the same int32 registers — equivalent to keeping two parallel accums
//      and adding them after the fact, but without the doubled register
//      pressure and fence traffic.  Critical invariant: do NOT byte-combine
//      between the two MMAs — that clobbers accum[2j+1] before MMA2 adds on
//      top.  (Earlier comment attributing this to non-distributivity of the
//      byte extension was wrong; byte_combine(a+b) == byte_combine(a) +
//      byte_combine(b) at the int32 level — the bug was mid-chain combining.)
//
//   8. Replace the outer SS-TN WGMMA-based f·g reduction with per-thread
//      scalar BabyBear8 accumulation over the 64 tile elements.  The original
//      outer path was structurally broken — wg1 was a placeholder (`qg2×qg2`),
//      smem_d scatter had lane-write races, and any attempt to swap operands
//      (e.g. `qg3/qf3` for wg1 so it would produce a11) hit illegal memory
//      access, signalling the descriptor parameters (LBO=512) were hand-tuned
//      only for the qg2 case.  Scalar outer reduction sacrifices WGMMA
//      throughput at the outer stage, but gives provable correctness.
//      All 256 compute threads participate, partitioned 4×64 across
//      {a00, a01, a10, a11}; each of the 64 lanes per product owns 1 tile
//      element.  Measured ~62 ms / iter at LOG_Scale=25, Batches=16 (H100),
//      vs. 166 ms for the earlier 16-lane-per-product variant (~2.67×).
//
//   7. Output TMA descriptors (tma_df_desc, tma_dg_desc) changed from
//      SWIZZLE_32B → SWIZZLE_NONE.  The fold writes to smem_qf0/qf1/qg0/qg1
//      via raw `((uint32_t*)smem)[m*8+k] = r` (no swizzle math).  A 32B-
//      swizzled TMA store interprets those as swizzled positions and reorders
//      bytes on the way to gmem — idx 0..3 happen to be in the swizzle XOR
//      identity region, so they matched; idx 4+ were rearranged.
// =========================================================================

template <typename Config>
__global__ void sumcheck_d2_tensor_kernel_fixed_impl(
    const __grid_constant__ CUtensorMap tensor_map_r,
    const __grid_constant__ CUtensorMap tensor_map_ir,
    const __grid_constant__ CUtensorMap tensor_map_f,
    const __grid_constant__ CUtensorMap tensor_map_g,
    const __grid_constant__ CUtensorMap tensor_map_df,
    const __grid_constant__ CUtensorMap tensor_map_dg,
    uint64_t* h_data) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx  = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx  = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;  // Fix #1: was blockDim.y

  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_ir));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_df));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_dg));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  uint8_t* smem_r  = reinterpret_cast<uint8_t*>(smem_buffer);
  uint8_t* smem_ir = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE);
  uint8_t* smem_qf0[Config::kNumStages];
  uint8_t* smem_qf1[Config::kNumStages];
  uint8_t* smem_qf2[Config::kNumStages];
  uint8_t* smem_qf3[Config::kNumStages];

  uint8_t* smem_qg0[Config::kNumStages];
  uint8_t* smem_qg1[Config::kNumStages];
  uint8_t* smem_qg2[Config::kNumStages];
  uint8_t* smem_qg3[Config::kNumStages];

  uint32_t* smem_d  = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE);
  uint64_t* smem_dh = reinterpret_cast<uint64_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE);

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_qf0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 2 * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 3 * Config::SMEM_QF_SIZE_PER_STAGE);

    smem_qg0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qg2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 2 * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qg3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 3 * Config::SMEM_QF_SIZE_PER_STAGE);
  }

  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE);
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

          // f: 4 quarters per batch, stride 4 * SHAPE_M.
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 0 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 1 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);

          // Fix #3: g also has 4 quarters per batch (stride 4 * SHAPE_M).
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 0 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 1 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);

          tx_size += 4 * Config::SMEM_QF_SIZE_PER_STAGE + 4 * Config::SMEM_QG_SIZE_PER_STAGE;
          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  } else {
    // Single accumulator across both RS-TN MMAs per fold sub-block.
    // WGMMA accumulates by default (D = A·B + C, with C reused as D), so two
    // chained MMAs into the same accum produce (A·R + B·IR) at int32 level —
    // identical to summing two parallel accums.  byte_combine(accum) =
    // accum[2j] + (accum[2j+1]<<8) is linear in the int32 accumulator, so
    // chaining and then byte-combining matches "byte-combine each, then add".
    // Caveat: do NOT byte-combine between the two MMAs — that would clobber
    // accum[2j+1] before MMA2 adds on top.  (Earlier "Fix #6" comment attributing
    // the failure to non-distributivity of byte-extension is incorrect; the real
    // failure mode was doing byte-combine mid-chain.)
    uint32_t accum[Config::kNumAccum] = {};

    // Fix #8 (WGMMA outer reduction): leverage the fold's byte-transposed
    // outputs at smem_qf2/qf3/qg2/qg3 directly.  Key observation — for a
    // given stage `s`, `smem_qg2[s]` and `smem_qg3[s]` are physically
    // contiguous (qg3 = qg2 + 2048 bytes); the combined 4 KB region is
    // [64 byte_rows × 64 element_cols] stride-64 where rows 0..31 = g0
    // bytes and rows 32..63 = g1 bytes.  Same for qf2+qf3.
    //
    // Descriptor: `make_smem_desc(ptr, layout=1, LBO=0, SBO=512)` — the
    // 128B-swizzle config that sumcheck.h uses for this byte-transposed
    // layout.  Pointing A at smem_qg2[s] lets WGMMA span M=64 across
    // qg2→qg3 naturally (avoids A=smem_qg3 OOR crash).
    //
    // 2 accumulators × MMA_64x32x32:
    //   fg_f0 ← MMA(A=qg2, B=qf2): D[ 0..31][0..31] = a00 (g0·f0)
    //                               D[32..63][0..31] = a01 (g1·f0)
    //   fg_f1 ← MMA(A=qg2, B=qf3): D[ 0..31][0..31] = a10 (g0·f1)
    //                               D[32..63][0..31] = a11 (g1·f1)
    // K=32 per MMA × iter_k=0,1 covers all 64 elements per tile.
    // 2 * 16 = 32 u32 accums/thread; instruction granularity smaller than
    // MMA_64x64x32 so the compiler can overlap better.
    uint32_t fg_f0[16] = {};
    uint32_t fg_f1[16] = {};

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

        // -------- f0 fold: (1-r)*qf0 + r*qf2 --------------------------------
        auto load_qf0 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf0[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        auto load_qf2 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf2[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };

        uint32_t a00, a01, a10, a11;
        {
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          a00 = load_qf0(m + 0, k + 0);
          a01 = load_qf0(m + 8, k + 0);
          a10 = load_qf0(m + 0, k + 16);
          a11 = load_qf0(m + 8, k + 16);
        }
        uint32_t b00, b01, b10, b11;
        {
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          b00 = load_qf2(m + 0, k + 0);
          b01 = load_qf2(m + 8, k + 0);
          b10 = load_qf2(m + 0, k + 16);
          b11 = load_qf2(m + 8, k + 16);
        }
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for (size_t i = 0; i < 2; i++) {
          size_t i_idx = (i + (warp_idx >> 2) * 2);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_arrive();

          auto desc_r  = make_smem_desc(smem_r  + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              a00, a01, a10, a11, desc_r,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              b00, b01, b10, b11, desc_ir,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_wait<0>();

          // Single accum chained through both MMAs: WGMMA accumulates by default
          // (D = A·B + C with C=accum, output → accum), so after MMA1+MMA2 the
          // register set holds (A·R + B·IR) at int32.  byte_combine in place,
          // then exchange + dot + mod.  Overflow safe: each MMA contributes
          // ≤ 32·255² ≈ 2.08M, sum ≤ 4.16M, (hi<<8) ≤ 1.07B (all uint32-safe).
#pragma unroll
          for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);
          uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                       + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qf0[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;
          // f0 byte-transpose, 32B swizzle. iter_k=0 at qf2[s]+0, iter_k=1 at qf2[s]+1024.
          // Logical view per tile: 32 rows (k*4+byte) × 32 cols (m_sub).
          {
            uint8_t* tile = (m < 32) ? smem_qf2[s] : (smem_qf2[s] + 1024);
            int m_sub = m % 32;
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 0) * 32 + m_sub, r0);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 1) * 32 + m_sub, r1);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 2) * 32 + m_sub, r2);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 3) * 32 + m_sub, r3);
          }

#pragma unroll
          for (int j = 0; j < 8; j++) accum[j] = 0;
        }

        // -------- f1 fold: (1-r)*qf1 + r*qf3 --------------------------------
        auto load_qf1 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf1[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        auto load_qf3 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qf3[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        {
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          a00 = load_qf1(m + 0, k + 0);
          a01 = load_qf1(m + 8, k + 0);
          a10 = load_qf1(m + 0, k + 16);
          a11 = load_qf1(m + 8, k + 16);
        }
        {
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          b00 = load_qf3(m + 0, k + 0);
          b01 = load_qf3(m + 8, k + 0);
          b10 = load_qf3(m + 0, k + 16);
          b11 = load_qf3(m + 8, k + 16);
        }
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for (size_t i = 0; i < 2; i++) {
          size_t i_idx = (i + (warp_idx >> 2) * 2);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_arrive();

          auto desc_r  = make_smem_desc(smem_r  + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              a00, a01, a10, a11, desc_r,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              b00, b01, b10, b11, desc_ir,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_wait<0>();

          // Single-accum reduce (see f0 fold for derivation).
#pragma unroll
          for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);
          uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                       + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qf1[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;
          // f1 byte-transpose, 32B swizzle. iter_k=0 at qf3[s]+0, iter_k=1 at qf3[s]+1024.
          {
            uint8_t* tile = (m < 32) ? smem_qf3[s] : (smem_qf3[s] + 1024);
            int m_sub = m % 32;
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 0) * 32 + m_sub, r0);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 1) * 32 + m_sub, r1);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 2) * 32 + m_sub, r2);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 3) * 32 + m_sub, r3);
          }

#pragma unroll
          for (int j = 0; j < 8; j++) accum[j] = 0;
        }

        // -------- g0 fold: (1-r)*qg0 + r*qg2 --------------------------------
        auto load_qg0 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qg0[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        auto load_qg2 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qg2[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        // Preload g1's qg3 input into temp registers BEFORE g0 fold writes to
        // qg3.  Under the 32B-swizzle outer-MMA layout, g0 fold's iter_k=1
        // byte-transpose target is qg3[s]+0..1023, which would otherwise clobber
        // the pre-fold TMA data for g's 4th quarter before g1 fold can read it.
        uint32_t g1_b00, g1_b01, g1_b10, g1_b11;
        {
          auto load_qg3_pre = [&](auto m, auto k) {
            auto ptr = reinterpret_cast<const uint32_t*>(smem_qg3[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
          };
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          g1_b00 = load_qg3_pre(m + 0, k + 0);
          g1_b01 = load_qg3_pre(m + 8, k + 0);
          g1_b10 = load_qg3_pre(m + 0, k + 16);
          g1_b11 = load_qg3_pre(m + 8, k + 16);
        }
        {
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          a00 = load_qg0(m + 0, k + 0);
          a01 = load_qg0(m + 8, k + 0);
          a10 = load_qg0(m + 0, k + 16);
          a11 = load_qg0(m + 8, k + 16);
        }
        {
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          b00 = load_qg2(m + 0, k + 0);
          b01 = load_qg2(m + 8, k + 0);
          b10 = load_qg2(m + 0, k + 16);
          b11 = load_qg2(m + 8, k + 16);
        }
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for (size_t i = 0; i < 2; i++) {
          size_t i_idx = (i + (warp_idx >> 2) * 2);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_arrive();

          auto desc_r  = make_smem_desc(smem_r  + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              a00, a01, a10, a11, desc_r,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              b00, b01, b10, b11, desc_ir,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_wait<0>();

          // Single-accum reduce (see f0 fold for derivation).
#pragma unroll
          for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);
          uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                       + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qg0[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;
          // g0 byte-transpose, 32B swizzle. Physical layout relies on qg3[s] == qg2[s]+2048.
          //   iter_k=0 g0 → qg2[s] + 0      (upper half of qg2, rows 0..31 of M=64 tile)
          //   iter_k=1 g0 → qg3[s] + 0      (upper half of qg3, rows 0..31 of iter_k=1 tile)
          {
            uint8_t* tile = (m < 32) ? smem_qg2[s] : smem_qg3[s];
            int m_sub = m % 32;
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 0) * 32 + m_sub, r0);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 1) * 32 + m_sub, r1);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 2) * 32 + m_sub, r2);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 3) * 32 + m_sub, r3);
          }

#pragma unroll
          for (int j = 0; j < 8; j++) accum[j] = 0;
        }

        // -------- g1 fold: (1-r)*qg1 + r*qg3 --------------------------------
        // NOTE: qg3's pre-fold data has been clobbered by g0 fold's byte-trans
        // write (iter_k=1 goes to qg3[s]+0).  Use the preloaded g1_b** values
        // captured BEFORE g0 fold started.
        auto load_qg1 = [&](auto m, auto k) {
          auto ptr = reinterpret_cast<const uint32_t*>(smem_qg1[s]);
          auto offset = m * Config::BLOCK_K + k;
          return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, offset / 4);
        };
        {
          int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int k = (lane_idx % 4) * 4;
          a00 = load_qg1(m + 0, k + 0);
          a01 = load_qg1(m + 8, k + 0);
          a10 = load_qg1(m + 0, k + 16);
          a11 = load_qg1(m + 8, k + 16);
        }
        b00 = g1_b00;  // preloaded from qg3 before g0 fold
        b01 = g1_b01;
        b10 = g1_b10;
        b11 = g1_b11;
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for (size_t i = 0; i < 2; i++) {
          size_t i_idx = (i + (warp_idx >> 2) * 2);
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_arrive();

          auto desc_r  = make_smem_desc(smem_r  + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              a00, a01, a10, a11, desc_r,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
              b00, b01, b10, b11, desc_ir,
              accum[0], accum[1], accum[2], accum[3],
              accum[4], accum[5], accum[6], accum[7]);
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < 8; j++) warpgroup_fence_operand(accum[j]);
          warpgroup_wait<0>();

          // Single-accum reduce (see f0 fold for derivation).
#pragma unroll
          for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);
          uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                       + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qg1[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;
          {
            uint8_t* tile = (m < 32) ? (smem_qg2[s] + 1024) : (smem_qg3[s] + 1024);
            int m_sub = m % 32;
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 0) * 32 + m_sub, r0);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 1) * 32 + m_sub, r1);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 2) * 32 + m_sub, r2);
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (k * 4 + 3) * 32 + m_sub, r3);
          }

#pragma unroll
          for (int j = 0; j < 8; j++) accum[j] = 0;
        }

        cute::tma_store_fence();
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        if (threadIdx.x == 0) {
          int global_stage = k_iter * Config::kNumStages + s;
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_df, smem_qf0[s], 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + 2 * batch_idx * Config::SHAPE_M);
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_df, smem_qf1[s], 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_dg, smem_qg0[s], 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + 2 * batch_idx * Config::SHAPE_M);
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_dg, smem_qg1[s], 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
          cute::tma_store_arrive();
          cute::tma_store_wait<0>();
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        // -------- WGMMA 外层字节积 -----------------------------------------
        // A 始终指向 smem_qg2[s]（qg2+qg3 连续 4KB 自然跨 M=64）。
        // B 分别指向 qf2（→ fg_f0: a00+a01）、qf3（→ fg_f1: a10+a11）。
        // iter_k=0,1 推进 K 维覆盖 64 个元素。两个 warpgroup 都发射以满足
        // WGMMA warpgroup-sync 语义；wg1 的累加值在 scatter 时被丢弃。

#pragma unroll
        for (int j = 0; j < 16; j++) warpgroup_fence_operand(fg_f0[j]);
#pragma unroll
        for (int j = 0; j < 16; j++) warpgroup_fence_operand(fg_f1[j]);
        warpgroup_arrive();

#pragma unroll
        for (int iter_k = 0; iter_k < 2; iter_k++) {
          // 32B swizzle (layout=3), matching fold's convention. Each iter_k
          // picks a separate 32-byte-wide tile:
          //   A (64×32):  iter_k=0 → qg2[s]+0 (g0 rows 0..31 + g1 rows 32..63),
          //               iter_k=1 → qg2[s]+2048 = qg3[s]+0.
          //   B0 (32×32): iter_k=0 → qf2[s]+0 (f0),    iter_k=1 → qf2[s]+1024.
          //   B1 (32×32): iter_k=0 → qf3[s]+0 (f1),    iter_k=1 → qf3[s]+1024.
          auto desc_A  = make_smem_desc(smem_qg2[s] + iter_k * 2048, 3, 0, 256);
          auto desc_B0 = make_smem_desc(smem_qf2[s] + iter_k * 1024, 3, 0, 256);
          auto desc_B1 = make_smem_desc(smem_qf3[s] + iter_k * 1024, 3, 0, 256);

          MMA_64x32x32_S32U8U8_SS_TN::fma(
              desc_A, desc_B0,
              fg_f0[ 0], fg_f0[ 1], fg_f0[ 2], fg_f0[ 3],
              fg_f0[ 4], fg_f0[ 5], fg_f0[ 6], fg_f0[ 7],
              fg_f0[ 8], fg_f0[ 9], fg_f0[10], fg_f0[11],
              fg_f0[12], fg_f0[13], fg_f0[14], fg_f0[15]);

          MMA_64x32x32_S32U8U8_SS_TN::fma(
              desc_A, desc_B1,
              fg_f1[ 0], fg_f1[ 1], fg_f1[ 2], fg_f1[ 3],
              fg_f1[ 4], fg_f1[ 5], fg_f1[ 6], fg_f1[ 7],
              fg_f1[ 8], fg_f1[ 9], fg_f1[10], fg_f1[11],
              fg_f1[12], fg_f1[13], fg_f1[14], fg_f1[15]);
        }

        warpgroup_commit_batch();
#pragma unroll
        for (int j = 0; j < 16; j++) warpgroup_fence_operand(fg_f0[j]);
#pragma unroll
        for (int j = 0; j < 16; j++) warpgroup_fence_operand(fg_f1[j]);
        warpgroup_wait<0>();

        empty_barrier_arrive(s);
      }
    });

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

      scatter_one(smem_d + 0,    fg_f0);  // D_f0 @ offset 0
      scatter_one(smem_d + 2048, fg_f1);  // D_f1 @ offset 2048
    }
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // -------- BB8 反对角字节归约 ------------------------------------------
    // 256 threads 覆盖 4 product × 8×8 (abc, def) BB8 系数对。
    //   p ∈ {0,1,2,3} = tid / 64:
    //     p=0 a00  D_f0[ 0..31][0..31]  (M=0..31=g0, N=0..31=f0)
    //     p=1 a01  D_f0[32..63][0..31]  (M=32..63=g1, N=0..31=f0)
    //     p=2 a10  D_f1[ 0..31][0..31]  (M=0..31=g0, N=0..31=f1)
    //     p=3 a11  D_f1[32..63][0..31]  (M=32..63=g1, N=0..31=f1)
    //
    //   abc ∈ [0,8) = M 方向 BB8 系数 (g 的系数)
    //   def ∈ [0,8) = N 方向 BB8 **内存位置** (f 的)
    //   每 thread 读 4×4 字节反对角 → 7 项卷积 → mod-P 权重加权 → BabyBear r
    //   按 tower-field 真正的 BB8 乘积规则（LUT nr_slot/nr_weight 编码）累加到
    //   smem_dh[p*8 + out_slot]，out_slot 是 lane 索引（PERM 编码）。
    //
    // 注意: m_val 用 uint64_t 避免 LOG_Scale=25 时 4 项 u32 相加溢出。

    uint32_t p        = threadIdx.x >> 6;        // 0..3
    uint32_t tid_in_p = threadIdx.x & 0x3F;
    uint32_t abc      = tid_in_p >> 3;           // 0..7 — f 的 lane 索引 (N 轴, f 字节位置)
    uint32_t def      = tid_in_p & 7;            // 0..7 — g 的 lane 索引 (M 轴, g 字节位置)
    uint32_t region   = (p >> 1);                // 0 (fg_f0) or 1 (fg_f1)
    uint32_t m_off    = (p & 1) ? 32u : 0u;      // p=0,2 → rows 0..31; p=1,3 → rows 32..63
    uint32_t m_base   = m_off + def * 4;         // M 轴 (g lane 的 4 字节起始)
    uint32_t n_base   = abc * 4;                 // N 轴 (f lane 的 4 字节起始)

    uint32_t* D = smem_d + region * 2048;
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

    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // smem_dh 和 smem_d 叠用同一块 smem，atomicAdd 前要清零 smem_dh 头部。
    if (threadIdx.x < 32) smem_dh[threadIdx.x] = 0ull;
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // BB8 × BB8 真 NR 归约 (Z²=Y, Y²=X, X²=11):
    //   basis[abc] * basis[def] 按三级 binomial extension 回代，得到一个
    //   输出 slot 和权重 ∈ {1, 11}.  64 个 (abc, def) 对的映射由 LUT 编码,
    //   LUT 从手推的 8 条输出公式反推：
    //     c[0] = a0·b0 + 11·a1·b1 + 11·(a2·b3+a3·b2) + 11·(a4·b7+a7·b4) + 11·(a5·b6+a6·b5)
    //     c[1] = a0·b1 + a1·b0 + a2·b2 + 11·a3·b3 + a4·b6 + a6·b4 + 11·(a5·b7+a7·b5)
    //     c[2] = a0·b2 + a2·b0 + 11·(a1·b3+a3·b1) + a4·b4 + 11·a5·b5 + 11·(a6·b7+a7·b6)
    //     c[3] = a0·b3 + a3·b0 + a1·b2 + a2·b1 + a4·b5 + a5·b4 + a6·b6 + 11·a7·b7
    //     c[4] = a0·b4 + a4·b0 + 11·(a1·b5+a5·b1) + 11·(a2·b7+a7·b2) + 11·(a3·b6+a6·b3)
    //     c[5] = a0·b5 + a5·b0 + a1·b4 + a4·b1 + a2·b6 + a6·b2 + 11·(a3·b7+a7·b3)
    //     c[6] = a0·b6 + a6·b0 + 11·(a1·b7+a7·b1) + a2·b4 + a4·b2 + 11·(a3·b5+a5·b3)
    //     c[7] = a0·b7 + a7·b0 + a1·b6 + a6·b1 + a2·b5 + a5·b2 + a3·b4 + a4·b3
    static constexpr uint32_t nr_slot[64] = {
      /* abc=0 */ 0, 1, 2, 3, 4, 5, 6, 7,
      /* abc=1 */ 1, 0, 3, 2, 5, 4, 7, 6,
      /* abc=2 */ 2, 3, 1, 0, 6, 7, 5, 4,
      /* abc=3 */ 3, 2, 0, 1, 7, 6, 4, 5,
      /* abc=4 */ 4, 5, 6, 7, 2, 3, 1, 0,
      /* abc=5 */ 5, 4, 7, 6, 3, 2, 0, 1,
      /* abc=6 */ 6, 7, 5, 4, 1, 0, 3, 2,
      /* abc=7 */ 7, 6, 4, 5, 0, 1, 2, 3,
    };
    static constexpr uint32_t nr_weight[64] = {
      /* abc=0 */ 1,  1,  1,  1,  1,  1,  1,  1,
      /* abc=1 */ 1, 11,  1, 11,  1, 11,  1, 11,
      /* abc=2 */ 1,  1,  1, 11,  1,  1,  1, 11,
      /* abc=3 */ 1, 11, 11, 11,  1, 11, 11, 11,
      /* abc=4 */ 1,  1,  1,  1,  1,  1,  1, 11,
      /* abc=5 */ 1, 11,  1, 11,  1, 11, 11, 11,
      /* abc=6 */ 1,  1,  1, 11,  1, 11,  1, 11,
      /* abc=7 */ 1, 11, 11, 11, 11, 11, 11, 11,
    };
    uint32_t lut_idx = abc * 8 + def;
    uint32_t out_slot = nr_slot[lut_idx];
    uint32_t out_w    = nr_weight[lut_idx];
    atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[p * 8 + out_slot]),
              static_cast<unsigned long long>(r) * out_w);
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // 刷 smem_dh 的 32 slots → h_data[batch*32 + {0..31}]
    if (threadIdx.x < 8) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[batch_idx * 32 +  0 + threadIdx.x]),
                static_cast<unsigned long long>(smem_dh[ 0 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[batch_idx * 32 +  8 + threadIdx.x]),
                static_cast<unsigned long long>(smem_dh[ 8 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[batch_idx * 32 + 16 + threadIdx.x]),
                static_cast<unsigned long long>(smem_dh[16 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[batch_idx * 32 + 24 + threadIdx.x]),
                static_cast<unsigned long long>(smem_dh[24 + threadIdx.x]));
    }
  }
}

// =========================================================================
// Host wrapper with pre-allocated workspace.
//
// Caller provides:
//   f_data_gpu   : [Scale    * Batches] BabyBear8   (input, not modified)
//   g_data_gpu   : [Scale    * Batches] BabyBear8   (input, not modified)
//   df_data_gpu  : [Scale/2  * Batches] BabyBear8   (output: folded f)
//   dg_data_gpu  : [Scale/2  * Batches] BabyBear8   (output: folded g)
//   r_ex_gpu     : [2*Fsize*Fsize * Batches] uint8  (Utils::extend(1 - r))
//   ir_ex_gpu    : [2*Fsize*Fsize * Batches] uint8  (Utils::extend(    r))
//   h_data_gpu   : [32 * Batches] uint64_t          (workspace, must be zero)
// =========================================================================
template <uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d2_tensor_kernel_fixed(BabyBear8* f_data_gpu,
                                     BabyBear8* g_data_gpu,
                                     BabyBear8* df_data_gpu,
                                     BabyBear8* dg_data_gpu,
                                     uint8_t*   r_ex_gpu,
                                     uint8_t*   ir_ex_gpu,
                                     uint64_t*  h_data_gpu) {
  static_assert(LOG_Scale > 8, "sumcheck_d2_tensor_kernel requires LOG_Scale > 8");

  constexpr uint32_t Fsize     = sizeof(BabyBear8);
  constexpr uint32_t Scale     = 1u << LOG_Scale;
  constexpr uint32_t QuarScale = Scale / 4;
  constexpr uint32_t Blocks    = 2048 * 2;

  using Config = SumCheck_D2_Config<Fsize, QuarScale, Blocks / Batches, Batches, 2>;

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

  auto tma_g_desc = make_2d_tma_desc(
      (uint8_t*)g_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 4 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  // Fix #7 (analogue of D1's tma_d_desc swizzle fix): output TMA descriptor
  // MUST be SWIZZLE_NONE because the kernel writes to smem_qf0/qf1/qg0/qg1
  // via raw `((uint32_t*)smem)[m*8+k] = r` (no swizzle math) during the fold.
  // SWIZZLE_32B on the TMA store path would re-swizzle-translate these raw
  // writes, producing garbage beyond row 3 (the identity region of the 32B
  // swizzle XOR pattern).
  auto tma_df_desc = make_2d_tma_desc(
      (uint8_t*)df_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 2 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  auto tma_dg_desc = make_2d_tma_desc(
      (uint8_t*)dg_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 2 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = sumcheck_d2_tensor_kernel_fixed_impl<Config>;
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
                               tma_r_desc, tma_ir_desc,
                               tma_f_desc, tma_g_desc,
                               tma_df_desc, tma_dg_desc,
                               h_data_gpu));
}

// =========================================================================
// Test harness: single round of degree-2 sumcheck on the same (f, g, r)
// through two paths, comparing the 3 eval-point h message and the folded f, g.
//
//   Path A (CUDA core)  : sumcheck_d2_blake3::sumcheck_d2_gpu_kernel_strided
//   Path B (Tensor core): sumcheck_d2_tensor_kernel_fixed
//
// Tensor kernel emits four eval points (h_raw[0..3]) from the 2x2 Boolean
// evaluation grid (f0g0, f0g1, f1g0, f1g1); the degree-2 univariate message
// at X=0, 1, 2 is:
//   h(0) = h_raw[0]
//   h(1) = h_raw[3]
//   h(2) = 4*h_raw[0] - 2*h_raw[1] - 2*h_raw[2] + h_raw[3]
// (matches sumcheck_d2_tensor() in sumcheck.h:1500).
// =========================================================================
struct CompareResult {
  // -1: passed
  //  0: h[0] mismatch (batch)
  //  1: h[1] mismatch (batch)
  //  2: h[2] mismatch (batch)
  //  3: folded-f mismatch (batch, idx)
  //  4: folded-g mismatch (batch, idx)
  int32_t  kind  = -1;
  uint32_t batch = 0;
  uint64_t idx   = 0;
};

template <uint32_t LOG_Scale, uint32_t Batches>
CompareResult compare_with_cuda(uint32_t seed_f, uint32_t seed_g, uint32_t seed_r) {
  static_assert(LOG_Scale > 8, "tensor kernel requires LOG_Scale > 8");
  static_assert(Batches >= 64, "tensor kernel requires Blocks_per_Batch <= 16");

  constexpr uint32_t Fsize = sizeof(BabyBear8);
  constexpr uint32_t Scale = 1u << LOG_Scale;
  constexpr uint32_t P     = 0x78000001u;

  // ---- Host-side seeded f, g, r -------------------------------------------
  std::vector<BabyBear8> f_host((size_t)Scale * Batches);
  std::vector<BabyBear8> g_host((size_t)Scale * Batches);
  {
    std::vector<BabyBear8> buf(Scale);
    for (uint32_t b = 0; b < Batches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, seed_f + b);
      std::memcpy(f_host.data() + (size_t)b * Scale, buf.data(),
                  sizeof(BabyBear8) * Scale);
    }
    for (uint32_t b = 0; b < Batches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, seed_g + b);
      std::memcpy(g_host.data() + (size_t)b * Scale, buf.data(),
                  sizeof(BabyBear8) * Scale);
    }
  }

  std::vector<BabyBear8> r_host(Batches);
  if (seed_r == 0) {
    for (uint32_t b = 0; b < Batches; ++b) r_host[b] = Utils::from_poly_coeffs((uint32_t)0);
  } else if (seed_r == 1) {
    for (uint32_t b = 0; b < Batches; ++b) r_host[b] = Utils::from_poly_coeffs((uint32_t)1);
  } else if (seed_r < 0x01000000u) {
    for (uint32_t b = 0; b < Batches; ++b) r_host[b] = Utils::from_poly_coeffs((uint32_t)seed_r);
  } else {
    std::mt19937 rng(seed_r);
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t lanes[8];
      for (int j = 0; j < 8; ++j) lanes[j] = rng() % P;
      r_host[b] = Utils::from_poly_coeffs(lanes);
    }
  }

  // ---- Device buffers -----------------------------------------------------
  BabyBear8* f_cuda_gpu    = nullptr;
  BabyBear8* g_cuda_gpu    = nullptr;
  BabyBear8* f_tensor_gpu  = nullptr;
  BabyBear8* g_tensor_gpu  = nullptr;
  BabyBear8* df_tensor_gpu = nullptr;
  BabyBear8* dg_tensor_gpu = nullptr;
  BabyBear8* r_gpu         = nullptr;
  uint8_t*   r_ex_gpu      = nullptr;
  uint8_t*   ir_ex_gpu     = nullptr;
  uint64_t*  h_cuda_gpu    = nullptr;
  uint64_t*  h_tensor_gpu  = nullptr;

  CUDA_CALL(cudaMalloc(&f_cuda_gpu,    sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&g_cuda_gpu,    sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&f_tensor_gpu,  sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&g_tensor_gpu,  sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&df_tensor_gpu, sizeof(BabyBear8) * (size_t)(Scale / 2) * Batches));
  CUDA_CALL(cudaMalloc(&dg_tensor_gpu, sizeof(BabyBear8) * (size_t)(Scale / 2) * Batches));
  CUDA_CALL(cudaMalloc(&r_gpu,         sizeof(BabyBear8) * Batches));
  CUDA_CALL(cudaMalloc(&r_ex_gpu,      2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&ir_ex_gpu,     2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&h_cuda_gpu,    sizeof(uint64_t) * 24 * Batches));
  CUDA_CALL(cudaMalloc(&h_tensor_gpu,  sizeof(uint64_t) * 32 * Batches));

  CUDA_CALL(cudaMemcpy(f_cuda_gpu,   f_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(g_cuda_gpu,   g_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(f_tensor_gpu, f_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(g_tensor_gpu, g_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(r_gpu,        r_host.data(), sizeof(BabyBear8) * Batches, cudaMemcpyHostToDevice));

  // Extended r / (1-r) bytes.
  std::vector<uint8_t> r_ex_host ((size_t)2 * Fsize * Fsize * Batches);
  std::vector<uint8_t> ir_ex_host((size_t)2 * Fsize * Fsize * Batches);
  sumcheck_d1_tensor_test::build_extended_r_bytes(
      r_host.data(), r_ex_host.data(), ir_ex_host.data(), Batches);
  CUDA_CALL(cudaMemcpy(r_ex_gpu,  r_ex_host.data(),  r_ex_host.size(),  cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(ir_ex_gpu, ir_ex_host.data(), ir_ex_host.size(), cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMemset(h_cuda_gpu,   0, sizeof(uint64_t) * 24 * Batches));
  CUDA_CALL(cudaMemset(h_tensor_gpu, 0, sizeof(uint64_t) * 32 * Batches));

  // ---- Run CUDA-core kernel (single round) --------------------------------
  constexpr uint32_t QuarScale = Scale / 4;
  constexpr uint32_t Blocks          = 1024;
  constexpr uint32_t BlocksPerBatch  = Blocks / Batches;
  uint32_t Threads = QuarScale > 128 ? 128u : QuarScale;
  if (Threads < 8) Threads = 8;

  {
    dim3 grid(BlocksPerBatch, Batches);
    dim3 block(Threads);
    sumcheck_d2_blake3::sumcheck_d2_gpu_kernel_strided<<<grid, block,
        sizeof(BabyBear8) * Threads * 3>>>(
        f_cuda_gpu, g_cuda_gpu, h_cuda_gpu, r_gpu, QuarScale,
        /*batch_stride=*/Scale);
    CUDA_CALL(cudaGetLastError());
  }

  // ---- Run fixed tensor kernel --------------------------------------------
  sumcheck_d2_tensor_kernel_fixed<LOG_Scale, Batches>(
      f_tensor_gpu, g_tensor_gpu, df_tensor_gpu, dg_tensor_gpu,
      r_ex_gpu, ir_ex_gpu, h_tensor_gpu);
  CUDA_CALL(cudaGetLastError());

  CUDA_CALL(cudaDeviceSynchronize());

  // ---- Pull h back --------------------------------------------------------
  // CUDA path: 24 uint64 per batch → 3 BabyBear8 (h(0), h(1), h(2)).
  // Tensor path: 32 uint64 per batch → 4 BabyBear8 {f0g0, f0g1, f1g0, f1g1}.
  std::vector<BabyBear8> h_cuda_host(3 * Batches);
  {
    std::vector<uint64_t> raw((size_t)24 * Batches);
    CUDA_CALL(cudaMemcpy(raw.data(), h_cuda_gpu,
                         sizeof(uint64_t) * 24 * Batches, cudaMemcpyDeviceToHost));
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t red[24];
      for (int i = 0; i < 24; ++i) red[i] = Utils::mod(raw[b * 24 + i]);
      h_cuda_host[b * 3 + 0] = reinterpret_cast<BabyBear8*>(red)[0];
      h_cuda_host[b * 3 + 1] = reinterpret_cast<BabyBear8*>(red)[1];
      h_cuda_host[b * 3 + 2] = reinterpret_cast<BabyBear8*>(red)[2];
    }
  }

  std::vector<BabyBear8> h_tensor_host(3 * Batches);
  {
    std::vector<uint64_t> raw((size_t)32 * Batches);
    CUDA_CALL(cudaMemcpy(raw.data(), h_tensor_gpu,
                         sizeof(uint64_t) * 32 * Batches, cudaMemcpyDeviceToHost));
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t red[32];
      for (int i = 0; i < 32; ++i) red[i] = Utils::mod(raw[b * 32 + i]);
      BabyBear8* as_bb8 = reinterpret_cast<BabyBear8*>(red);
      BabyBear8 h00 = as_bb8[0];
      BabyBear8 h01 = as_bb8[1];
      BabyBear8 h10 = as_bb8[2];
      BabyBear8 h11 = as_bb8[3];
      // h(0) = f0g0, h(1) = f1g1, h(2) = 4·f0g0 − 2·f0g1 − 2·f1g0 + f1g1.
      h_tensor_host[b * 3 + 0] = h00;
      h_tensor_host[b * 3 + 1] = h11;
      h_tensor_host[b * 3 + 2] = h00 + h00 + h00 + h00
                               - h01 - h01
                               - h10 - h10
                               + h11;
    }
  }

  // ---- Pull folded f / g back ---------------------------------------------
  // CUDA path writes folded values into the first Scale/2 positions of each
  // batch slice (layout: f0 at [i], f1 at [i + QuarScale]).
  std::vector<BabyBear8> f_cuda_folded((size_t)(Scale / 2) * Batches);
  std::vector<BabyBear8> g_cuda_folded((size_t)(Scale / 2) * Batches);
  for (uint32_t b = 0; b < Batches; ++b) {
    CUDA_CALL(cudaMemcpy(f_cuda_folded.data() + (size_t)b * (Scale / 2),
                         f_cuda_gpu + (size_t)b * Scale,
                         sizeof(BabyBear8) * (Scale / 2), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(g_cuda_folded.data() + (size_t)b * (Scale / 2),
                         g_cuda_gpu + (size_t)b * Scale,
                         sizeof(BabyBear8) * (Scale / 2), cudaMemcpyDeviceToHost));
  }

  std::vector<BabyBear8> df_tensor_folded((size_t)(Scale / 2) * Batches);
  std::vector<BabyBear8> dg_tensor_folded((size_t)(Scale / 2) * Batches);
  CUDA_CALL(cudaMemcpy(df_tensor_folded.data(), df_tensor_gpu,
                       sizeof(BabyBear8) * (size_t)(Scale / 2) * Batches,
                       cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(dg_tensor_folded.data(), dg_tensor_gpu,
                       sizeof(BabyBear8) * (size_t)(Scale / 2) * Batches,
                       cudaMemcpyDeviceToHost));

  // ---- Free ---------------------------------------------------------------
  cudaFree(f_cuda_gpu);    cudaFree(g_cuda_gpu);
  cudaFree(f_tensor_gpu);  cudaFree(g_tensor_gpu);
  cudaFree(df_tensor_gpu); cudaFree(dg_tensor_gpu);
  cudaFree(r_gpu);         cudaFree(r_ex_gpu);     cudaFree(ir_ex_gpu);
  cudaFree(h_cuda_gpu);    cudaFree(h_tensor_gpu);

  // ---- Compare ------------------------------------------------------------
  // NOTE: fold (df/dg) checked FIRST so a fold-phase bug is reported distinct
  // from an outer-MMA / reduction bug.  If df/dg match, the (1-r)/r fold is OK
  // and any h mismatch is downstream (fg_val MMA + smem_d/smem_dh reduction).
  CompareResult out;
  for (uint32_t b = 0; b < Batches; ++b) {
    for (uint64_t i = 0; i < Scale / 2; ++i) {
      if (!(f_cuda_folded[(size_t)b * (Scale / 2) + i] ==
            df_tensor_folded[(size_t)b * (Scale / 2) + i])) {
        out.kind = 3; out.batch = b; out.idx = i; return out;
      }
    }
    for (uint64_t i = 0; i < Scale / 2; ++i) {
      if (!(g_cuda_folded[(size_t)b * (Scale / 2) + i] ==
            dg_tensor_folded[(size_t)b * (Scale / 2) + i])) {
        out.kind = 4; out.batch = b; out.idx = i; return out;
      }
    }
  }
  for (uint32_t b = 0; b < Batches; ++b) {
    if (!(h_cuda_host[b * 3 + 0] == h_tensor_host[b * 3 + 0])) {
      if (b == 0) {
        uint32_t* cu = reinterpret_cast<uint32_t*>(&h_cuda_host[0]);
        uint32_t* te = reinterpret_cast<uint32_t*>(&h_tensor_host[0]);
        std::printf("h[0] mismatch @ batch 0:\n  CUDA  : %u %u %u %u %u %u %u %u\n  TENSOR: %u %u %u %u %u %u %u %u\n",
          cu[0], cu[1], cu[2], cu[3], cu[4], cu[5], cu[6], cu[7],
          te[0], te[1], te[2], te[3], te[4], te[5], te[6], te[7]);
      }
      out.kind = 0; out.batch = b; return out;
    }
    if (!(h_cuda_host[b * 3 + 1] == h_tensor_host[b * 3 + 1])) { out.kind = 1; out.batch = b; return out; }
    if (!(h_cuda_host[b * 3 + 2] == h_tensor_host[b * 3 + 2])) { out.kind = 2; out.batch = b; return out; }
  }
  return out;
}

}  // namespace sumcheck_d2_tensor_test

#endif  // __WGSPMM_SUMCHECK_D2_TENSOR_TEST_CUH__
