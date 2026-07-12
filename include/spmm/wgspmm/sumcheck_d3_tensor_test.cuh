#ifndef __WGSPMM_SUMCHECK_D3_TENSOR_TEST_CUH__
#define __WGSPMM_SUMCHECK_D3_TENSOR_TEST_CUH__

#include <cstdint>
#include <cstring>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d3_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d2_tensor_test.cuh"  // for any shared helpers if needed
#include "utils/basic_utils.h"

namespace sumcheck_d3_tensor_test {

// =========================================================================
// Fixed variant of sumcheck_d3_tensor_kernel (sumcheck.h:1671).
//
// Follows the same fixup strategy as sumcheck_d2_tensor_test (see that file
// for the D2 fix list).  Differences from the D2 version:
//
//   * Six fold phases (f0, f1, g0, g1, m0, m1) in series — same RS-TN MMA
//     pattern per phase, only doubled to cover the m polynomial.
//   * Outer reduction is scalar over the 2×2×2 Boolean corner cube of the
//     three folded polynomials.  For each corner p ∈ {0..7}, a group of 32
//     threads co-sums the triple product Σ_e f_i(e)·g_j(e)·m_k(e) where
//     (i,j,k) are the three bits of p, accumulating in register across all
//     pipeline stages.  After all k_iter × stages finish, each thread
//     atomicAdd's its 8 BabyBear-coefficient partial sums into smem_dh[p*8+lane]
//     (as u64 to avoid overflow); finally smem_dh[0..63] is flushed to
//     h_data[batch*64..batch*64+63].
//   * Host reconstructs the 4-point degree-3 h message from the 8 corner
//     triple-sums exactly as sumcheck_d3_tensor in sumcheck.h does (h[0] = a000,
//     h[1] = a111, h[2] and h[3] are integer linear combinations).
//
// Known remaining issues (kernel may still be buggy — the user explicitly
// requested a first-pass version that compiles even if correctness is
// incomplete):
//   - The scalar outer reduction assumes the fold phases leave folded BB8
//     values at `((uint32_t*)smem_q{f,g,m}{0,1}[s])[m*8+k]` in the plain
//     (non-transposed) layout.  This matches the D2 fold's writeback at
//     sumcheck_d2_tensor_test:332 but has NOT been verified end-to-end.
//   - All 6 fold phases share one `one_fold` lambda; byte-trans target tiles
//     are passed in explicitly (dst_bt_low/high), so f0/f1/g0/m0 stay within
//     q2 while g1/m1 straddle (q2+1024, q3+1024).  qX3 inputs are read live;
//     no preload is needed because g0/m0 writes never reach q3.
//   - No test harness is wired up yet; only the kernel + wrapper exist.
// =========================================================================

template <typename Config>
__global__ void sumcheck_d3_tensor_kernel_fixed_impl(
    const __grid_constant__ CUtensorMap tensor_map_r,
    const __grid_constant__ CUtensorMap tensor_map_ir,
    const __grid_constant__ CUtensorMap tensor_map_f,
    const __grid_constant__ CUtensorMap tensor_map_g,
    const __grid_constant__ CUtensorMap tensor_map_m,
    const __grid_constant__ CUtensorMap tensor_map_df,
    const __grid_constant__ CUtensorMap tensor_map_dg,
    const __grid_constant__ CUtensorMap tensor_map_dm,
    uint64_t* h_data) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx  = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx  = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;  // Fix #1

  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_ir));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_m));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_df));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_dg));
    cute::prefetch_tma_descriptor(reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_dm));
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
  uint8_t* smem_qm0[Config::kNumStages];
  uint8_t* smem_qm1[Config::kNumStages];
  uint8_t* smem_qm2[Config::kNumStages];
  uint8_t* smem_qm3[Config::kNumStages];

  // v2 outer reduction smem regions, dedicated past qX buffers + barriers:
  //   smem_d  — 8KB scatter buffer for WGMMA output (one corner at a time)
  //   smem_dh — 512B (64 u64 corner accumulators) for per-stage atomicAdd
  // Placed after SMEM_BARRIER so they don't conflict with fg byte-trans
  // (qf2/qf3/qg2/qg3) read by the outer WGMMA's B operand.
  uint32_t* smem_d = reinterpret_cast<uint32_t*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE
      + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + Config::SMEM_M_SIZE
      + Config::SMEM_BARRIER_SIZE);
  uint64_t* smem_dh = reinterpret_cast<uint64_t*>(
      reinterpret_cast<uint8_t*>(smem_d) + Config::SMEM_OUTER_D_SIZE);

#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_qf0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 2 * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 3 * Config::SMEM_QF_SIZE_PER_STAGE);

    smem_qg0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 2 * Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 3 * Config::SMEM_QG_SIZE_PER_STAGE);

    smem_qm0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE);
    smem_qm1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE + Config::SMEM_QM_SIZE_PER_STAGE);
    smem_qm2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE + 2 * Config::SMEM_QM_SIZE_PER_STAGE);
    smem_qm3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE + 3 * Config::SMEM_QM_SIZE_PER_STAGE);
  }

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + Config::SMEM_M_SIZE);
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
      empty_barriers[i]->init(Config::kNumTMAMulticast * Config::kNumComputeThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
    (Config::kNumTMAMulticast > 1) ? cutlass::arch::fence_barrier_init() : void();
  }
  (Config::kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

  struct DivisibleK {};
  auto launch_k_iterations = [](const auto& func) {
    for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter)
      func(k_iter, DivisibleK{});
  };

  uint32_t k_grid_idx = blockIdx.x;

  // ============================================================ TMA warp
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

          // f: 4 quarters per batch, stride 4*SHAPE_M.  Fix #3 for all three polynomials.
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 0 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 1 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);

          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 0 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 1 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);

          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 0 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 1 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);

          tx_size += 4 * Config::SMEM_QF_SIZE_PER_STAGE + 4 * Config::SMEM_QG_SIZE_PER_STAGE + 4 * Config::SMEM_QM_SIZE_PER_STAGE;
          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  }
  // =================================================== Compute warps
  else {
    // Single accumulator chained through both RS-TN MMAs per fold sub-block
    // (matches the D2 fix).  WGMMA accumulates by default (D = A·B + C with
    // C=accum, output → accum), so two consecutive MMAs into the same accum
    // produce (A·R + B·IR) at int32 — equivalent to keeping two parallel
    // accums and adding them later, without the doubled register pressure.
    // Critical: do NOT byte-combine between the two MMAs (would clobber
    // accum[2j+1] before MMA2 adds on top).
    uint32_t accum[Config::kNumAccum] = {};

    // v2 outer reduction accumulates per-stage into smem_dh (D2-style), then
    // flushes smem_dh → h_data via atomicAdd per stage.  No per-thread register
    // accumulator needed (unlike v1's `BabyBear8 corner_acc`).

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

    // ---- Macro-like inlined helper: one fold phase (X0 ← (1-r)*qX0 + r*qX2) -------------
    // Reads a* from qX0/qX2 (raw 32B-swizzle tiles), runs two RS-TN MMAs per i_idx,
    // reduces byte-weighted to BabyBear, stores folded r into smem_qX0[s] (plain layout)
    // and byte-transposed form into smem_qX2[s].
    //
    // Pattern is identical for X ∈ {f, g, m} with appropriate smem pointer pair.
    // dst_bt_low/dst_bt_high select the (mm<32)/(mm>=32) tile halves explicitly,
    // so g1/m1 can straddle (q2+1024, q3+1024) while f0/f1/g0/m0 stay within q2.

    // ===== v4 Pre-loop: zero smem_d (33792B, padded) and smem_dh (512B) =====
    // smem_d uses row stride 33 (+1 padding) instead of 32 to break the
    // 8-way bank conflict in scatter/byte-conv access pattern.
    // Total smem_d size: 4 regions × 64 rows × 33 uint32 = 8448 uint32 = 33792 B.
    // 256 threads × 33 cells each = 8448 cells = exact fit.
    {
      const uint32_t base_idx = threadIdx.x * 33;
#pragma unroll
      for (int i = 0; i < 33; i++) smem_d[base_idx + i] = 0u;
      if (threadIdx.x < 64) smem_dh[threadIdx.x] = 0ull;
    }
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // ===== v3 LUTs (BB8 tower-field reduction) =====
    // Declared at kernel-function scope so both the per-stage block (currently
    // unused but kept for symmetry with v2) and the post-loop byte-conv can
    // reference them.  Identical to D2's nr_slot[64] / nr_weight[64].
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

    launch_k_iterations([&](int k_iter, auto /*type*/) {
      constexpr int kNumInnerStages = Config::kNumStages;
#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        // ------------------------------------------------------------------
        // Fold phase helper (inlined as lambda for readability).  `idx`
        // identifies which of the 6 phases we are in, used only to pick the
        // correct smem pointers.
        //
        // Phases:
        //   0: f0 ← (1-r)·qf0 + r·qf2,  write → smem_qf0 (plain) + smem_qf2 (byte-trans)
        //   1: f1 ← (1-r)·qf1 + r·qf3,  write → smem_qf1 (plain) + smem_qf3 (byte-trans)
        //   2: g0 ← (1-r)·qg0 + r·qg2,  write → smem_qg0 (plain) + smem_qg2 (byte-trans)
        //   3: g1 ← (1-r)·qg1 + r·qg3,  write → smem_qg1 (plain) + smem_qg3 (byte-trans)
        //   4: m0 ← (1-r)·qm0 + r·qm2,  write → smem_qm0 (plain) + smem_qm2 (byte-trans)
        //   5: m1 ← (1-r)·qm1 + r·qm3,  write → smem_qm1 (plain) + smem_qm3 (byte-trans)
        // ------------------------------------------------------------------
        auto one_fold = [&](uint8_t* src0, uint8_t* src2,
                            uint8_t* dst_plain,
                            uint8_t* dst_bt_low, uint8_t* dst_bt_high) {
          auto load_src0 = [&](auto mm, auto kk) {
            auto ptr = reinterpret_cast<const uint32_t*>(src0);
            auto off = mm * Config::BLOCK_K + kk;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, off / 4);
          };
          auto load_src2 = [&](auto mm, auto kk) {
            auto ptr = reinterpret_cast<const uint32_t*>(src2);
            auto off = mm * Config::BLOCK_K + kk;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, off / 4);
          };
          uint32_t a00, a01, a10, a11;
          uint32_t b00, b01, b10, b11;
          {
            int mm = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int kk = (lane_idx % 4) * 4;
            a00 = load_src0(mm + 0, kk + 0);
            a01 = load_src0(mm + 8, kk + 0);
            a10 = load_src0(mm + 0, kk + 16);
            a11 = load_src0(mm + 8, kk + 16);
            b00 = load_src2(mm + 0, kk + 0);
            b01 = load_src2(mm + 8, kk + 0);
            b10 = load_src2(mm + 0, kk + 16);
            b11 = load_src2(mm + 8, kk + 16);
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

            // Chained MMAs already accumulated A·R + B·IR into accum.
            // byte-combine in place, then exchange + dot + single mod.
#pragma unroll
            for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
            exchange(accum[0], accum[2], accum[4], accum[6]);
            uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                         + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
            uint32_t r_sum = Utils::mod(val);

            int mm_out = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
            int kk_out = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
            ((uint32_t*)dst_plain)[mm_out * 8 + kk_out] = r_sum;

            // Byte-trans store is OPTIONAL: pass dst_bt_low == nullptr to skip
            // (used for f/g folds in v2 outer reduction — fg byte-trans
            // overwrites qf2/qf3/qg2/qg3 anyway, so f/g's bt output is dead).
            if (dst_bt_low != nullptr) {
              uint8_t r0 =  r_sum        & 0xFF;
              uint8_t r1 = (r_sum >> 8)  & 0xFF;
              uint8_t r2 = (r_sum >> 16) & 0xFF;
              uint8_t r3 = (r_sum >> 24) & 0xFF;
              uint8_t* tile = (mm_out < 32) ? dst_bt_low : dst_bt_high;
              int m_sub = mm_out % 32;
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 0) * 32 + m_sub, r0);
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 1) * 32 + m_sub, r1);
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 2) * 32 + m_sub, r2);
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 3) * 32 + m_sub, r3);
            }

#pragma unroll
            for (int j = 0; j < 8; j++) accum[j] = 0;
          }
        };

        // Variant of one_fold that takes the b operand as preloaded register
        // values (instead of reading from src2 inside).  Used by m1, whose
        // src2 (qm3) is clobbered by m0's straddle high-half write before m1
        // runs — we preload qm3 BEFORE m0 and pass the captured values here.
        auto one_fold_pre_b = [&](uint8_t* src0,
                                  uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11,
                                  uint8_t* dst_plain,
                                  uint8_t* dst_bt_low, uint8_t* dst_bt_high) {
          auto load_src0 = [&](auto mm, auto kk) {
            auto ptr = reinterpret_cast<const uint32_t*>(src0);
            auto off = mm * Config::BLOCK_K + kk;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, off / 4);
          };
          uint32_t a00, a01, a10, a11;
          {
            int mm = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int kk = (lane_idx % 4) * 4;
            a00 = load_src0(mm + 0, kk + 0);
            a01 = load_src0(mm + 8, kk + 0);
            a10 = load_src0(mm + 0, kk + 16);
            a11 = load_src0(mm + 8, kk + 16);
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

#pragma unroll
            for (int j = 0; j < 4; j++) accum[j * 2] += (accum[j * 2 + 1] << 8);
            exchange(accum[0], accum[2], accum[4], accum[6]);
            uint64_t val = (uint64_t)accum[0] * b0 + (uint64_t)accum[2] * b1
                         + (uint64_t)accum[4] * b2 + (uint64_t)accum[6] * b3;
            uint32_t r_sum = Utils::mod(val);

            int mm_out = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
            int kk_out = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
            ((uint32_t*)dst_plain)[mm_out * 8 + kk_out] = r_sum;

            // Byte-trans store is OPTIONAL (see one_fold for rationale).
            if (dst_bt_low != nullptr) {
              uint8_t r0 =  r_sum        & 0xFF;
              uint8_t r1 = (r_sum >> 8)  & 0xFF;
              uint8_t r2 = (r_sum >> 16) & 0xFF;
              uint8_t r3 = (r_sum >> 24) & 0xFF;
              uint8_t* tile = (mm_out < 32) ? dst_bt_low : dst_bt_high;
              int m_sub = mm_out % 32;
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 0) * 32 + m_sub, r0);
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 1) * 32 + m_sub, r1);
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 2) * 32 + m_sub, r2);
              store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(tile, (kk_out * 4 + 3) * 32 + m_sub, r3);
            }

#pragma unroll
            for (int j = 0; j < 8; j++) accum[j] = 0;
          }
        };

        // Fold-output byte-trans layout per polynomial:
        //   f0/f1, g0/g1 — WITHIN qfX/qgX (low/high halves at +0/+1024 of same 2KB tile).
        //                  The fold's f/g byte-trans output is overwritten by the
        //                  v2 outer reduction (which writes fg byte-trans there),
        //                  so the layout choice doesn't affect downstream — within
        //                  is kept for the simpler symmetric design.
        //   m0/m1       — STRADDLE qm2|qm3.  Required for the v2 outer WGMMA, where
        //                  m is the A operand and M=64 spans qm2+qm3 (4KB) via a
        //                  32B-swizzle descriptor with iter_k advancing 2048 bytes.
        //                  RAW hazard: m0's straddle write touches qm3[0..1024),
        //                  which m1 needs as input.  We preload qm3 → register
        //                  tiles BEFORE m0 runs and pass them to m1 via the
        //                  `_pre_b` variant.
        //
        // Combined 4KB view per polynomial (qX2 followed by qX3, physically
        // contiguous):
        //   f:  qf2[0..1024)=f0 low | qf2[1024..2048)=f0 high
        //       qf3[0..1024)=f1 low | qf3[1024..2048)=f1 high
        //   g:  same shape as f.
        //   m:  qm2[0..1024)=m0 rows 0..31 | qm3[0..1024)=m0 rows 32..63
        //       qm2[1024..2048)=m1 rows 0..31 | qm3[1024..2048)=m1 rows 32..63

        // Preload qm3 register tiles BEFORE m0's straddle write clobbers it.
        uint32_t qm3_b00, qm3_b01, qm3_b10, qm3_b11;
        {
          auto load_qm3 = [&](auto mm, auto kk) {
            auto ptr = reinterpret_cast<const uint32_t*>(smem_qm3[s]);
            auto off = mm * Config::BLOCK_K + kk;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(ptr, off / 4);
          };
          int mm = (warp_idx * 16) % 64 + (lane_idx >> 2);
          int kk = (lane_idx % 4) * 4;
          qm3_b00 = load_qm3(mm + 0, kk + 0);
          qm3_b01 = load_qm3(mm + 8, kk + 0);
          qm3_b10 = load_qm3(mm + 0, kk + 16);
          qm3_b11 = load_qm3(mm + 8, kk + 16);
        }

        // f/g folds: SKIP byte-trans output (nullptr).  v2 outer reduction
        // overwrites qf2/qf3/qg2/qg3 with fg byte-trans anyway, so f/g's bt
        // output is dead work — saves ~4 swizzled byte stores per i-iter.
        one_fold(smem_qf0[s], smem_qf2[s], smem_qf0[s], nullptr, nullptr);                  // f0 (no bt)
        one_fold(smem_qf1[s], smem_qf3[s], smem_qf1[s], nullptr, nullptr);                  // f1 (no bt)
        one_fold(smem_qg0[s], smem_qg2[s], smem_qg0[s], nullptr, nullptr);                  // g0 (no bt)
        one_fold(smem_qg1[s], smem_qg3[s], smem_qg1[s], nullptr, nullptr);                  // g1 (no bt)
        // m folds: keep STRADDLE byte-trans (consumed by v2 outer WGMMA A operand).
        one_fold(smem_qm0[s], smem_qm2[s], smem_qm0[s], smem_qm2[s], smem_qm3[s]);          // m0 STRADDLE
        one_fold_pre_b(smem_qm1[s], qm3_b00, qm3_b01, qm3_b10, qm3_b11,
                       smem_qm1[s], smem_qm2[s] + 1024, smem_qm3[s] + 1024);                 // m1 STRADDLE +1024

        // TMA-store folded f0/f1/g0/g1/m0/m1 back to df/dg/dm (SWIZZLE_NONE).
        // Offsets replicate the D3 layout from sumcheck.h:2539-2544 — qf0 at
        // row base, qf1 at row+SHAPE_M, per-batch stride 2*SHAPE_M.  NOTE:
        // the TMA descriptor over-claims df/dg/dm by 4× (per batch it covers
        // rows [2b·SHAPE_M, 2(b+1)·SHAPE_M) but only ~Scale/2 of those rows
        // receive folded data; rest is junk from smem).  Caller must over-
        // allocate df/dg/dm to sizeof(BabyBear8)·2·Scale·Batches bytes and
        // read back using the scattered layout.
        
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
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_dm, smem_qm0[s], 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + 2 * batch_idx * Config::SHAPE_M);
          cute::SM90_TMA_STORE_2D::copy(&tensor_map_dm, smem_qm1[s], 0,
              global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X
              + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
          cute::tma_store_arrive();
          cute::tma_store_wait<0>();
        }
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();


        // -------- Outer reduction (v2: hybrid scalar f·g + tensor (fg)·m) ----
        // Pipeline (per stage):
        //   1. Scalar pre-mult: 4 fg_ij = f_i · g_j (BB8 mul), byte-trans into
        //      qf2/qf3/qg2/qg3 (overwrites fold's now-unused f/g byte-trans).
        //   2. WGMMA × 4: A = m byte-trans (qm2 straddle qm3), B = fg_ij
        //      byte-trans.  Each WGMMA's 64×32 output: rows 0..31 = fg_ij·m_0,
        //      rows 32..63 = fg_ij·m_1.  Outputs held in fgm_acc[4][16] regs.
        //   3. Per w ∈ {0..3}: scatter fgm_acc[w] → smem_d (8KB), then byte-conv
        //      + LUT scatter (D2-style) → smem_dh[corner * 8 + slot].
        //   4. Flush smem_dh → h_data[batch * 64 + 0..63] via atomicAdd.
        //
        // Corner indexing: w encodes (i, j), m_half encodes k.
        //   corner_p_host = i | (j<<1) | (k<<2)
        //   w=0 → fg_00 (i=0, j=0), w=1 → fg_10, w=2 → fg_01, w=3 → fg_11.
        //   m_half ∈ {0,1} = which half of WGMMA output.  Final:
        //   corner_p = w + 4 * m_half.
        //
        // BB8 byte-conv weights and nr_slot/nr_weight LUT are declared at
        // kernel-function scope (see above launch_k_iterations) for v3.

        // ===== Step 1: scalar f·g pre-mult + byte-trans into qf2/qf3/qg2/qg3 =====
        {
          const uint32_t tid_p2    = threadIdx.x >> 6;       // 0..3 → (i,j) pair
          const uint32_t tid_in_p2 = threadIdx.x & 63;       // 0..63 → row
          const uint32_t i_bit = tid_p2 & 1u;
          const uint32_t j_bit = (tid_p2 >> 1) & 1u;

          const BabyBear8* f_src = reinterpret_cast<const BabyBear8*>(
              i_bit ? smem_qf1[s] : smem_qf0[s]);
          const BabyBear8* g_src = reinterpret_cast<const BabyBear8*>(
              j_bit ? smem_qg1[s] : smem_qg0[s]);
          uint8_t* fg_dst = nullptr;
          if      (tid_p2 == 0) fg_dst = smem_qf2[s];        // fg_00
          else if (tid_p2 == 1) fg_dst = smem_qf3[s];        // fg_10
          else if (tid_p2 == 2) fg_dst = smem_qg2[s];        // fg_01
          else                  fg_dst = smem_qg3[s];        // fg_11

          BabyBear8 fg = Utils::mul(f_src[tid_in_p2], g_src[tid_in_p2]);

          const uint32_t* coefs = reinterpret_cast<const uint32_t*>(&fg);
          const uint32_t m_sub = tid_in_p2 & 31u;
          uint8_t* tile = (tid_in_p2 < 32) ? fg_dst : (fg_dst + 1024);
#pragma unroll
          for (int coef_idx = 0; coef_idx < 8; coef_idx++) {
            uint32_t c = coefs[coef_idx];
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                tile, (coef_idx * 4 + 0) * 32 + m_sub, (uint8_t)( c        & 0xFF));
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                tile, (coef_idx * 4 + 1) * 32 + m_sub, (uint8_t)((c >> 8)  & 0xFF));
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                tile, (coef_idx * 4 + 2) * 32 + m_sub, (uint8_t)((c >> 16) & 0xFF));
            store_smem_swizzle<uint8_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                tile, (coef_idx * 4 + 3) * 32 + m_sub, (uint8_t)((c >> 24) & 0xFF));
          }
        }
        cute::tma_store_fence();
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        // ===== v3 Step 2: warpgroup-specialized WGMMA + additive scatter =====
        // 4 WGMMA outputs (one per (i,j) fg pair) split across 2 warpgroups:
        //   warpgroup 0 (warp_idx >> 2 == 0): w ∈ {0, 1} → fg_00, fg_10
        //   warpgroup 1 (warp_idx >> 2 == 1): w ∈ {2, 3} → fg_01, fg_11
        // Tensor cores run both warpgroups' WGMMAs in parallel; no wasted ops.
        // Scatter uses `+=` to accumulate across stages — smem_d persists.
        const uint32_t wg         = warp_idx >> 2;       // 0 or 1
        const uint32_t warp_in_wg = warp_idx & 3u;       // 0..3 within warpgroup
        uint8_t* fg_buffers[4] = { smem_qf2[s], smem_qf3[s], smem_qg2[s], smem_qg3[s] };

#pragma unroll
        for (int w_local = 0; w_local < 2; w_local++) {
          const int w = (int)wg * 2 + w_local;   // wg=0: w∈{0,1}; wg=1: w∈{2,3}
          uint32_t fgm_acc[16] = {};
#pragma unroll
          for (int j = 0; j < 16; j++) warpgroup_fence_operand(fgm_acc[j]);
          warpgroup_arrive();
#pragma unroll
          for (int iter_k = 0; iter_k < 2; iter_k++) {
            auto desc_A = make_smem_desc(smem_qm2[s] + iter_k * 2048, 3, 0, 256);
            auto desc_B = make_smem_desc(fg_buffers[w] + iter_k * 1024, 3, 0, 256);
            MMA_64x32x32_S32U8U8_SS_TN::fma(
                desc_A, desc_B,
                fgm_acc[ 0], fgm_acc[ 1], fgm_acc[ 2], fgm_acc[ 3],
                fgm_acc[ 4], fgm_acc[ 5], fgm_acc[ 6], fgm_acc[ 7],
                fgm_acc[ 8], fgm_acc[ 9], fgm_acc[10], fgm_acc[11],
                fgm_acc[12], fgm_acc[13], fgm_acc[14], fgm_acc[15]);
          }
          warpgroup_commit_batch();
#pragma unroll
          for (int j = 0; j < 16; j++) warpgroup_fence_operand(fgm_acc[j]);
          warpgroup_wait<0>();

          // Additive scatter to smem_d[w * 2112 uint32 region].  row_base uses
          // warp_in_wg (0..3) so both warpgroups map to row_base ∈ [0, 64).
          // Each w writes a disjoint padded region (64 × 33 uint32 = 2112).
          //
          // v4: row stride 33 (= 32 + 1 padding uint32) instead of 32.
          // gcd(33, 32) = 1, so consecutive rows' bank assignments shift by 1
          // (since 33 mod 32 = 1).  Breaks the 8-way bank conflict that occurs
          // with stride 32 (where every row hits the same bank set {0,2,4,6}).
          uint32_t* dst = smem_d + w * 2112;
          int row_base = (int)warp_in_wg * 16 + (lane_idx >> 2);
          int col_base = (lane_idx & 3) * 2;
          dst[(row_base    ) * 33 + col_base +  0] += fgm_acc[ 0];
          dst[(row_base    ) * 33 + col_base +  1] += fgm_acc[ 1];
          dst[(row_base + 8) * 33 + col_base +  0] += fgm_acc[ 2];
          dst[(row_base + 8) * 33 + col_base +  1] += fgm_acc[ 3];
          dst[(row_base    ) * 33 + col_base +  8] += fgm_acc[ 4];
          dst[(row_base    ) * 33 + col_base +  9] += fgm_acc[ 5];
          dst[(row_base + 8) * 33 + col_base +  8] += fgm_acc[ 6];
          dst[(row_base + 8) * 33 + col_base +  9] += fgm_acc[ 7];
          dst[(row_base    ) * 33 + col_base + 16] += fgm_acc[ 8];
          dst[(row_base    ) * 33 + col_base + 17] += fgm_acc[ 9];
          dst[(row_base + 8) * 33 + col_base + 16] += fgm_acc[10];
          dst[(row_base + 8) * 33 + col_base + 17] += fgm_acc[11];
          dst[(row_base    ) * 33 + col_base + 24] += fgm_acc[12];
          dst[(row_base    ) * 33 + col_base + 25] += fgm_acc[13];
          dst[(row_base + 8) * 33 + col_base + 24] += fgm_acc[14];
          dst[(row_base + 8) * 33 + col_base + 25] += fgm_acc[15];
        }
        // v3 per-stage byte-conv + flush 已移到 launch_k_iterations 外面。
        // 这里只需要一次 sync 确保 scatter 对下个 stage 的 Step 1 可见
        // （Step 1 写 qf2/qf3/qg2/qg3，与 smem_d 区域无重叠，所以这个 sync
        // 主要为 fold 阶段的 NamedBarrier 协议提供有序性）。
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        empty_barrier_arrive(s);
      }
    });

    // ===== v3 Post-loop Step 3: byte-conv + LUT scatter on accumulated smem_d =====
    // After all stages done, smem_d holds Σ_stages WGMMA byte-product outputs
    // (4 corners × 64×32 cells = 32KB).  Byte-conv is linear → equivalent to
    // running per-stage and summing the BabyBear r's.
    // 256 threads × 2 m_half sub-rounds covers 4 WGMMA outputs × 2 m_halves
    // × 64 (abc, def) pairs = 512 tasks total.
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
    for (int m_half = 0; m_half < 2; m_half++) {
      const uint32_t p          = threadIdx.x >> 6;      // 0..3 = w (WGMMA output)
      const uint32_t tid_in_p   = threadIdx.x & 63u;
      const uint32_t abc        = tid_in_p >> 3;         // 0..7 (N-axis = fg coef)
      const uint32_t def        = tid_in_p & 7u;         // 0..7 (M-axis = m coef)
      const uint32_t m_off      = (uint32_t)m_half * 32u;
      const uint32_t m_base     = m_off + def * 4u;
      const uint32_t n_base     = abc * 4u;

      // v4: row stride 33 (padded) matches scatter's padded layout.
      const uint32_t* D = smem_d + p * 2112;

      uint64_t m_val[7];
      m_val[0] = (uint64_t)D[(m_base    ) * 33 + n_base    ];
      m_val[1] = (uint64_t)D[(m_base    ) * 33 + n_base + 1]
               + (uint64_t)D[(m_base + 1) * 33 + n_base    ];
      m_val[2] = (uint64_t)D[(m_base    ) * 33 + n_base + 2]
               + (uint64_t)D[(m_base + 1) * 33 + n_base + 1]
               + (uint64_t)D[(m_base + 2) * 33 + n_base    ];
      m_val[3] = (uint64_t)D[(m_base    ) * 33 + n_base + 3]
               + (uint64_t)D[(m_base + 1) * 33 + n_base + 2]
               + (uint64_t)D[(m_base + 2) * 33 + n_base + 1]
               + (uint64_t)D[(m_base + 3) * 33 + n_base    ];
      m_val[4] = (uint64_t)D[(m_base + 1) * 33 + n_base + 3]
               + (uint64_t)D[(m_base + 2) * 33 + n_base + 2]
               + (uint64_t)D[(m_base + 3) * 33 + n_base + 1];
      m_val[5] = (uint64_t)D[(m_base + 2) * 33 + n_base + 3]
               + (uint64_t)D[(m_base + 3) * 33 + n_base + 2];
      m_val[6] = (uint64_t)D[(m_base + 3) * 33 + n_base + 3];

      uint64_t val = m_val[0] * 1ull
                   + m_val[1] * 0x100ull
                   + m_val[2] * 0x10000ull
                   + m_val[3] * 0x1000000ull
                   + m_val[4] * 0xFFFFFFEull
                   + m_val[5] * 0xFFFFDDEull
                   + m_val[6] * 0xFFDDDDEull;
      uint32_t r = Utils::mod(val);

      const uint32_t lut_idx  = abc * 8 + def;
      const uint32_t out_slot = nr_slot[lut_idx];
      const uint32_t out_w    = nr_weight[lut_idx];
      const uint32_t corner_p = p + 4u * (uint32_t)m_half;
      atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[corner_p * 8 + out_slot]),
                static_cast<unsigned long long>(r) * out_w);
    }
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // ===== v3 Post-loop Step 4: flush smem_dh → h_data (once per kernel) =====
    if (threadIdx.x < 64) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[batch_idx * 64 + threadIdx.x]),
                static_cast<unsigned long long>(smem_dh[threadIdx.x]));
    }
  }
}

// =========================================================================
// Host wrapper — pre-allocated workspace contract.
//
//   f_data_gpu   : [Scale    * Batches] BabyBear8   (input, may be overwritten)
//   g_data_gpu   : [Scale    * Batches] BabyBear8   (input, may be overwritten)
//   m_data_gpu   : [Scale    * Batches] BabyBear8   (input, may be overwritten)
//   df_data_gpu  : [Scale/2  * Batches] BabyBear8   (output, currently unused)
//   dg_data_gpu  : [Scale/2  * Batches] BabyBear8   (output, currently unused)
//   dm_data_gpu  : [Scale/2  * Batches] BabyBear8   (output, currently unused)
//   r_ex_gpu     : [2*Fsize*Fsize * Batches] uint8  (pre-extended r)
//   ir_ex_gpu    : [2*Fsize*Fsize * Batches] uint8  (pre-extended 1-r)
//   h_data_gpu   : [64 * Batches] uint64_t          (workspace, must be zero)
// =========================================================================
template <uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d3_tensor_kernel_fixed(BabyBear8* f_data_gpu,
                                     BabyBear8* g_data_gpu,
                                     BabyBear8* m_data_gpu,
                                     BabyBear8* df_data_gpu,
                                     BabyBear8* dg_data_gpu,
                                     BabyBear8* dm_data_gpu,
                                     uint8_t*   r_ex_gpu,
                                     uint8_t*   ir_ex_gpu,
                                     uint64_t*  h_data_gpu) {
  static_assert(LOG_Scale > 8, "sumcheck_d3_tensor_kernel requires LOG_Scale > 8");

  constexpr uint32_t Fsize     = sizeof(BabyBear8);
  constexpr uint32_t Scale     = 1u << LOG_Scale;
  constexpr uint32_t QuarScale = Scale / 4;
  constexpr uint32_t Blocks    = 2048 * 2;

  using Config = SumCheck_D3_Config<Fsize, QuarScale, Blocks / Batches, Batches, 2>;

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

  auto tma_m_desc = make_2d_tma_desc(
      (uint8_t*)m_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 4 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  // Output TMA descriptors — SWIZZLE_NONE to match the fold's raw writeback
  // layout (see D2 fix #7).  Currently unused since the scalar outer reduction
  // doesn't need to TMA-store folded values; kept for future wiring.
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
  auto tma_dm_desc = make_2d_tma_desc(
      (uint8_t*)dm_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 2 * Batches, Config::SHAPE_K,
      Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = sumcheck_d3_tensor_kernel_fixed_impl<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

  cudaLaunchConfig_t config;
  config.gridDim          = grid_dim;
  config.blockDim         = block_dim;
  config.dynamicSmemBytes = Config::SMEM_SIZE;
  config.stream           = nullptr;

  cudaLaunchAttribute attr;
  attr.id             = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {1, 1, 1};
  config.attrs        = &attr;
  config.numAttrs     = 1;

  CUDA_CALL(cudaLaunchKernelEx(&config, kernel,
                               tma_r_desc, tma_ir_desc,
                               tma_f_desc, tma_g_desc, tma_m_desc,
                               tma_df_desc, tma_dg_desc, tma_dm_desc,
                               h_data_gpu));
}

// Reduce the tensor kernel's 64 u64/batch output (8 Boolean corners a_ijk ×
// 8 BabyBear lanes) to the 4-point univariate h message (h(0..3)), applying
// the same linear combination used in compare_with_cuda / the D3 paper.
//   corner 0 = a000, 1 = a100, 2 = a010, 3 = a110,
//   corner 4 = a001, 5 = a101, 6 = a011, 7 = a111
//   h(0) = a000
//   h(1) = a111
//   h(2) = 8·a000 − 4·(a001+a010+a100) + 2·(a011+a101+a110) −   a111
//   h(3) = −  a000 + 2·(a001+a010+a100) − 4·(a011+a101+a110) + 8·a111
__global__ void reduce_corners_to_bb8_kernel(const uint64_t* h_data /* [64 * Batches] */,
                                              BabyBear8*      h_msg  /* [4 * Batches] */,
                                              uint32_t        batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;

    uint32_t red[64];
    for (int i = 0; i < 64; ++i) red[i] = Utils::mod(h_data[b * 64 + i]);
    BabyBear8* corners = reinterpret_cast<BabyBear8*>(red);
    BabyBear8 a000 = corners[0], a100 = corners[1], a010 = corners[2], a110 = corners[3];
    BabyBear8 a001 = corners[4], a101 = corners[5], a011 = corners[6], a111 = corners[7];
    BabyBear8 S1 = a100 + a010 + a001;  // weight-1 corners
    BabyBear8 S2 = a110 + a101 + a011;  // weight-2 corners

    h_msg[b * 4 + 0] = a000;
    h_msg[b * 4 + 1] = a111;
    h_msg[b * 4 + 2] = a000 + a000 + a000 + a000 + a000 + a000 + a000 + a000
                     - S1 - S1 - S1 - S1
                     + S2 + S2
                     - a111;
    h_msg[b * 4 + 3] = a111 + a111 + a111 + a111 + a111 + a111 + a111 + a111
                     - S2 - S2 - S2 - S2
                     + S1 + S1
                     - a000;
}

// =========================================================================
// Test harness: single round of degree-3 sumcheck on the same (f, g, m, r)
// through two paths; compares the 4 eval-point h message and the folded f,
// g, m.  Modelled after sumcheck_d2_tensor_test::compare_with_cuda.
//
//   Path A (CUDA core)  : sumcheck_d3_blake3::sumcheck_d3_gpu_kernel_strided
//   Path B (Tensor core): sumcheck_d3_tensor_kernel_fixed
//
// Tensor kernel emits 8 corner products a_ijk (i,j,k ∈ {0,1}) of
// (f0 or f1)·(g0 or g1)·(m0 or m1) per batch.  Host combines them into the
// 4 univariate eval points at X=0, 1, 2, -1:
//   h(0)  =  a000
//   h(1)  =  a111
//   h(2)  =  8·a000 − 4·(a001+a010+a100) + 2·(a011+a101+a110) −   a111
//   h(3)  = −  a000 + 2·(a001+a010+a100) − 4·(a011+a101+a110) + 8·a111
// (the expansion of f(X)·g(X)·m(X) at X=2 and X=−1 using f(X)=(1−X)f0+X f1.)
// =========================================================================
struct CompareResult {
  // -1: passed
  //  0: h[0] mismatch (batch)
  //  1: h[1] mismatch (batch)
  //  2: h[2] mismatch (batch)
  //  3: h[3] mismatch (batch)
  //  4: folded-f mismatch (batch, idx)
  //  5: folded-g mismatch (batch, idx)
  //  6: folded-m mismatch (batch, idx)
  int32_t  kind  = -1;
  uint32_t batch = 0;
  uint64_t idx   = 0;
};

template <uint32_t LOG_Scale, uint32_t Batches>
CompareResult compare_with_cuda(uint32_t seed_f, uint32_t seed_g, uint32_t seed_m, uint32_t seed_r) {
  static_assert(LOG_Scale > 8,  "tensor kernel requires LOG_Scale > 8");
  static_assert(Batches >= 64,  "tensor kernel requires Blocks_per_Batch <= 16");

  constexpr uint32_t Fsize     = sizeof(BabyBear8);
  constexpr uint32_t Scale     = 1u << LOG_Scale;
  constexpr uint32_t QuarScale = Scale / 4;
  constexpr uint32_t P         = 0x78000001u;

  // ---- Host-side seeded f, g, m, r ----------------------------------------
  std::vector<BabyBear8> f_host((size_t)Scale * Batches);
  std::vector<BabyBear8> g_host((size_t)Scale * Batches);
  std::vector<BabyBear8> m_host((size_t)Scale * Batches);
  {
    std::vector<BabyBear8> buf(Scale);
    for (uint32_t b = 0; b < Batches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, seed_f + b);
      std::memcpy(f_host.data() + (size_t)b * Scale, buf.data(), sizeof(BabyBear8) * Scale);
    }
    for (uint32_t b = 0; b < Batches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, seed_g + b);
      std::memcpy(g_host.data() + (size_t)b * Scale, buf.data(), sizeof(BabyBear8) * Scale);
    }
    for (uint32_t b = 0; b < Batches; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale, seed_m + b);
      std::memcpy(m_host.data() + (size_t)b * Scale, buf.data(), sizeof(BabyBear8) * Scale);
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
  // df/dg/dm are over-allocated to match the TMA descriptor's view of the
  // output buffer (see TMA store comment in the kernel).  Total allocation:
  // sizeof(BabyBear8) * 2 * Scale * Batches.
  BabyBear8 *f_cuda_gpu=nullptr, *g_cuda_gpu=nullptr, *m_cuda_gpu=nullptr;
  BabyBear8 *f_tensor_gpu=nullptr, *g_tensor_gpu=nullptr, *m_tensor_gpu=nullptr;
  BabyBear8 *df_gpu=nullptr, *dg_gpu=nullptr, *dm_gpu=nullptr;
  BabyBear8 *r_gpu=nullptr;
  uint8_t   *r_ex_gpu=nullptr, *ir_ex_gpu=nullptr;
  uint64_t  *h_cuda_gpu=nullptr, *h_tensor_gpu=nullptr;

  CUDA_CALL(cudaMalloc(&f_cuda_gpu,    sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&g_cuda_gpu,    sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&m_cuda_gpu,    sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&f_tensor_gpu,  sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&g_tensor_gpu,  sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&m_tensor_gpu,  sizeof(BabyBear8) * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&df_gpu,        sizeof(BabyBear8) * 2 * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&dg_gpu,        sizeof(BabyBear8) * 2 * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&dm_gpu,        sizeof(BabyBear8) * 2 * (size_t)Scale * Batches));
  CUDA_CALL(cudaMalloc(&r_gpu,         sizeof(BabyBear8) * Batches));
  CUDA_CALL(cudaMalloc(&r_ex_gpu,      2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&ir_ex_gpu,     2 * Fsize * Fsize * Batches));
  CUDA_CALL(cudaMalloc(&h_cuda_gpu,    sizeof(uint64_t) * 32 * Batches));
  CUDA_CALL(cudaMalloc(&h_tensor_gpu,  sizeof(uint64_t) * 64 * Batches));

  CUDA_CALL(cudaMemcpy(f_cuda_gpu,   f_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(g_cuda_gpu,   g_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(m_cuda_gpu,   m_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(f_tensor_gpu, f_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(g_tensor_gpu, g_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(m_tensor_gpu, m_host.data(), sizeof(BabyBear8) * (size_t)Scale * Batches, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(r_gpu,        r_host.data(), sizeof(BabyBear8) * Batches, cudaMemcpyHostToDevice));

  std::vector<uint8_t> r_ex_host ((size_t)2 * Fsize * Fsize * Batches);
  std::vector<uint8_t> ir_ex_host((size_t)2 * Fsize * Fsize * Batches);
  sumcheck_d1_tensor_test::build_extended_r_bytes(
      r_host.data(), r_ex_host.data(), ir_ex_host.data(), Batches);
  CUDA_CALL(cudaMemcpy(r_ex_gpu,  r_ex_host.data(),  r_ex_host.size(),  cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(ir_ex_gpu, ir_ex_host.data(), ir_ex_host.size(), cudaMemcpyHostToDevice));

  CUDA_CALL(cudaMemset(h_cuda_gpu,   0, sizeof(uint64_t) * 32 * Batches));
  CUDA_CALL(cudaMemset(h_tensor_gpu, 0, sizeof(uint64_t) * 64 * Batches));
  CUDA_CALL(cudaMemset(df_gpu, 0, sizeof(BabyBear8) * 2 * (size_t)Scale * Batches));
  CUDA_CALL(cudaMemset(dg_gpu, 0, sizeof(BabyBear8) * 2 * (size_t)Scale * Batches));
  CUDA_CALL(cudaMemset(dm_gpu, 0, sizeof(BabyBear8) * 2 * (size_t)Scale * Batches));

  // ---- Path A: CUDA-core D3 strided kernel --------------------------------
  constexpr uint32_t Blocks         = 1024;
  constexpr uint32_t BlocksPerBatch = Blocks / Batches;
  uint32_t Threads = QuarScale > 128 ? 128u : QuarScale;
  if (Threads < 8) Threads = 8;
  {
    dim3 grid(BlocksPerBatch, Batches);
    dim3 block(Threads);
    sumcheck_d3_blake3::sumcheck_d3_gpu_kernel_strided<<<grid, block,
        sizeof(BabyBear8) * Threads * 4>>>(
        f_cuda_gpu, g_cuda_gpu, m_cuda_gpu, h_cuda_gpu, r_gpu, QuarScale,
        /*batch_stride=*/Scale);
    CUDA_CALL(cudaGetLastError());
  }

  // ---- Path B: fixed tensor kernel ----------------------------------------
  sumcheck_d3_tensor_kernel_fixed<LOG_Scale, Batches>(
      f_tensor_gpu, g_tensor_gpu, m_tensor_gpu,
      df_gpu, dg_gpu, dm_gpu,
      r_ex_gpu, ir_ex_gpu, h_tensor_gpu);
  CUDA_CALL(cudaGetLastError());

  CUDA_CALL(cudaDeviceSynchronize());

  // ---- Pull h back --------------------------------------------------------
  // CUDA path: 32 uint64 per batch → 4 BabyBear8 (h(0), h(1), h(2), h(3)).
  std::vector<BabyBear8> h_cuda_host(4 * Batches);
  {
    std::vector<uint64_t> raw((size_t)32 * Batches);
    CUDA_CALL(cudaMemcpy(raw.data(), h_cuda_gpu,
                         sizeof(uint64_t) * 32 * Batches, cudaMemcpyDeviceToHost));
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t red[32];
      for (int i = 0; i < 32; ++i) red[i] = Utils::mod(raw[b * 32 + i]);
      BabyBear8* as_bb8 = reinterpret_cast<BabyBear8*>(red);
      h_cuda_host[b * 4 + 0] = as_bb8[0];
      h_cuda_host[b * 4 + 1] = as_bb8[1];
      h_cuda_host[b * 4 + 2] = as_bb8[2];
      h_cuda_host[b * 4 + 3] = as_bb8[3];
    }
  }

  // Tensor path: 64 uint64 per batch → 8 BabyBear8 corners a_ijk, combined.
  std::vector<BabyBear8> h_tensor_host(4 * Batches);
  {
    std::vector<uint64_t> raw((size_t)64 * Batches);
    CUDA_CALL(cudaMemcpy(raw.data(), h_tensor_gpu,
                         sizeof(uint64_t) * 64 * Batches, cudaMemcpyDeviceToHost));
    for (uint32_t b = 0; b < Batches; ++b) {
      uint32_t red[64];
      for (int i = 0; i < 64; ++i) red[i] = Utils::mod(raw[b * 64 + i]);
      BabyBear8* corners = reinterpret_cast<BabyBear8*>(red);
      // corners[p] with p = i | (j<<1) | (k<<2), per kernel's warp_idx → corner map
      BabyBear8 a000 = corners[0];
      BabyBear8 a100 = corners[1];
      BabyBear8 a010 = corners[2];
      BabyBear8 a110 = corners[3];
      BabyBear8 a001 = corners[4];
      BabyBear8 a101 = corners[5];
      BabyBear8 a011 = corners[6];
      BabyBear8 a111 = corners[7];
      BabyBear8 S1 = a100 + a010 + a001;  // (i,j,k) with exactly one 1
      BabyBear8 S2 = a110 + a101 + a011;  // exactly two 1s
      h_tensor_host[b * 4 + 0] = a000;
      h_tensor_host[b * 4 + 1] = a111;
      h_tensor_host[b * 4 + 2] = a000 + a000 + a000 + a000 + a000 + a000 + a000 + a000
                               - S1 - S1 - S1 - S1
                               + S2 + S2
                               - a111;
      h_tensor_host[b * 4 + 3] = a111 + a111 + a111 + a111 + a111 + a111 + a111 + a111
                               - S2 - S2 - S2 - S2
                               + S1 + S1
                               - a000;
    }
  }

  // ---- Pull folded f/g/m back ---------------------------------------------
  // CUDA path: in-place, per batch [0..QuarScale) = f0, [QuarScale..2·QuarScale) = f1.
  std::vector<BabyBear8> f_cuda_folded((size_t)(Scale / 2) * Batches);
  std::vector<BabyBear8> g_cuda_folded((size_t)(Scale / 2) * Batches);
  std::vector<BabyBear8> m_cuda_folded((size_t)(Scale / 2) * Batches);
  for (uint32_t b = 0; b < Batches; ++b) {
    CUDA_CALL(cudaMemcpy(f_cuda_folded.data() + (size_t)b * (Scale / 2),
                         f_cuda_gpu + (size_t)b * Scale,
                         sizeof(BabyBear8) * (Scale / 2), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(g_cuda_folded.data() + (size_t)b * (Scale / 2),
                         g_cuda_gpu + (size_t)b * Scale,
                         sizeof(BabyBear8) * (Scale / 2), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(m_cuda_folded.data() + (size_t)b * (Scale / 2),
                         m_cuda_gpu + (size_t)b * Scale,
                         sizeof(BabyBear8) * (Scale / 2), cudaMemcpyDeviceToHost));
  }

  // Tensor path: df/dg/dm hold the TMA-stored folds in the scattered layout
  // described by the kernel's store offsets.  For each batch b, per k_grid_idx
  // kgx ∈ [0, GRID_DIM_X), the first valid_per_tile rows at address
  //   base_q0 = 2·b·SHAPE_M + kgx · (SHAPE_M/GRID_DIM_X)          for qf0
  //   base_q1 = 2·b·SHAPE_M + SHAPE_M + kgx · (SHAPE_M/GRID_DIM_X) for qf1
  // (in row-of-32-bytes, each row is one BabyBear8).
  using Config = SumCheck_D3_Config<Fsize, QuarScale, 4096u / Batches, Batches, 2>;
  constexpr uint32_t SM      = Config::SHAPE_M;
  constexpr uint32_t GX      = Config::GRID_DIM_X;
  constexpr uint32_t slice   = SM / GX;                       // rows per kgx in TMA addr space
  constexpr uint32_t valid   = QuarScale / GX;                // valid rows per kgx per quarter

  std::vector<BabyBear8> df_host(2ull * SM * Batches);
  std::vector<BabyBear8> dg_host(2ull * SM * Batches);
  std::vector<BabyBear8> dm_host(2ull * SM * Batches);
  CUDA_CALL(cudaMemcpy(df_host.data(), df_gpu, sizeof(BabyBear8) * 2ull * SM * Batches, cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(dg_host.data(), dg_gpu, sizeof(BabyBear8) * 2ull * SM * Batches, cudaMemcpyDeviceToHost));
  CUDA_CALL(cudaMemcpy(dm_host.data(), dm_gpu, sizeof(BabyBear8) * 2ull * SM * Batches, cudaMemcpyDeviceToHost));

  auto extract = [&](const std::vector<BabyBear8>& src, std::vector<BabyBear8>& out) {
    out.assign((size_t)(Scale / 2) * Batches, BabyBear8{});
    for (uint32_t b = 0; b < Batches; ++b) {
      for (uint32_t kgx = 0; kgx < GX; ++kgx) {
        uint64_t dst_base_q0 = (uint64_t)b * (Scale / 2) + (uint64_t)kgx * valid;
        uint64_t dst_base_q1 = dst_base_q0 + QuarScale;
        uint64_t src_base_q0 = 2ull * b * SM + (uint64_t)kgx * slice;
        uint64_t src_base_q1 = src_base_q0 + SM;
        for (uint32_t i = 0; i < valid; ++i) {
          out[dst_base_q0 + i] = src[src_base_q0 + i];
          out[dst_base_q1 + i] = src[src_base_q1 + i];
        }
      }
    }
  };
  std::vector<BabyBear8> df_folded, dg_folded, dm_folded;
  extract(df_host, df_folded);
  extract(dg_host, dg_folded);
  extract(dm_host, dm_folded);

  // ---- Free ---------------------------------------------------------------
  cudaFree(f_cuda_gpu);   cudaFree(g_cuda_gpu);   cudaFree(m_cuda_gpu);
  cudaFree(f_tensor_gpu); cudaFree(g_tensor_gpu); cudaFree(m_tensor_gpu);
  cudaFree(df_gpu);       cudaFree(dg_gpu);       cudaFree(dm_gpu);
  cudaFree(r_gpu);        cudaFree(r_ex_gpu);     cudaFree(ir_ex_gpu);
  cudaFree(h_cuda_gpu);   cudaFree(h_tensor_gpu);

  // ---- Compare — folds first so a fold bug is localized separately from h -
  CompareResult out;
  for (uint32_t b = 0; b < Batches; ++b) {
    for (uint64_t i = 0; i < Scale / 2; ++i) {
      if (!(f_cuda_folded[(size_t)b * (Scale / 2) + i] == df_folded[(size_t)b * (Scale / 2) + i])) {
        out.kind = 4; out.batch = b; out.idx = i; return out;
      }
    }
    for (uint64_t i = 0; i < Scale / 2; ++i) {
      if (!(g_cuda_folded[(size_t)b * (Scale / 2) + i] == dg_folded[(size_t)b * (Scale / 2) + i])) {
        out.kind = 5; out.batch = b; out.idx = i; return out;
      }
    }
    for (uint64_t i = 0; i < Scale / 2; ++i) {
      if (!(m_cuda_folded[(size_t)b * (Scale / 2) + i] == dm_folded[(size_t)b * (Scale / 2) + i])) {
        out.kind = 6; out.batch = b; out.idx = i; return out;
      }
    }
  }
  for (uint32_t b = 0; b < Batches; ++b) {
    for (int k = 0; k < 4; ++k) {
      if (!(h_cuda_host[b * 4 + k] == h_tensor_host[b * 4 + k])) {
        if (b == 0) {
          uint32_t* cu = reinterpret_cast<uint32_t*>(&h_cuda_host[b * 4 + k]);
          uint32_t* te = reinterpret_cast<uint32_t*>(&h_tensor_host[b * 4 + k]);
          std::printf("D3 h[%d] mismatch @ batch %u:\n  CUDA  : %u %u %u %u %u %u %u %u\n  TENSOR: %u %u %u %u %u %u %u %u\n",
            k, b,
            cu[0], cu[1], cu[2], cu[3], cu[4], cu[5], cu[6], cu[7],
            te[0], te[1], te[2], te[3], te[4], te[5], te[6], te[7]);
        }
        out.kind = k; out.batch = b; return out;
      }
    }
  }
  return out;
}

}  // namespace sumcheck_d3_tensor_test

#endif  // __WGSPMM_SUMCHECK_D3_TENSOR_TEST_CUH__
