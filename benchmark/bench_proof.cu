#include "spmm/wgspmm/eq.h"
#include "spmm/wgspmm/fmul.h"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d3_tensor_test.cuh"
#include "spmm/wgspmm/sumcheck_d3_hybrid.cuh"
#include "spmm/wgspmm/encoder_next.h"
#include "spmm/wgspmm/expander.h"
#include "spmm/wgspmm/merkle_blake3.cuh"
#include "timer.h"
#include "field/primitives/babybear.cuh"

#include <benchmark/benchmark.h>

#include <cstdint>
#include <cstdio>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "compact_reporter.h"

// Round n up to the next power of two (matches bench_brakedown).
static inline uint64_t next_pow2_u64(uint64_t n) {
  if (n <= 1) return 1;
  return 1ULL << (64 - __builtin_clzll(n - 1));
}


// Proof benchmark at log_N = LOG_Scale.  Three cost components are measured
// separately per iteration:
//
//   (1) Mul-gate sumcheck.  One degree-3 sumcheck at scale 2^LOG_Scale
//       verifying  Σ_x eq(r,x) · a(x) · b(x) = claim,  where the three
//       polynomial slots in sumcheck_d3_hybrid map as f=a (left operand),
//       g=b (right operand), m=eq(r,·). 
//
//   (2) Permutation product-check (Phase 1 + Phase 2).  Full protocol:
//       - Phase 1: RLC lifting of four base-field columns (f0, f1, g0, g1
//         of length 4n) into extension-field (v0, v1), then multiplication
//         ladder fold v[i] ← v[i]·v[i+2^ℓ] down to length 2.
//       - Phase 2: per-layer ℓ = 1..LOG_PermScale, run degree-3 sumcheck
//         verifying Σ eq · v_L · v_R on each ladder level.  
//       PermBatches=1 (single-circuit semantics).  Reported as raw
//       wall-clock perm_ms.  Known limitation: small layers (ℓ < 10) have
//       low grid utilization at PermBatches=1, but those layers contribute
//       little to total work (geometric series, top layer dominates)
//
#define HYPERPLONK_ENABLE_PERMUTATION 1

template <uint32_t LOG_Scale>
static void run_proof(benchmark::State& state) {
  static_assert(LOG_Scale > 14u,
                "gate-mul sumcheck needs LOG_Scale > LOG_Scale_GPU = 14");
  // Brakedown commits at 4× hyperplonk scale (LOG_Scale + 2 bits).
  constexpr uint32_t BD_LOG_N = LOG_Scale + 2u;
  static_assert(BD_LOG_N >= 11u, "brakedown needs n/lhs_nodes = 2048 to fit");

  // ---- Mul-gate workspace (f=a, g=b, m=eq) ----
  // OuterBatches=1 (down from 4) saves Phase A memory: 3×OB×Scale×BB8 × Option-C
  // factor 1.75 → at L=22 saves ~2 GB, at L=24 saves ~8 GB.
  // TB anchor reduced 4x: 2^27 → 2^25.  Phase B drops 24 GB → 6 GB across all L.
  // With OB=1 + smaller TB, gate workspace is ~8 GB at L=22 (vs ~28 GB before),
  // unlocking sweep extension to L=23/24 if perm side also fits.
  constexpr uint32_t GPUBatches       = 1024;
  constexpr uint32_t OuterBatches     = 1;
  constexpr uint32_t LOG_Scale_Tensor = (LOG_Scale > 21u) ? 21u : (LOG_Scale - 1u);
  constexpr uint32_t LOG_Scale_GPU    = 14u;
  constexpr uint32_t TensorBatches    = 1u << (25u - LOG_Scale_Tensor);

#if HYPERPLONK_ENABLE_PERMUTATION
  // ---- Permutation ladder constants (4-wire Hyperplonk witness) ----
  // Full PermBatches=64 with hybrid Phase A/B/C tile structure.
  // Memory fits at L=24 (LPS=26) via per-layer ladder recompute + small TB.
  constexpr uint32_t LOG_PermScale = LOG_Scale + 2u;          // 4n total cells
  constexpr uint32_t PermBatches   = 64u;
  // OB scales with LOG_Scale: L≤23 stays at OB=4 (best STEP 0 grid utilization);
  // L=24 drops to OB=1 to fit tile_v0/v1 in 80 GB HBM (saves ~26 GB tile alloc
  // + ~4 GB eq scratch).  L=20 hit at OB=1 is +16% wall-clock (mid-C cascade
  // under-saturates SMs); L=24 has no OB=4 alternative so we accept the cost.
  constexpr uint32_t PermOB        = (LOG_Scale >= 24u) ? 1u : 4u;
  constexpr uint32_t PermTB        = 16u;  // TB tile for Phase B
  constexpr uint32_t PermLST       = 21u;  // LOG_Scale_Tensor (Phase A↔B boundary)
  constexpr uint32_t PermLSG       = 14u;  // LOG_Scale_GPU (Phase B↔C boundary)
  constexpr uint32_t PermScale     = 1u << LOG_PermScale;
  static_assert(LOG_PermScale <= 27u, "sweep cap LPS=27 (L=25)");
  static_assert(PermBatches % PermTB == 0 && PermTB % PermOB == 0,
                "batch hierarchy must divide cleanly");
#endif

  constexpr uint32_t BaseSeedF = 0xC0FFEEu;
  constexpr uint32_t BaseSeedG = 0xDEADBEEFu;
  constexpr uint32_t BaseSeedM = 0xBADC0DE5u;

  using GateMulWS = sumcheck_d3_hybrid::Workspace<LOG_Scale, GPUBatches, TensorBatches,
                                                  OuterBatches, LOG_Scale_Tensor, LOG_Scale_GPU>;

  if (!sumcheck_d1_blake3::blake3_self_check()) {
    state.SkipWithError("blake3 self-check failed (empty-input vector mismatch)");
    return;
  }

  GateMulWS gate_mul; gate_mul.alloc();

#if HYPERPLONK_ENABLE_PERMUTATION
  // Base-field inputs at OB=4 batches only (replicate to PB=64 conceptually
  // but only seed 4 unique copies; the kernels read same OB-tile-sized region
  // for each sub-tile iteration).  Saves ~12 GB at L=24 vs full PB=64 alloc.
  BabyBear *f0_data = nullptr, *f1_data = nullptr, *g0_data = nullptr, *g1_data = nullptr;
  CUDA_CALL(cudaMalloc(&f0_data, sizeof(BabyBear) * (uint64_t)PermScale * PermOB));
  CUDA_CALL(cudaMalloc(&f1_data, sizeof(BabyBear) * (uint64_t)PermScale * PermOB));
  CUDA_CALL(cudaMalloc(&g0_data, sizeof(BabyBear) * (uint64_t)PermScale * PermOB));
  CUDA_CALL(cudaMalloc(&g1_data, sizeof(BabyBear) * (uint64_t)PermScale * PermOB));
  BabyBear8* r_set = nullptr;
  CUDA_CALL(cudaMalloc(&r_set, sizeof(BabyBear8) * PermOB));

  // Tile-local ladder + sumcheck-ping-pong buffers (OB-sized × each scale).
  // Reused as: (a) ladder cascade scratch, (b) Phase A sumcheck round
  // ping-pong for v0 / v1.  Total ≈ 2 × 2 × 2^LPS × OB × 32 ≈ 16 GB at
  // LPS=26 (2 polys).  eq uses 2-buffer ping-pong (below) since it's only
  // ever read as garbage in Phase A and isn't touched by the ladder cascade.
  BabyBear8* tile_v0[LOG_PermScale];
  BabyBear8* tile_v1[LOG_PermScale];
  for (uint32_t i = 0; i < LOG_PermScale; ++i) {
    const uint64_t bytes = sizeof(BabyBear8) * (uint64_t)(1u << (i + 1)) * PermOB;
    CUDA_CALL(cudaMalloc(&tile_v0[i], bytes));
    CUDA_CALL(cudaMalloc(&tile_v1[i], bytes));
  }

  // eq scratch ping-pong: 2 buffers each sized at 2^LPS × OB (worst-case top
  // scale).  All Phase A rounds across all layers reuse these; alternation
  // mirrors Phase B's f1_t↔f2_t pattern.  Save vs per-scale alloc: at LPS=25
  // 25.8 GB → 2.15 GB (12x); at LPS=26 51.5 GB → 4.30 GB.
  const uint64_t eq_scratch_bytes = sizeof(BabyBear8) * (uint64_t)(1u << LOG_PermScale) * PermOB;
  BabyBear8 *eq_scratch_a = nullptr, *eq_scratch_b = nullptr;
  CUDA_CALL(cudaMalloc(&eq_scratch_a, eq_scratch_bytes));
  CUDA_CALL(cudaMalloc(&eq_scratch_b, eq_scratch_bytes));

  // Persistent PB=64 ladder for scales 1..LST.  Built ONCE per benchmark iter
  // (via 16 OB sub-tile pass at the top of run_perm_full).  Layers ℓ ≤ LST
  // read directly from this buffer (no recompute).  Layers ℓ > LST still need
  // per-layer recompute (those scales don't fit at PermBatches=64).
  // Memory: Σ_{ℓ=1..LST} 2^ℓ × 64 × 32 = 2 × 2^LST × 64 × 32 = 8 GB per side.
  constexpr uint32_t PersistLST = (LOG_PermScale > PermLST) ? PermLST : LOG_PermScale;
  BabyBear8* persistent_v0[PersistLST];
  BabyBear8* persistent_v1[PersistLST];
  for (uint32_t i = 0; i < PersistLST; ++i) {
    const uint64_t bytes = sizeof(BabyBear8) * (uint64_t)(1u << (i + 1)) * PermBatches;
    CUDA_CALL(cudaMalloc(&persistent_v0[i], bytes));
    CUDA_CALL(cudaMalloc(&persistent_v1[i], bytes));
  }

  // Phase A→B handoff buffers (sized at 2^LST × TB).  Ping-pong inside Phase B.
  // f1_t/g1_t/m1_t = "current" buffers; f2_t/g2_t/m2_t = ping-pong scratch.
  // 6 buffers × 32 × 2^LST × TB = 6 × 32 × 2^21 × 16 = 6 GB at TB=16.
  const uint64_t tb_buf_bytes = sizeof(BabyBear8) * (uint64_t)(1u << PermLST) * PermTB;
  BabyBear8 *f1_t = nullptr, *f2_t = nullptr;
  BabyBear8 *g1_t = nullptr, *g2_t = nullptr;
  BabyBear8 *m1_t = nullptr, *m2_t = nullptr;
  CUDA_CALL(cudaMalloc(&f1_t, tb_buf_bytes));
  CUDA_CALL(cudaMalloc(&f2_t, tb_buf_bytes));
  CUDA_CALL(cudaMalloc(&g1_t, tb_buf_bytes));
  CUDA_CALL(cudaMalloc(&g2_t, tb_buf_bytes));
  CUDA_CALL(cudaMalloc(&m1_t, tb_buf_bytes));
  CUDA_CALL(cudaMalloc(&m2_t, tb_buf_bytes));

  // Phase B→C buffers (sized at 2^LSG × GB=PermBatches).  In-place for Phase C.
  // 3 buffers × 32 × 2^14 × 64 = 96 MB.  Tiny.
  const uint64_t gb_buf_bytes = sizeof(BabyBear8) * (uint64_t)(1u << PermLSG) * PermBatches;
  BabyBear8 *f_gpu = nullptr, *g_gpu = nullptr, *m_gpu = nullptr;
  CUDA_CALL(cudaMalloc(&f_gpu, gb_buf_bytes));
  CUDA_CALL(cudaMalloc(&g_gpu, gb_buf_bytes));
  CUDA_CALL(cudaMalloc(&m_gpu, gb_buf_bytes));

  // ---- Top-layer (ℓ > LST) buffer pointers (allocated AFTER gate_mul.free()) ----
  // For each top layer ell ∈ [LST+1, LPS], we need its own f1_t/g1_t/m1_t (Phase A
  // output → Phase B input) and f_gpu/g_gpu/m_gpu (Phase B output → Phase C in-place),
  // because all top layers share ONE cascade per sub-tile and their Phase A outputs
  // must coexist until Phase B/C run.  f2_t/g2_t/m2_t Phase B ping-pong is still
  // shared (Phase B for different top layers is serialized).
  //
  // Allocation is DEFERRED until after gate workspace is freed: at L=25 the sum
  // (Gate WS 12.8 GB + non-top perm 48 GB + top buffers 18.6 GB ≈ 79.4 GB) is
  // right at the H100 80 GB limit, so we stagger the alloc to keep peak under
  // ~67 GB (max of Phase 1 = Gate+non-top, Phase 2 = non-top+top).
  constexpr uint32_t NumTopLayers = (LOG_PermScale > PermLST)
                                    ? (LOG_PermScale - PermLST) : 0u;
  BabyBear8* f1_t_top[NumTopLayers > 0 ? NumTopLayers : 1];
  BabyBear8* g1_t_top[NumTopLayers > 0 ? NumTopLayers : 1];
  BabyBear8* m1_t_top[NumTopLayers > 0 ? NumTopLayers : 1];
  BabyBear8* f_gpu_top[NumTopLayers > 0 ? NumTopLayers : 1];
  BabyBear8* g_gpu_top[NumTopLayers > 0 ? NumTopLayers : 1];
  BabyBear8* m_gpu_top[NumTopLayers > 0 ? NumTopLayers : 1];
  for (uint32_t i = 0; i < NumTopLayers; ++i) {
    f1_t_top[i] = nullptr;  g1_t_top[i] = nullptr;  m1_t_top[i] = nullptr;
    f_gpu_top[i] = nullptr; g_gpu_top[i] = nullptr; m_gpu_top[i] = nullptr;
  }

  // Dummy Fiat-Shamir state (perm bench doesn't validate transcript correctness;
  // kernels just need valid memory to read).  Sized for max batches we'll use.
  constexpr uint32_t FsizeBB8 = sizeof(BabyBear8);
  const uint64_t r_ex_bytes = (uint64_t)2 * FsizeBB8 * FsizeBB8 * PermBatches;
  uint8_t *r_ex_dummy = nullptr, *ir_ex_dummy = nullptr;
  CUDA_CALL(cudaMalloc(&r_ex_dummy, r_ex_bytes));
  CUDA_CALL(cudaMalloc(&ir_ex_dummy, r_ex_bytes));
  CUDA_CALL(cudaMemset(r_ex_dummy, 0, r_ex_bytes));
  CUDA_CALL(cudaMemset(ir_ex_dummy, 0, r_ex_bytes));
  BabyBear8* r_dummy = nullptr;
  CUDA_CALL(cudaMalloc(&r_dummy, sizeof(BabyBear8) * PermBatches));
  CUDA_CALL(cudaMemset(r_dummy, 0, sizeof(BabyBear8) * PermBatches));
  // h_data scratch (tensor kernel: 64 u64 × batches; GPU kernel: 32 u64 × batches).
  uint64_t* h_data_scratch = nullptr;
  CUDA_CALL(cudaMalloc(&h_data_scratch, sizeof(uint64_t) * 64 * PermBatches));
#endif

  auto seed_ws = [&](auto& ws) {
    using WS_t = std::decay_t<decltype(ws)>;
    constexpr uint32_t Scale_ = WS_t::Scale;
    constexpr uint32_t OB_    = WS_t::OuterBatches;
    std::vector<BabyBear8> buf(Scale_);
    for (uint32_t b = 0; b < OB_; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale_, BaseSeedF + b);
      CUDA_CALL(cudaMemcpy(ws.f1_init + (uint64_t)b * Scale_, buf.data(),
                           sizeof(BabyBear8) * Scale_, cudaMemcpyHostToDevice));
    }
    for (uint32_t b = 0; b < OB_; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale_, BaseSeedG + b);
      CUDA_CALL(cudaMemcpy(ws.g1_init + (uint64_t)b * Scale_, buf.data(),
                           sizeof(BabyBear8) * Scale_, cudaMemcpyHostToDevice));
    }
    for (uint32_t b = 0; b < OB_; ++b) {
      sumcheck_d1_blake3::fill_batch_f_host(buf.data(), Scale_, BaseSeedM + b);
      CUDA_CALL(cudaMemcpy(ws.m1_init + (uint64_t)b * Scale_, buf.data(),
                           sizeof(BabyBear8) * Scale_, cudaMemcpyHostToDevice));
    }
  };
  seed_ws(gate_mul);

#if HYPERPLONK_ENABLE_PERMUTATION
  // Full permutation pipeline: Phase 1 (ladder) + Phase 2 (sumcheck) interleaved
  // in 3-phase tile structure mirroring sumcheck_d3_hybrid::run.
  //
  // For each layer ℓ ∈ [1, LOG_PermScale]:
  //   Outer loop over TB tiles (PB/TB = 4 iterations for PB=64, TB=16):
  //     Inner loop over OB sub-tiles within TB (TB/OB = 4 iterations):
  //       (1) Rebuild OB-batch ladder: fgr_mul + cascade from 2^LPS down to 2^ℓ
  //       (2) Phase A sumcheck rounds (only if ℓ > LST): fold 2^ℓ → 2^LST
  //           - Reuse tile_v0[]/tile_v1[]/tile_eq[] as ping-pong scratch
  //           - Last A round writes to f1_t/g1_t/m1_t at sub-tile offset
  //       (3) If ℓ ≤ LST: copy tile ladder result to f1_t at sub-tile offset
  //     (4) Phase B sumcheck rounds: fold from 2^min(ℓ,LST) → 2^LSG
  //           - Ping-pong f1_t↔f2_t (TB-batch buffers)
  //           - Last B round writes to f_gpu at TB tile offset
  //     (5) If ℓ ≤ LSG: copy f1_t directly to f_gpu (no Phase B needed)
  //   (6) Phase C sumcheck rounds (in-place on f_gpu, PB-batch grid):
  //         fold from 2^min(ℓ,LSG) → 2^1
  //
  // Skip Fiat-Shamir transcript: use pre-zeroed r_ex/ir_ex/r_dummy.  Result
  // values are wrong, but kernel runtime is identical.
  //
  // Ladder timing: event pool wraps STEP 0 + every per-layer (ℓ > LST) recompute.
  // Events are recorded without mid-stream sync; elapsed times are summed after
  // t_perm.stop() (which syncs the stream).  Pool grows on first iter, reused thereafter.
  std::vector<cudaEvent_t> ladder_events;
  size_t ladder_event_count = 0;
  auto ensure_event = [&](size_t idx) -> cudaEvent_t {
    while (ladder_events.size() <= idx) {
      cudaEvent_t e;
      CUDA_CALL(cudaEventCreate(&e));
      ladder_events.push_back(e);
    }
    return ladder_events[idx];
  };
  auto record_ladder = [&]() {
    cudaEventRecord(ensure_event(ladder_event_count++), 0);
  };

  auto run_perm_full = [&]() {
    ladder_event_count = 0;
    // STEP 0: ONE-PASS persistent ladder build for scales 1..LST.
    // For each OB sub-tile within PermBatches=64: fgr_mul + cascade all the way
    // down to scale 2^1.  Copy each scale 2^ℓ (ℓ ≤ LST) result to persistent_v0/v1
    // at sub-tile offset.  After 16 sub-tiles, persistent buffer has PB=64.
    record_ladder();  // STEP 0 ladder begin
    for (uint32_t ob_sub_idx = 0; ob_sub_idx < PermBatches / PermOB; ++ob_sub_idx) {
      fgr_mul_gpu<LOG_PermScale, PermOB>(
          f0_data, f1_data, g0_data, g1_data,
          tile_v0[LOG_PermScale - 1], tile_v1[LOG_PermScale - 1],
          r_set);
      [&]<std::size_t... CIs>(std::index_sequence<CIs...>) {
        ([&] {
          constexpr uint32_t C = LOG_PermScale - 1 - CIs;
          if constexpr (C >= 1) {
            v_mul_gpu<C, PermOB>(tile_v0[C], tile_v0[C - 1]);
            v_mul_gpu<C, PermOB>(tile_v1[C], tile_v1[C - 1]);
          }
        }(), ...);
      }(std::make_index_sequence<LOG_PermScale - 1>{});
      // Copy each persistent scale's slice from tile_v0/v1 to persistent at sub-tile offset.
      [&]<std::size_t... LIs>(std::index_sequence<LIs...>) {
        ([&] {
          constexpr uint32_t ell_persist = LIs + 1;
          if constexpr (ell_persist <= PermLST) {
            const uint64_t off = (uint64_t)ob_sub_idx * PermOB * (1u << ell_persist);
            const uint64_t bytes = sizeof(BabyBear8) * (uint64_t)(1u << ell_persist) * PermOB;
            CUDA_CALL(cudaMemcpyAsync(persistent_v0[ell_persist - 1] + off,
                                      tile_v0[ell_persist - 1], bytes,
                                      cudaMemcpyDeviceToDevice));
            CUDA_CALL(cudaMemcpyAsync(persistent_v1[ell_persist - 1] + off,
                                      tile_v1[ell_persist - 1], bytes,
                                      cudaMemcpyDeviceToDevice));
          }
        }(), ...);
      }(std::make_index_sequence<LOG_PermScale>{});
    }
    record_ladder();  // STEP 0 ladder end

    // STEP 1a: layers ℓ ≤ LST (use persistent buffer, no cascade recompute).
    // Same as before but the ell > PermLST branch is gone.
    [&]<std::size_t... LayerIs>(std::index_sequence<LayerIs...>) {
      (
        [&] {
          constexpr uint32_t ell = LayerIs + 1;
          constexpr uint32_t StartB = ell;  // ell ≤ LST always
          constexpr uint32_t Rounds_B = (StartB > PermLSG) ? (StartB - PermLSG) : 0u;
          constexpr uint32_t StartC = (ell > PermLSG) ? PermLSG : ell;
          constexpr uint32_t Rounds_C = (StartC > 1u) ? (StartC - 1u) : 0u;

          for (uint32_t tb_tile = 0; tb_tile < PermBatches / PermTB; ++tb_tile) {
            for (uint32_t ob_sub = 0; ob_sub < PermTB / PermOB; ++ob_sub) {
              // ℓ ≤ LST: copy persistent ladder slice to f1_t at sub-tile offset.
              const uint64_t pb_batch_idx = (uint64_t)tb_tile * PermTB + (uint64_t)ob_sub * PermOB;
              const uint64_t src_off = pb_batch_idx * (uint64_t)(1u << ell);
              const uint64_t dst_off = (uint64_t)ob_sub * PermOB * (uint64_t)(1u << ell);
              const uint64_t bytes = sizeof(BabyBear8) * (uint64_t)(1u << ell) * PermOB;
              CUDA_CALL(cudaMemcpyAsync(f1_t + dst_off, persistent_v0[ell - 1] + src_off,
                                        bytes, cudaMemcpyDeviceToDevice));
              CUDA_CALL(cudaMemcpyAsync(g1_t + dst_off, persistent_v1[ell - 1] + src_off,
                                        bytes, cudaMemcpyDeviceToDevice));
              // m1_t at sub-tile offset uninitialized (kernel reads garbage; OK for bench)
            }
            // After PB/OB sub-tiles: f1_t/g1_t/m1_t have TB batches at scale 2^ℓ.

            // Phase B sumcheck rounds: fold from 2^ℓ → 2^LSG, ping-pong f1_t↔f2_t.
            if constexpr (Rounds_B > 0) {
              [&]<std::size_t... BRounds>(std::index_sequence<BRounds...>) {
                (
                  [&] {
                    constexpr uint32_t b_round = BRounds;
                    constexpr uint32_t C_LOG_Scale = StartB - b_round;
                    constexpr bool is_last_B = (b_round == Rounds_B - 1u);
                    BabyBear8* in_v0  = (b_round % 2 == 0) ? f1_t : f2_t;
                    BabyBear8* in_v1  = (b_round % 2 == 0) ? g1_t : g2_t;
                    BabyBear8* in_eq  = (b_round % 2 == 0) ? m1_t : m2_t;
                    BabyBear8* out_v0;  BabyBear8* out_v1;  BabyBear8* out_eq;
                    if constexpr (is_last_B) {
                      const uint64_t off_gpu = (uint64_t)tb_tile * PermTB * (1u << PermLSG);
                      out_v0 = f_gpu + off_gpu;
                      out_v1 = g_gpu + off_gpu;
                      out_eq = m_gpu + off_gpu;
                    } else {
                      out_v0 = (b_round % 2 == 0) ? f2_t : f1_t;
                      out_v1 = (b_round % 2 == 0) ? g2_t : g1_t;
                      out_eq = (b_round % 2 == 0) ? m2_t : m1_t;
                    }
                    sumcheck_d3_tensor_test::sumcheck_d3_tensor_kernel_fixed<C_LOG_Scale, PermTB>(
                        in_v0, in_v1, in_eq, out_v0, out_v1, out_eq,
                        r_ex_dummy, ir_ex_dummy, h_data_scratch);
                  }(), ...
                );
              }(std::make_index_sequence<Rounds_B>{});
            } else if constexpr (ell <= PermLSG) {
              // ℓ ≤ LSG: copy f1_t directly to f_gpu at TB tile offset
              const uint64_t off_gpu = (uint64_t)tb_tile * PermTB * (1u << ell);
              const uint64_t bytes = sizeof(BabyBear8) * (uint64_t)(1u << ell) * PermTB;
              CUDA_CALL(cudaMemcpyAsync(f_gpu + off_gpu, f1_t, bytes, cudaMemcpyDeviceToDevice));
              CUDA_CALL(cudaMemcpyAsync(g_gpu + off_gpu, g1_t, bytes, cudaMemcpyDeviceToDevice));
              CUDA_CALL(cudaMemcpyAsync(m_gpu + off_gpu, m1_t, bytes, cudaMemcpyDeviceToDevice));
            }
          }
          // After PB/TB TB tiles: f_gpu/g_gpu/m_gpu have PB batches at 2^min(ℓ, LSG).

          // Phase C sumcheck rounds: in-place on f_gpu, PB-batch grid.
          if constexpr (Rounds_C > 0) {
            [&]<std::size_t... CRounds>(std::index_sequence<CRounds...>) {
              (
                [&] {
                  constexpr uint32_t c_round = CRounds;
                  constexpr uint32_t C_LOG_Scale = StartC - c_round;
                  constexpr uint32_t CurScale = 1u << C_LOG_Scale;
                  constexpr uint32_t QuarScale = CurScale / 4u;
                  constexpr uint32_t BlocksPerBatch = (PermBatches > 1024u) ? 1u : (1024u / PermBatches);
                  constexpr uint32_t Threads = (QuarScale > 128u) ? 128u :
                                                ((QuarScale < 8u) ? 8u : QuarScale);
                  dim3 grid(BlocksPerBatch, PermBatches);
                  dim3 block(Threads);
                  sumcheck_d3_blake3::sumcheck_d3_gpu_kernel_strided<<<grid, block,
                      sizeof(BabyBear8) * Threads * 4>>>(
                      f_gpu, g_gpu, m_gpu, h_data_scratch, r_dummy,
                      QuarScale, /*batch_stride=*/(uint32_t)(1u << PermLSG));
                }(), ...
              );
            }(std::make_index_sequence<Rounds_C>{});
          }
        }(), ...
      );
    }(std::make_index_sequence<PermLST>{});  // only ℓ ≤ LST

    // STEP 1b: top layers ℓ > LST.  Single shared cascade per sub-tile (1-group):
    //   for each (tb_tile, ob_sub) pair: fgr_mul + cascade ONCE down to 2^(LST+1),
    //   then run Phase A for each top layer ell ∈ [LST+1, LPS] in INCREASING order.
    //   Because Phase A for ell only mutates tile_v0[LST..ell-2], scales
    //   tile_v0[ell..LPS-1] remain intact for subsequent layers' Phase A inputs.
    if constexpr (NumTopLayers > 0) {
      for (uint32_t tb_tile = 0; tb_tile < PermBatches / PermTB; ++tb_tile) {
        for (uint32_t ob_sub = 0; ob_sub < PermTB / PermOB; ++ob_sub) {
          // Single cascade for all top layers.
          record_ladder();
          fgr_mul_gpu<LOG_PermScale, PermOB>(
              f0_data, f1_data, g0_data, g1_data,
              tile_v0[LOG_PermScale - 1], tile_v1[LOG_PermScale - 1],
              r_set);
          [&]<std::size_t... CIs>(std::index_sequence<CIs...>) {
            (
              [&] {
                constexpr uint32_t C = LOG_PermScale - 1 - CIs;
                if constexpr (C > PermLST) {  // cascade down to scale 2^(LST+1)
                  v_mul_gpu<C, PermOB>(tile_v0[C], tile_v0[C - 1]);
                  v_mul_gpu<C, PermOB>(tile_v1[C], tile_v1[C - 1]);
                }
              }(), ...
            );
          }(std::make_index_sequence<LOG_PermScale - 1>{});
          record_ladder();

          // Phase A for each top layer in INCREASING order (ell=LST+1 .. LPS).
          [&]<std::size_t... TopIs>(std::index_sequence<TopIs...>) {
            (
              [&] {
                constexpr uint32_t TopIdx = TopIs;
                constexpr uint32_t ell = PermLST + 1u + TopIdx;
                constexpr uint32_t Rounds_A = ell - PermLST;
                [&]<std::size_t... ARounds>(std::index_sequence<ARounds...>) {
                  (
                    [&] {
                      constexpr uint32_t a_round = ARounds;
                      constexpr uint32_t C_LOG_Scale = ell - a_round;
                      constexpr bool is_last_A = (a_round == Rounds_A - 1u);
                      BabyBear8* in_v0  = tile_v0[C_LOG_Scale - 1];
                      BabyBear8* in_v1  = tile_v1[C_LOG_Scale - 1];
                      BabyBear8* in_eq  = (a_round % 2 == 0) ? eq_scratch_a : eq_scratch_b;
                      BabyBear8* out_v0;  BabyBear8* out_v1;  BabyBear8* out_eq;
                      if constexpr (is_last_A) {
                        const uint64_t off = (uint64_t)ob_sub * PermOB * (1u << PermLST);
                        out_v0 = f1_t_top[TopIdx] + off;
                        out_v1 = g1_t_top[TopIdx] + off;
                        out_eq = m1_t_top[TopIdx] + off;
                      } else {
                        out_v0 = tile_v0[C_LOG_Scale - 2];
                        out_v1 = tile_v1[C_LOG_Scale - 2];
                        out_eq = (a_round % 2 == 0) ? eq_scratch_b : eq_scratch_a;
                      }
                      sumcheck_d3_tensor_test::sumcheck_d3_tensor_kernel_fixed<C_LOG_Scale, PermOB>(
                          in_v0, in_v1, in_eq, out_v0, out_v1, out_eq,
                          r_ex_dummy, ir_ex_dummy, h_data_scratch);
                    }(), ...
                  );
                }(std::make_index_sequence<Rounds_A>{});
              }(), ...
            );
          }(std::make_index_sequence<NumTopLayers>{});
        }
        // After PB/OB sub-tiles: each f1_t_top[i]/g1_t_top[i]/m1_t_top[i] has TB
        // batches at scale 2^LST for top layer i.

        // Phase B for each top layer.  f2_t/g2_t/m2_t shared as ping-pong.
        [&]<std::size_t... TopIs>(std::index_sequence<TopIs...>) {
          (
            [&] {
              constexpr uint32_t TopIdx = TopIs;
              constexpr uint32_t Rounds_B = PermLST - PermLSG;
              [&]<std::size_t... BRounds>(std::index_sequence<BRounds...>) {
                (
                  [&] {
                    constexpr uint32_t b_round = BRounds;
                    constexpr uint32_t C_LOG_Scale = PermLST - b_round;
                    constexpr bool is_last_B = (b_round == Rounds_B - 1u);
                    BabyBear8* in_v0  = (b_round % 2 == 0) ? f1_t_top[TopIdx] : f2_t;
                    BabyBear8* in_v1  = (b_round % 2 == 0) ? g1_t_top[TopIdx] : g2_t;
                    BabyBear8* in_eq  = (b_round % 2 == 0) ? m1_t_top[TopIdx] : m2_t;
                    BabyBear8* out_v0;  BabyBear8* out_v1;  BabyBear8* out_eq;
                    if constexpr (is_last_B) {
                      const uint64_t off_gpu = (uint64_t)tb_tile * PermTB * (1u << PermLSG);
                      out_v0 = f_gpu_top[TopIdx] + off_gpu;
                      out_v1 = g_gpu_top[TopIdx] + off_gpu;
                      out_eq = m_gpu_top[TopIdx] + off_gpu;
                    } else {
                      out_v0 = (b_round % 2 == 0) ? f2_t : f1_t_top[TopIdx];
                      out_v1 = (b_round % 2 == 0) ? g2_t : g1_t_top[TopIdx];
                      out_eq = (b_round % 2 == 0) ? m2_t : m1_t_top[TopIdx];
                    }
                    sumcheck_d3_tensor_test::sumcheck_d3_tensor_kernel_fixed<C_LOG_Scale, PermTB>(
                        in_v0, in_v1, in_eq, out_v0, out_v1, out_eq,
                        r_ex_dummy, ir_ex_dummy, h_data_scratch);
                  }(), ...
                );
              }(std::make_index_sequence<Rounds_B>{});
            }(), ...
          );
        }(std::make_index_sequence<NumTopLayers>{});
      }
      // After all TB tiles: each f_gpu_top[i]/g_gpu_top[i]/m_gpu_top[i] has PB batches at 2^LSG.

      // Phase C for each top layer.
      [&]<std::size_t... TopIs>(std::index_sequence<TopIs...>) {
        (
          [&] {
            constexpr uint32_t TopIdx = TopIs;
            constexpr uint32_t Rounds_C = PermLSG - 1u;
            [&]<std::size_t... CRounds>(std::index_sequence<CRounds...>) {
              (
                [&] {
                  constexpr uint32_t c_round = CRounds;
                  constexpr uint32_t C_LOG_Scale = PermLSG - c_round;
                  constexpr uint32_t CurScale = 1u << C_LOG_Scale;
                  constexpr uint32_t QuarScale = CurScale / 4u;
                  constexpr uint32_t BlocksPerBatch = (PermBatches > 1024u) ? 1u : (1024u / PermBatches);
                  constexpr uint32_t Threads = (QuarScale > 128u) ? 128u :
                                                ((QuarScale < 8u) ? 8u : QuarScale);
                  dim3 grid(BlocksPerBatch, PermBatches);
                  dim3 block(Threads);
                  sumcheck_d3_blake3::sumcheck_d3_gpu_kernel_strided<<<grid, block,
                      sizeof(BabyBear8) * Threads * 4>>>(
                      f_gpu_top[TopIdx], g_gpu_top[TopIdx], m_gpu_top[TopIdx],
                      h_data_scratch, r_dummy,
                      QuarScale, /*batch_stride=*/(uint32_t)(1u << PermLSG));
                }(), ...
              );
            }(std::make_index_sequence<Rounds_C>{});
          }(), ...
        );
      }(std::make_index_sequence<NumTopLayers>{});
    }
  };
#endif

  // Gate warmup (JIT + clock boost for the d3 hybrid kernels).  Perm warmup
  // is deferred until top buffers are allocated below.
  for (int w = 0; w < 2; ++w) {
    gate_mul.reset_f_from_init(); gate_mul.zero_h_data();
    sumcheck_d3_hybrid::run(gate_mul);
  }
  CUDA_CALL(cudaDeviceSynchronize());

  // Gate measurement (single timed run before we free gate_mul).  Reported as
  // a side counter; it is NOT included in state.SetIterationTime, which the
  // benchmark runner uses to compute the Time column (= per-perm time).
  double gate_mul_ms_meas = 0.0;
  {
    gate_mul.reset_f_from_init(); gate_mul.zero_h_data();
    CUDA_CALL(cudaDeviceSynchronize());
    GpuTimer t_gate_mul;
    t_gate_mul.start();
    sumcheck_d3_hybrid::run(gate_mul);
    t_gate_mul.stop();
    gate_mul_ms_meas = t_gate_mul.elapsed_ms();
  }

  // Free gate workspace BEFORE running the perm phase — gives perm extra
  // memory headroom (gate WS ~10-13 GB).  Free time is NOT counted.
  gate_mul.free();
  CUDA_CALL(cudaDeviceSynchronize());

#if HYPERPLONK_ENABLE_PERMUTATION
  // Top-layer buffers are now allocated/freed INSIDE each iter so they don't
  // coexist with brakedown's ~22 GiB at L=25 (would OOM 80 GiB H100).
  auto perm_top_alloc = [&]() {
    for (uint32_t i = 0; i < NumTopLayers; ++i) {
      CUDA_CALL(cudaMalloc(&f1_t_top[i],  tb_buf_bytes));
      CUDA_CALL(cudaMalloc(&g1_t_top[i],  tb_buf_bytes));
      CUDA_CALL(cudaMalloc(&m1_t_top[i],  tb_buf_bytes));
      CUDA_CALL(cudaMalloc(&f_gpu_top[i], gb_buf_bytes));
      CUDA_CALL(cudaMalloc(&g_gpu_top[i], gb_buf_bytes));
      CUDA_CALL(cudaMalloc(&m_gpu_top[i], gb_buf_bytes));
    }
  };
  auto perm_top_free = [&]() {
    for (uint32_t i = 0; i < NumTopLayers; ++i) {
      cudaFree(f1_t_top[i]);  f1_t_top[i]  = nullptr;
      cudaFree(g1_t_top[i]);  g1_t_top[i]  = nullptr;
      cudaFree(m1_t_top[i]);  m1_t_top[i]  = nullptr;
      cudaFree(f_gpu_top[i]); f_gpu_top[i] = nullptr;
      cudaFree(g_gpu_top[i]); g_gpu_top[i] = nullptr;
      cudaFree(m_gpu_top[i]); m_gpu_top[i] = nullptr;
    }
  };
  // Perm warmup (with top buffers alloc'd then freed).
  perm_top_alloc();
  for (int w = 0; w < 2; ++w) {
    run_perm_full();
  }
  CUDA_CALL(cudaDeviceSynchronize());
  perm_top_free();
#endif

  // ===== Brakedown setup (encoder + Merkle commit at BD_LOG_N = LOG_Scale+2) =====
  using BD_F = BabyBear8;
  constexpr int BD_n          = 1 << BD_LOG_N;
  constexpr int BD_lhs_nodes  = BD_n >> 11;          // n/lhs_nodes = 2048
  constexpr int BD_BATCH_SIZE = 64;                  // = BLOCK_M (1 wg coverage)
  constexpr int BD_BLOCK_EXT  = 1;
  constexpr int BD_BATCH_NUM  = 32;                  // = 2048 / BD_BATCH_SIZE
  constexpr double BD_alpha   = 0.238;
  constexpr int BD_c          = 10;
  constexpr int BD_pad        = 64;
  constexpr int BD_seed       = 55;
  constexpr int BD_M          = static_cast<int>(BD_alpha * BD_lhs_nodes);
  using BD_Config = ExpanderConfig<BD_F, BD_BATCH_SIZE, BD_BATCH_NUM, BD_BLOCK_EXT, BD_pad, 2>;

  auto BD_G_host = BipartiteExpander<BD_F>::generate_host_graph(
      BD_lhs_nodes, BD_M, BD_c, BD_pad, BD_seed);
  auto BD_G_dev  = BD_G_host.to_device();

  const size_t BD_N_X     = static_cast<size_t>(BD_lhs_nodes) * BD_BATCH_NUM * BD_Config::BLOCK_M;
  const size_t BD_N_Y     = static_cast<size_t>(BD_M)        * BD_BATCH_NUM * BD_Config::BLOCK_M;
  const size_t BD_N_total = next_pow2_u64(BD_N_X + BD_N_Y);
  const size_t BD_leaves_bytes = BD_N_total * BD_Config::FSIZE;
  const size_t BD_x_bytes      = BD_N_X * BD_Config::FSIZE;

  // Pinned host X stays alive across iters (filled once, expensive to regen).
  uint8_t* BD_X_host = nullptr;
  CUDA_CALL(cudaMallocHost((void**)&BD_X_host, BD_x_bytes));
  {
    BabyBear8* X_view = reinterpret_cast<BabyBear8*>(BD_X_host);
    std::mt19937 rng(0xBA5EBA11u);
    for (size_t i = 0; i < BD_N_X; ++i) {
      uint32_t lanes[8];
      for (int j = 0; j < 8; ++j) lanes[j] = rng() % BabyBear::P;
      X_view[i] = Utils::from_poly_coeffs(lanes);
    }
  }

  // Helper: allocate brakedown device buffers (leaves + 2 scratches) + memcpy X.
  // Called inside the timing loop, NOT measured.
  auto bd_alloc = [&](uint8_t*& leaves, uint8_t*& sa, uint8_t*& sb,
                      uint8_t*& X_dev, uint32_t*& Y_dev) {
    CUDA_CALL(cudaMalloc(&leaves, BD_leaves_bytes));
    if (BD_N_total > BD_N_X + BD_N_Y) {
      CUDA_CALL(cudaMemset(leaves + (BD_N_X + BD_N_Y) * BD_Config::FSIZE,
                           0,
                           (BD_N_total - BD_N_X - BD_N_Y) * BD_Config::FSIZE));
    }
    CUDA_CALL(cudaMalloc(&sa, BD_N_total * merkle_blake3::DIGEST_BYTES));
    CUDA_CALL(cudaMalloc(&sb, (BD_N_total / 2 + 1) * merkle_blake3::DIGEST_BYTES));
    X_dev = leaves;
    Y_dev = reinterpret_cast<uint32_t*>(leaves + BD_x_bytes);
    CUDA_CALL(cudaMemcpy(X_dev, BD_X_host, BD_x_bytes, cudaMemcpyHostToDevice));
  };
  auto bd_free = [&](uint8_t* leaves, uint8_t* sa, uint8_t* sb) {
    CUDA_CALL(cudaFree(leaves));
    CUDA_CALL(cudaFree(sa));
    CUDA_CALL(cudaFree(sb));
  };

  // Warmup with a temporary set of buffers; freed before timing loop so the
  // first iter's alloc cost is representative.
  {
    uint8_t* warm_leaves = nullptr;
    uint8_t* warm_sa = nullptr;
    uint8_t* warm_sb = nullptr;
    uint8_t*  warm_X = nullptr;
    uint32_t* warm_Y = nullptr;
    bd_alloc(warm_leaves, warm_sa, warm_sb, warm_X, warm_Y);
    for (int w = 0; w < 2; ++w) {
      encoder<BD_Config, BD_F>(BD_G_dev, warm_X, warm_Y);
      (void)merkle_blake3::build(
          reinterpret_cast<const BabyBear8*>(warm_leaves),
          BD_N_total, warm_sa, warm_sb);
    }
    CUDA_CALL(cudaDeviceSynchronize());
    bd_free(warm_leaves, warm_sa, warm_sb);
  }
  // ===============================================================================

#if HYPERPLONK_ENABLE_PERMUTATION
  double perm_ms_sum     = 0.0;
  double ladder_ms_sum   = 0.0;
#endif
  double brakedown_ms_sum = 0.0;
  int64_t iter_count     = 0;
  for (auto _ : state) {
#if HYPERPLONK_ENABLE_PERMUTATION
    // Alloc top buffers (NOT timed) — only alive during perm phase.
    perm_top_alloc();

    GpuTimer t_perm;
    t_perm.start();
    run_perm_full();
    t_perm.stop();
    const float perm_ms = t_perm.elapsed_ms();
    perm_ms_sum += perm_ms;

    // Free top buffers BEFORE brakedown alloc (NOT timed). Saves ~18.6 GiB at L=25.
    perm_top_free();

    // Sum all ladder event pairs recorded during this iter.  t_perm.stop()
    // already synced via elapsed_ms, so events are safe to query.
    double ladder_ms_iter = 0.0;
    for (size_t i = 0; i + 1 < ladder_event_count; i += 2) {
      float ms;
      CUDA_CALL(cudaEventElapsedTime(&ms, ladder_events[i], ladder_events[i + 1]));
      ladder_ms_iter += static_cast<double>(ms);
    }
    ladder_ms_sum += ladder_ms_iter;

    // === Brakedown buffers: alloc (NOT timed), commit (timed), free (NOT timed). ===
    uint8_t*  iter_BD_leaves    = nullptr;
    uint8_t*  iter_BD_scratch_a = nullptr;
    uint8_t*  iter_BD_scratch_b = nullptr;
    uint8_t*  iter_BD_X_dev     = nullptr;
    uint32_t* iter_BD_Y_dev     = nullptr;
    bd_alloc(iter_BD_leaves, iter_BD_scratch_a, iter_BD_scratch_b,
             iter_BD_X_dev, iter_BD_Y_dev);

    GpuTimer t_brakedown;
    t_brakedown.start();
    encoder<BD_Config, BD_F>(BD_G_dev, iter_BD_X_dev, iter_BD_Y_dev);
    (void)merkle_blake3::build(
        reinterpret_cast<const BabyBear8*>(iter_BD_leaves),
        BD_N_total, iter_BD_scratch_a, iter_BD_scratch_b);
    t_brakedown.stop();
    const float brakedown_ms = t_brakedown.elapsed_ms();
    brakedown_ms_sum += brakedown_ms;

    bd_free(iter_BD_leaves, iter_BD_scratch_a, iter_BD_scratch_b);

    // Primary metric: per-proof total amortized time.
    //   gate_mul amortized over GPUBatches=1024 (= per-gate-check)
    // + perm_check amortized over PermBatches=64 (= per-perm-check)
    // + brakedown commit (one per proof at 4× hyperplonk scale)
    const double proof_ms = (gate_mul_ms_meas / GPUBatches)
                          + (perm_ms / PermBatches)
                          + brakedown_ms;
    state.SetIterationTime(proof_ms / 1000.0);
#else
    uint8_t*  iter_BD_leaves    = nullptr;
    uint8_t*  iter_BD_scratch_a = nullptr;
    uint8_t*  iter_BD_scratch_b = nullptr;
    uint8_t*  iter_BD_X_dev     = nullptr;
    uint32_t* iter_BD_Y_dev     = nullptr;
    bd_alloc(iter_BD_leaves, iter_BD_scratch_a, iter_BD_scratch_b,
             iter_BD_X_dev, iter_BD_Y_dev);

    GpuTimer t_brakedown;
    t_brakedown.start();
    encoder<BD_Config, BD_F>(BD_G_dev, iter_BD_X_dev, iter_BD_Y_dev);
    (void)merkle_blake3::build(
        reinterpret_cast<const BabyBear8*>(iter_BD_leaves),
        BD_N_total, iter_BD_scratch_a, iter_BD_scratch_b);
    t_brakedown.stop();
    const float brakedown_ms = t_brakedown.elapsed_ms();
    brakedown_ms_sum += brakedown_ms;

    bd_free(iter_BD_leaves, iter_BD_scratch_a, iter_BD_scratch_b);

    state.SetIterationTime(((gate_mul_ms_meas / GPUBatches) + brakedown_ms) / 1000.0);
#endif
    ++iter_count;
  }
#if HYPERPLONK_ENABLE_PERMUTATION
  cudaFree(f0_data); cudaFree(f1_data);
  cudaFree(g0_data); cudaFree(g1_data);
  cudaFree(r_set);
  for (uint32_t i = 0; i < LOG_PermScale; ++i) {
    cudaFree(tile_v0[i]);
    cudaFree(tile_v1[i]);
  }
  cudaFree(eq_scratch_a); cudaFree(eq_scratch_b);
  for (uint32_t i = 0; i < PersistLST; ++i) {
    cudaFree(persistent_v0[i]);
    cudaFree(persistent_v1[i]);
  }
  cudaFree(f1_t); cudaFree(f2_t);
  cudaFree(g1_t); cudaFree(g2_t);
  cudaFree(m1_t); cudaFree(m2_t);
  cudaFree(f_gpu); cudaFree(g_gpu); cudaFree(m_gpu);
  // Top-layer buffers are freed inside the timing loop; nothing to free here.
  cudaFree(r_ex_dummy); cudaFree(ir_ex_dummy);
  cudaFree(r_dummy);
  cudaFree(h_data_scratch);
  for (cudaEvent_t e : ladder_events) cudaEventDestroy(e);
#endif

  // ===== Brakedown cleanup =====
  // (BD_leaves / BD_scratch_a / BD_scratch_b are allocated+freed inside the
  // timing loop; only persistent G + X_host remain to clean up.)
  CUDA_CALL(cudaFreeHost(BD_X_host));
  BD_G_host.destroy();
  BD_G_dev.destroy_device();

  // Bytes processed: align with what the Time column measures.  When perm is
  // enabled, count Phase 1 (fgr_mul + ladder cascade) + Phase 2 (eq + per-layer
  // sumcheck) traffic.  When perm is disabled, fall back to the d3 sumcheck
  // per-batch formula.
#if HYPERPLONK_ENABLE_PERMUTATION
  // Per-iter HBM traffic estimate.  Counts each kernel's read+write to global
  // memory in bytes.  Reported via SetBytesProcessed; combined with
  // SetIterationTime (= per-perm wall-clock) it gives a per-perm bandwidth.
  //
  // NOTE: bytes_per_second is reported PER-PERM (matches the Time column).
  // To get total per-iter bandwidth, multiply by PermBatches=64.
  uint64_t perm_traffic_per_iter = 0;

  // STEP 0 fgr_mul: read 4·PermScale·BabyBear + write 2·PermScale·BabyBear8, PB batches.
  perm_traffic_per_iter += (uint64_t)4 * PermScale * sizeof(BabyBear)  * PermBatches;
  perm_traffic_per_iter += (uint64_t)2 * PermScale * sizeof(BabyBear8) * PermBatches;

  // STEP 0 cascade, scales c = 1..LPS-1: 2 sides × (read 2·CurScale + write CurScale) × BB8 × PB.
  for (uint32_t c = 1; c <= LOG_PermScale - 1; ++c) {
    const uint64_t cur_scale = (uint64_t)1u << c;
    perm_traffic_per_iter += (uint64_t)6 * cur_scale * sizeof(BabyBear8) * PermBatches;
  }

  // STEP 0 persistent D2D copy, scales ell=1..LST: 2 sides × (read + write) × CurScale × BB8 × PB.
  for (uint32_t l = 1; l <= PermLST && l <= LOG_PermScale; ++l) {
    const uint64_t cur_scale = (uint64_t)1u << l;
    perm_traffic_per_iter += (uint64_t)4 * cur_scale * sizeof(BabyBear8) * PermBatches;
  }

  // 1-group top region (only if LPS > LST): fgr_mul ONCE per sub-tile, cascade c=LST+1..LPS-1.
  // PB/OB sub-tiles each doing OB-batch work → total work covers PB batches.
  if (LOG_PermScale > PermLST) {
    perm_traffic_per_iter += (uint64_t)4 * PermScale * sizeof(BabyBear)  * PermBatches;
    perm_traffic_per_iter += (uint64_t)2 * PermScale * sizeof(BabyBear8) * PermBatches;
    for (uint32_t c = PermLST + 1; c <= LOG_PermScale - 1; ++c) {
      const uint64_t cur_scale = (uint64_t)1u << c;
      perm_traffic_per_iter += (uint64_t)6 * cur_scale * sizeof(BabyBear8) * PermBatches;
    }
  }

  // Per-layer sumcheck (Phase A + B + C, all rounds): for layer ℓ, sumcheck folds
  // from 2^ℓ → 2^1, each round reads/writes 3 polys.  Geometric sum ≈ 7·2^ℓ
  // (3 reads + 3 writes per element at peak round, falling off as scale halves;
  // eq is NOT built so no extra eq write).
  for (uint32_t l = 1; l <= LOG_PermScale; ++l) {
    const uint64_t cur_scale = (uint64_t)1u << l;
    perm_traffic_per_iter += (uint64_t)7 * cur_scale * sizeof(BabyBear8) * PermBatches;
  }

  // Per-perm portion = per-iter total / PermBatches.
  const uint64_t perm_traffic_per_perm = perm_traffic_per_iter / PermBatches;

  // Gate sumcheck (d3, GPUBatches=1024) traffic per gate check (per Hyperplonk):
  //   Σ_r ((Scale >> r) × 9/2 × BB8), r = 0..L-2.  ~9·Scale·BB8 per batch.
  uint64_t gate_traffic_per_check = 0;
  for (uint32_t r = 0; r < LOG_Scale - 1; ++r) {
    const uint64_t cur_scale = (uint64_t)(1u << LOG_Scale) >> r;
    gate_traffic_per_check += (cur_scale * 9 / 2) * sizeof(BabyBear8);
  }

  // Brakedown traffic per proof: encoder (X read + conv-G + Y write) + Merkle (leaves scanned once).
  const int64_t BD_nnz = BD_G_host.nnz();
  const uint64_t brakedown_traffic_per_proof =
      static_cast<uint64_t>(BD_nnz) * 2 * BD_Config::FSIZE * BD_Config::FSIZE  // d_weights_ext
    + static_cast<uint64_t>(BD_nnz) * sizeof(int)                              // indices
    + static_cast<uint64_t>(BD_x_bytes)                                        // X
    + static_cast<uint64_t>(BD_leaves_bytes);                                  // Merkle leaves

  // Total per-proof HBM traffic (matches Time = gate + perm amortized + brakedown).
  const uint64_t total_traffic_per_proof =
      perm_traffic_per_perm + gate_traffic_per_check + brakedown_traffic_per_proof;
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          total_traffic_per_proof);
#else
  constexpr uint32_t Rounds = LOG_Scale - 1;
  constexpr uint32_t Scale  = 1u << LOG_Scale;
  uint64_t fgm_traffic_per_batch = 0;
  for (uint32_t r = 0; r < Rounds; ++r) {
    const uint64_t cur_scale = (uint64_t)Scale >> r;
    fgm_traffic_per_batch += (cur_scale * 9 / 2) * sizeof(BabyBear8);
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          fgm_traffic_per_batch);
#endif

  // Output columns (per benchmark row):
  //   Time          = Hyperplonk amortized = gate/1024 + perm/64  (set via SetIterationTime)
  //   gate_mul_ms   = gate sumcheck amortized over GPUBatches=1024
  //   perm_ms       = perm protocol amortized over PermBatches=64
  //   bytes_per_second = per-Hyperplonk HBM traffic / per-Hyperplonk time
  //   scale         = 2^LOG_Scale (n, witness column length)
  state.counters["scale"]       = benchmark::Counter(static_cast<double>(1u << LOG_Scale));
  state.counters["bd_scale"]    = benchmark::Counter(static_cast<double>(1u << BD_LOG_N));
  state.counters["gate_mul_ms"] = benchmark::Counter(gate_mul_ms_meas / GPUBatches);
#if HYPERPLONK_ENABLE_PERMUTATION
  state.counters["perm_ms"]     = benchmark::Counter((perm_ms_sum / iter_count) / PermBatches);
#endif
  state.counters["brakedown_ms"] = benchmark::Counter(brakedown_ms_sum / iter_count);
}

static void BM_Proof(benchmark::State& state) {
  switch (state.range(0)) {
    case 20: run_proof<20>(state); break;
    case 21: run_proof<21>(state); break;
    case 22: run_proof<22>(state); break;
    case 23: run_proof<23>(state); break;
    case 24: run_proof<24>(state); break;
    case 25: run_proof<25>(state); break;
    default: state.SkipWithError(
        "unsupported LOG_Scale (allowed: 20..25; brakedown at LOG_Scale+2 means "
        "BD_LOG_N=27 at L=25; perm top buffers + brakedown alloc/free inside iter "
        "keeps peak ≤ 70 GiB on H100 80GB)"); break;
  }
}

static void ProofSweepArgs(benchmark::internal::Benchmark* b) {
  for (int log_n = 20; log_n <= 25; ++log_n) b->Args({log_n});
}

BENCHMARK(BM_Proof)
    ->Apply(ProofSweepArgs)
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
