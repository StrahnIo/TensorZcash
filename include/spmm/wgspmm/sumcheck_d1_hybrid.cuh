#ifndef __WGSPMM_SUMCHECK_D1_HYBRID_CUH__
#define __WGSPMM_SUMCHECK_D1_HYBRID_CUH__

// Hybrid degree-1 sumcheck driver: Tensor Core kernel for large-scale rounds,
// CUDA-core kernel for small-scale rounds.  Chunked/segmented like
// BM_SpMM_SUMCHECK so it scales to LOG_Scale = 25 with 1024 effective batches
// while keeping the ping-pong memory footprint bounded.
//
// Three phases (tuned for LOG_Scale=25 defaults):
//
//   Phase A (Tensor, "outer"):  rounds with CurLOG ∈ (LOG_Scale_Tensor, LOG_Scale]
//     - Ping-pong buffers  : Scale × OuterBatches   (e.g. 2^25 × 4)
//     - Per-round launches : (GPUBatches/OuterBatches) = 256 slices
//     - Last round stores into f1_tensor at slice offset, stitching 256
//       OuterBatches-slices into a single TensorBatches-layout buffer.
//
//   Phase B (Tensor, "middle"): rounds with CurLOG ∈ (LOG_Scale_GPU, LOG_Scale_Tensor]
//     - Ping-pong buffers  : Scale_Tensor × TensorBatches (e.g. 2^21 × 64)
//     - Per-round launches : (GPUBatches/TensorBatches) = 16 slices
//     - Last round stores into f_gpu at slice offset, stitching 16 slices
//       into a GPUBatches-layout buffer at stride Scale_GPU.
//
//   Phase C (CUDA-core, "inner"): rounds with CurLOG ∈ [2, LOG_Scale_GPU]
//     - Single buffer      : Scale_GPU × GPUBatches    (e.g. 2^14 × 1024)
//     - In-place fold via sumcheck_d1_gpu_kernel_strided.
//
// Fiat-Shamir: BLAKE3 per round.  Seed derivation runs ONCE at the start for
// all GPUBatches (no offset issues); per-round BLAKE3 derives from the prior
// round's reduced h.  For Phases A and B we derive r/h only for the slice's
// effective batches (pointer-offset into the global r/h_data arrays).
//
// Memory note: all (i, j) slices REUSE the same Phase-A ping-pong buffers, so
// only slice (0, 0) sees a pristine initial f.  This matches BM_SpMM_SUMCHECK:
// valid for throughput timing and for per-slice correctness of slice (0, 0),
// not for end-to-end 1024-batch correctness (which would require 1 TB of f).

#include <cstdint>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d1_tensor_test.cuh"
#include "utils/basic_utils.h"

namespace sumcheck_d1_hybrid {

// =========================================================================
// Device kernel: build extend(1-r), extend(r) byte tables for `batches` r's.
// Utils::extend is HOST_DEVICE_INLINE so this runs entirely on-device — no
// host/device round-trip during the timed region.
// Caller convention (matches sumcheck_d1_tensor_kernel_fixed):
//   r_ex[b]  = extend(1 - r[b])   ← "r-slot"  in the kernel
//   ir_ex[b] = extend(    r[b])   ← "ir-slot" in the kernel
// =========================================================================
__global__ void build_r_ex_kernel(const BabyBear8* r,
                                  uint8_t*         r_ex,
                                  uint8_t*         ir_ex,
                                  uint32_t         batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;
    constexpr uint32_t Fsize = sizeof(BabyBear8);
    const BabyBear8 one = Utils::from_poly_coeffs((uint32_t)1);
    Utils::extend(one - r[b], r_ex  + (size_t)b * 2 * Fsize * Fsize);
    Utils::extend(r[b],       ir_ex + (size_t)b * 2 * Fsize * Fsize);
}

// =========================================================================
// Workspace: all device buffers pre-allocated; run() does zero cudaMalloc
// and zero cudaMemcpy inside the timed region.
// =========================================================================
template <uint32_t LOG_Scale_,
          uint32_t GPUBatches_       = 1024,
          uint32_t TensorBatches_    = 64,
          uint32_t OuterBatches_     = 4,
          uint32_t LOG_Scale_Tensor_ = 21,
          uint32_t LOG_Scale_GPU_    = 14>
struct Workspace {
    static constexpr uint32_t LOG_Scale        = LOG_Scale_;
    static constexpr uint32_t GPUBatches       = GPUBatches_;
    static constexpr uint32_t TensorBatches    = TensorBatches_;
    static constexpr uint32_t OuterBatches     = OuterBatches_;
    static constexpr uint32_t LOG_Scale_Tensor = LOG_Scale_Tensor_;
    static constexpr uint32_t LOG_Scale_GPU    = LOG_Scale_GPU_;
    static constexpr uint32_t Rounds           = LOG_Scale - 1;

    static constexpr uint32_t Scale        = 1u << LOG_Scale;
    static constexpr uint32_t Scale_Tensor = 1u << LOG_Scale_Tensor;
    static constexpr uint32_t Scale_GPU    = 1u << LOG_Scale_GPU;
    static constexpr uint32_t Fsize        = sizeof(BabyBear8);

    static_assert(LOG_Scale        >  LOG_Scale_Tensor, "need Phase-A rounds");
    static_assert(LOG_Scale_Tensor >  LOG_Scale_GPU,    "need Phase-B rounds");
    static_assert(LOG_Scale_GPU    >= 9,                "Phase-C entry scale must satisfy CUDA kernel constraints");
    static_assert(GPUBatches    % TensorBatches == 0);
    static_assert(TensorBatches % OuterBatches  == 0);
    static_assert(LOG_Scale_Tensor > 8,                 "tensor kernel requires LOG_Scale > 8");

    // Phase A ping-pong (OuterBatches × Scale each).
    BabyBear8* f1         = nullptr;
    BabyBear8* f2         = nullptr;
    BabyBear8* f1_init    = nullptr;  // pristine copy of f1, for per-iteration reset

    // Phase B ping-pong (TensorBatches × Scale_Tensor each).
    BabyBear8* f1_tensor  = nullptr;
    BabyBear8* f2_tensor  = nullptr;

    // Phase C in-place (GPUBatches × Scale_GPU).
    BabyBear8* f_gpu      = nullptr;

    // Per-round Fiat-Shamir state (sized for all GPUBatches regardless of phase).
    BabyBear8* r_gpu      = nullptr;  // [Rounds × GPUBatches]
    uint8_t*   r_ex_gpu   = nullptr;  // [Rounds × GPUBatches × 2*Fsize*Fsize]
    uint8_t*   ir_ex_gpu  = nullptr;  // same
    uint64_t*  h_data_gpu = nullptr;  // [Rounds × GPUBatches × 16]
    BabyBear8* h_msg_gpu  = nullptr;  // [Rounds × GPUBatches × 2]

    void alloc() {
        CUDA_CALL(cudaMalloc(&f1,        sizeof(BabyBear8) * (uint64_t)Scale        * OuterBatches));
        CUDA_CALL(cudaMalloc(&f2,        sizeof(BabyBear8) * (uint64_t)Scale        * OuterBatches));
        CUDA_CALL(cudaMalloc(&f1_init,   sizeof(BabyBear8) * (uint64_t)Scale        * OuterBatches));
        CUDA_CALL(cudaMalloc(&f1_tensor, sizeof(BabyBear8) * (uint64_t)Scale_Tensor * TensorBatches));
        CUDA_CALL(cudaMalloc(&f2_tensor, sizeof(BabyBear8) * (uint64_t)Scale_Tensor * TensorBatches));
        CUDA_CALL(cudaMalloc(&f_gpu,     sizeof(BabyBear8) * (uint64_t)Scale_GPU    * GPUBatches));
        CUDA_CALL(cudaMalloc(&r_gpu,     sizeof(BabyBear8) * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&r_ex_gpu,  (size_t)2 * Fsize * Fsize * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&ir_ex_gpu, (size_t)2 * Fsize * Fsize * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&h_data_gpu,sizeof(uint64_t) * 16 * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&h_msg_gpu, sizeof(BabyBear8) * 2 * GPUBatches * Rounds));
    }

    void zero_h_data() const {
        CUDA_CALL(cudaMemset(h_data_gpu, 0, sizeof(uint64_t) * 16 * GPUBatches * Rounds));
    }

    // Restore f1 from the pristine copy so slice (0,0) sees correct initial data.
    // Cheap relative to the sumcheck itself; kept outside run() so the timed
    // region is pure kernel launches.
    void reset_f1_from_init() const {
        CUDA_CALL(cudaMemcpy(f1, f1_init,
                             sizeof(BabyBear8) * (uint64_t)Scale * OuterBatches,
                             cudaMemcpyDeviceToDevice));
    }

    void free() {
        cudaFree(f1);         f1         = nullptr;
        cudaFree(f2);         f2         = nullptr;
        cudaFree(f1_init);    f1_init    = nullptr;
        cudaFree(f1_tensor);  f1_tensor  = nullptr;
        cudaFree(f2_tensor);  f2_tensor  = nullptr;
        cudaFree(f_gpu);      f_gpu      = nullptr;
        cudaFree(r_gpu);      r_gpu      = nullptr;
        cudaFree(r_ex_gpu);   r_ex_gpu   = nullptr;
        cudaFree(ir_ex_gpu);  ir_ex_gpu  = nullptr;
        cudaFree(h_data_gpu); h_data_gpu = nullptr;
        cudaFree(h_msg_gpu);  h_msg_gpu  = nullptr;
    }
};

// =========================================================================
// Driver: three-phase chunked sumcheck with BLAKE3 Fiat-Shamir.
//
// Entry contract (all in ws):
//   * f1_init  contains OuterBatches batches of initial f at scale Scale
//   * h_data_gpu zeroed (call ws.zero_h_data() before run)
//
// Exit state:
//   * r_gpu[round][b] holds round r for effective batch b (∀ b in 0..GPUBatches)
//   * h_msg_gpu[round] holds reduced h pair for each effective batch
//
// Timing region: call ws.reset_f1_from_init() + ws.zero_h_data() BEFORE
// starting the GpuTimer, then launch run(ws) inside the timed region.
// =========================================================================
template <typename WS>
void run(WS& ws) {
    using namespace sumcheck_d1_blake3;  // derive_*_kernel, reduce_h_to_bb8_kernel, sumcheck_d1_gpu_kernel_strided

    constexpr uint32_t LOG_Scale        = WS::LOG_Scale;
    constexpr uint32_t GPUBatches       = WS::GPUBatches;
    constexpr uint32_t TensorBatches    = WS::TensorBatches;
    constexpr uint32_t OuterBatches     = WS::OuterBatches;
    constexpr uint32_t LOG_Scale_Tensor = WS::LOG_Scale_Tensor;
    constexpr uint32_t LOG_Scale_GPU    = WS::LOG_Scale_GPU;
    constexpr uint32_t Scale            = WS::Scale;
    constexpr uint32_t Scale_Tensor     = WS::Scale_Tensor;
    constexpr uint32_t Scale_GPU        = WS::Scale_GPU;
    constexpr uint32_t Rounds           = WS::Rounds;
    constexpr uint32_t Fsize            = WS::Fsize;

    constexpr uint32_t Rounds_A = LOG_Scale        - LOG_Scale_Tensor;  // e.g. 4
    constexpr uint32_t Rounds_B = LOG_Scale_Tensor - LOG_Scale_GPU;     // e.g. 7
    constexpr uint32_t Rounds_C = LOG_Scale_GPU    - 1;                 // e.g. 13
    static_assert(Rounds_A + Rounds_B + Rounds_C == Rounds);

    constexpr uint32_t DeriveThreads = 128;
    const uint32_t DeriveBlocksAll  = (GPUBatches + DeriveThreads - 1) / DeriveThreads;

    // Per-round pointer offset helpers.
    auto p_r      = [&](uint32_t rnd) { return ws.r_gpu      + (uint64_t)rnd * GPUBatches; };
    auto p_r_ex   = [&](uint32_t rnd) { return ws.r_ex_gpu   + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_ir_ex  = [&](uint32_t rnd) { return ws.ir_ex_gpu  + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_h_data = [&](uint32_t rnd) { return ws.h_data_gpu + (uint64_t)rnd * 16 * GPUBatches; };
    auto p_h_msg  = [&](uint32_t rnd) { return ws.h_msg_gpu  + (uint64_t)rnd * 2 * GPUBatches; };

    // Round 0 seed r for ALL GPUBatches in one launch.  derive_r_seed_kernel
    // hashes blake3(DS || batch_idx), using thread's global index as batch_idx
    // — so a single launch covers all effective batches correctly.
    derive_r_seed_kernel<<<DeriveBlocksAll, DeriveThreads>>>(p_r(0), GPUBatches);

    // -----------------------------------------------------------------------
    // Outer loop over i ∈ [0, GPUBatches/TensorBatches): each i processes a
    // 64-batch chunk through Phases A+B, ending with 64 folded results placed
    // into f_gpu at offset i*Scale_GPU*TensorBatches.
    // -----------------------------------------------------------------------
    for (uint32_t i = 0; i < GPUBatches / TensorBatches; ++i) {
        const uint32_t eff_base_i = i * TensorBatches;  // ∈ [0, GPUBatches)

        // ===== Phase A =====================================================
        // 16 (j) slices × 4 compile-time rounds.  Each slice has its own
        // self-contained FS chain across Rounds_A rounds.
        for (uint32_t j = 0; j < TensorBatches / OuterBatches; ++j) {
            const uint32_t eff_base_ij = eff_base_i + j * OuterBatches;
            const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ([&] {
                    constexpr uint32_t round_idx    = Is;            // 0..Rounds_A-1
                    constexpr uint32_t C_LOG_Scale  = LOG_Scale - Is;
                    constexpr bool     is_last_A    = (round_idx == Rounds_A - 1);

                    // --- r derivation for these 4 batches -------------------
                    // Plain `if` (not `if constexpr`) — GCC 11 has an ICE in
                    // pack-expansion when a generic lambda body contains
                    // `if constexpr` dependent on the pack parameter.
                    // `round_idx` is constexpr so the branch still folds at -O.
                    if (round_idx > 0) {
                        // h_msg_prev[eff_base_ij:+4] → r[round_idx][eff_base_ij:+4]
                        derive_r_kernel<<<1, OuterBatches>>>(
                            p_h_msg(round_idx - 1) + eff_base_ij * 2,
                            p_r(round_idx) + eff_base_ij,
                            OuterBatches);
                    }
                    // (round_idx == 0: r already seeded by top-level launch.)

                    // --- Extend r → r_ex, ir_ex (4 batches) -----------------
                    build_r_ex_kernel<<<1, OuterBatches>>>(
                        p_r(round_idx) + eff_base_ij,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        OuterBatches);

                    // --- Ping-pong I/O buffer selection ---------------------
                    // Is=0: f1→f2, Is=1: f2→f1, Is=2: f1→f2, Is=3: f2→f1_tensor_slot
                    BabyBear8* f_in  = (Is % 2 == 0) ? ws.f1 : ws.f2;
                    BabyBear8* f_out;
                    if (is_last_A) {
                        // Stitch into f1_tensor at this slice's offset.
                        f_out = ws.f1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                    } else {
                        f_out = (Is % 2 == 0) ? ws.f2 : ws.f1;
                    }

                    // --- Tensor-core fold at C_LOG_Scale --------------------
                    sumcheck_d1_tensor_test::sumcheck_d1_tensor_kernel_fixed<C_LOG_Scale, OuterBatches>(
                        f_in, f_out,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        p_h_data(round_idx) + eff_base_ij * 16);

                    // --- Reduce h_data → h_msg (4 batches) ------------------
                    reduce_h_to_bb8_kernel<<<1, OuterBatches>>>(
                        p_h_data(round_idx) + eff_base_ij * 16,
                        p_h_msg(round_idx)  + eff_base_ij * 2,
                        OuterBatches);
                }(), ...);
            }(std::make_index_sequence<Rounds_A>{});
        }

        // ===== Phase B =====================================================
        // 7 compile-time rounds on the 64-batch f1_tensor slice for this i.
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ([&] {
                constexpr uint32_t round_idx   = Rounds_A + Is;
                constexpr uint32_t C_LOG_Scale = LOG_Scale_Tensor - Is;
                constexpr bool     is_last_B   = (Is == Rounds_B - 1);
                const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

                // Derive r for 64 batches from prior round's h_msg.
                uint32_t blks = (TensorBatches + DeriveThreads - 1) / DeriveThreads;
                derive_r_kernel<<<blks, DeriveThreads>>>(
                    p_h_msg(round_idx - 1) + eff_base_i * 2,
                    p_r(round_idx) + eff_base_i,
                    TensorBatches);

                build_r_ex_kernel<<<blks, DeriveThreads>>>(
                    p_r(round_idx) + eff_base_i,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    TensorBatches);

                // Ping-pong within Phase B — Is=0 reads from f1_tensor (Phase A output).
                BabyBear8* f_in  = (Is % 2 == 0) ? ws.f1_tensor : ws.f2_tensor;
                BabyBear8* f_out;
                if (is_last_B) {
                    // Stitch into f_gpu at this i's offset.
                    f_out = ws.f_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                } else {
                    f_out = (Is % 2 == 0) ? ws.f2_tensor : ws.f1_tensor;
                }

                sumcheck_d1_tensor_test::sumcheck_d1_tensor_kernel_fixed<C_LOG_Scale, TensorBatches>(
                    f_in, f_out,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    p_h_data(round_idx) + eff_base_i * 16);

                reduce_h_to_bb8_kernel<<<blks, DeriveThreads>>>(
                    p_h_data(round_idx) + eff_base_i * 16,
                    p_h_msg(round_idx)  + eff_base_i * 2,
                    TensorBatches);
            }(), ...);
        }(std::make_index_sequence<Rounds_B>{});
    }

    // ===== Phase C =========================================================
    // In-place CUDA-core folds on f_gpu for GPUBatches=1024 at stride Scale_GPU.
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        ([&] {
            constexpr uint32_t round_idx   = Rounds_A + Rounds_B + Is;
            constexpr uint32_t C_LOG_Scale = LOG_Scale_GPU - Is;
            constexpr uint32_t CurScale    = 1u << C_LOG_Scale;
            constexpr uint32_t QuarScale   = CurScale / 4;
            constexpr uint32_t BlocksPerBatch = (GPUBatches > 1024) ? 1u : (1024u / GPUBatches);
            constexpr uint32_t Threads     = QuarScale > 128 ? 128 :
                                             (QuarScale < 8 ? 8 : QuarScale);

            // Derive r from prior round's h_msg (all GPUBatches).
            derive_r_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_msg(round_idx - 1), p_r(round_idx), GPUBatches);

            dim3 grid(BlocksPerBatch, GPUBatches);
            dim3 block(Threads);
            sumcheck_d1_gpu_kernel_strided<<<grid, block,
                                             sizeof(BabyBear8) * Threads * 2>>>(
                ws.f_gpu, p_h_data(round_idx), p_r(round_idx),
                QuarScale, /*batch_stride=*/Scale_GPU);

            reduce_h_to_bb8_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_data(round_idx), p_h_msg(round_idx), GPUBatches);
        }(), ...);
    }(std::make_index_sequence<Rounds_C>{});
}

// =========================================================================
// Rand-only companion to run(): launches ONLY the Fiat-Shamir / RNG-prep
// kernels (derive_r_seed, derive_r, build_r_ex, reduce_h_to_bb8) in exactly
// the same per-phase launch pattern as run().  Skips all tensor-core and
// CUDA-core sumcheck folds.  Intended for decomposed timing — the value of
// h_data / h_msg being stale is irrelevant for measurement, since the rand
// kernels' runtime depends only on launch shape, not on operand values.
// =========================================================================
template <typename WS>
void run_rand_only(WS& ws) {
    using namespace sumcheck_d1_blake3;

    constexpr uint32_t LOG_Scale        = WS::LOG_Scale;
    constexpr uint32_t GPUBatches       = WS::GPUBatches;
    constexpr uint32_t TensorBatches    = WS::TensorBatches;
    constexpr uint32_t OuterBatches     = WS::OuterBatches;
    constexpr uint32_t LOG_Scale_Tensor = WS::LOG_Scale_Tensor;
    constexpr uint32_t LOG_Scale_GPU    = WS::LOG_Scale_GPU;
    constexpr uint32_t Rounds           = WS::Rounds;
    constexpr uint32_t Fsize            = WS::Fsize;

    constexpr uint32_t Rounds_A = LOG_Scale        - LOG_Scale_Tensor;
    constexpr uint32_t Rounds_B = LOG_Scale_Tensor - LOG_Scale_GPU;
    constexpr uint32_t Rounds_C = LOG_Scale_GPU    - 1;
    static_assert(Rounds_A + Rounds_B + Rounds_C == Rounds);

    constexpr uint32_t DeriveThreads = 128;
    const uint32_t DeriveBlocksAll = (GPUBatches + DeriveThreads - 1) / DeriveThreads;

    auto p_r      = [&](uint32_t rnd) { return ws.r_gpu      + (uint64_t)rnd * GPUBatches; };
    auto p_r_ex   = [&](uint32_t rnd) { return ws.r_ex_gpu   + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_ir_ex  = [&](uint32_t rnd) { return ws.ir_ex_gpu  + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_h_data = [&](uint32_t rnd) { return ws.h_data_gpu + (uint64_t)rnd * 16 * GPUBatches; };
    auto p_h_msg  = [&](uint32_t rnd) { return ws.h_msg_gpu  + (uint64_t)rnd * 2 * GPUBatches; };

    derive_r_seed_kernel<<<DeriveBlocksAll, DeriveThreads>>>(p_r(0), GPUBatches);

    for (uint32_t i = 0; i < GPUBatches / TensorBatches; ++i) {
        const uint32_t eff_base_i = i * TensorBatches;

        for (uint32_t j = 0; j < TensorBatches / OuterBatches; ++j) {
            const uint32_t eff_base_ij = eff_base_i + j * OuterBatches;
            const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ([&] {
                    constexpr uint32_t round_idx = Is;
                    if (round_idx > 0) {
                        derive_r_kernel<<<1, OuterBatches>>>(
                            p_h_msg(round_idx - 1) + eff_base_ij * 2,
                            p_r(round_idx) + eff_base_ij,
                            OuterBatches);
                    }
                    build_r_ex_kernel<<<1, OuterBatches>>>(
                        p_r(round_idx) + eff_base_ij,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        OuterBatches);
                    reduce_h_to_bb8_kernel<<<1, OuterBatches>>>(
                        p_h_data(round_idx) + eff_base_ij * 16,
                        p_h_msg(round_idx)  + eff_base_ij * 2,
                        OuterBatches);
                }(), ...);
            }(std::make_index_sequence<Rounds_A>{});
        }

        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ([&] {
                constexpr uint32_t round_idx = Rounds_A + Is;
                const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;
                uint32_t blks = (TensorBatches + DeriveThreads - 1) / DeriveThreads;

                derive_r_kernel<<<blks, DeriveThreads>>>(
                    p_h_msg(round_idx - 1) + eff_base_i * 2,
                    p_r(round_idx) + eff_base_i,
                    TensorBatches);
                build_r_ex_kernel<<<blks, DeriveThreads>>>(
                    p_r(round_idx) + eff_base_i,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    TensorBatches);
                reduce_h_to_bb8_kernel<<<blks, DeriveThreads>>>(
                    p_h_data(round_idx) + eff_base_i * 16,
                    p_h_msg(round_idx)  + eff_base_i * 2,
                    TensorBatches);
            }(), ...);
        }(std::make_index_sequence<Rounds_B>{});
    }

    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        ([&] {
            constexpr uint32_t round_idx = Rounds_A + Rounds_B + Is;
            derive_r_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_msg(round_idx - 1), p_r(round_idx), GPUBatches);
            reduce_h_to_bb8_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_data(round_idx), p_h_msg(round_idx), GPUBatches);
        }(), ...);
    }(std::make_index_sequence<Rounds_C>{});
}

}  // namespace sumcheck_d1_hybrid

#endif  // __WGSPMM_SUMCHECK_D1_HYBRID_CUH__
