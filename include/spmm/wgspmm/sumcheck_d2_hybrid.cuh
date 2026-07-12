#ifndef __WGSPMM_SUMCHECK_D2_HYBRID_CUH__
#define __WGSPMM_SUMCHECK_D2_HYBRID_CUH__

// Hybrid degree-2 sumcheck driver — mirror of sumcheck_d1_hybrid, scaled to
// LOG_Scale=25 with 1024 effective batches.  Same three-phase structure; the
// D2 differences relative to D1 are:
//
//   * Two input polynomials f, g at every scale (Phase A/B have 2× the
//     ping-pong buffers; Phase C holds f and g side-by-side in f_gpu/g_gpu).
//   * Per-round h message is 3 BabyBear8 (h(0), h(1), h(2)) — so h_data is 24
//     uint64/batch, h_msg is 3/batch, and BLAKE3 derive hashes 96 bytes.
//   * sumcheck_d2_tensor_kernel_fixed writes folded df/dg OUT-OF-PLACE into
//     two separate buffers (matches D1's d output pattern).
//   * CUDA-core kernel (sumcheck_d2_gpu_kernel_strided) needs 3× smem slots
//     per block (for h(0), h(1), h(2) tree reduction) — already sized by
//     `sizeof(BabyBear8) * Threads * 3` at the launch site.
//
// Phase cutoffs are the same: LOG_Scale_Tensor=21, LOG_Scale_GPU=14.

#include <cstdint>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d1_hybrid.cuh"      // reuse build_r_ex_kernel
#include "spmm/wgspmm/sumcheck_d2_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d2_tensor_test.cuh"
#include "utils/basic_utils.h"

namespace sumcheck_d2_hybrid {

// =========================================================================
// Workspace: all device buffers pre-allocated.  run() is pure kernel launches.
// Memory budget at LOG_Scale=25 defaults: ~41 GiB (f_set ~12 GiB, g_set
// ~12 GiB, f/g_tensor ~16 GiB, f/g_gpu ~1 GiB, plus small Fiat-Shamir state).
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

    // Phase A ping-pong (OuterBatches × Scale each), one set for f and one for g.
    BabyBear8* f1 = nullptr;    BabyBear8* g1 = nullptr;
    BabyBear8* f2 = nullptr;    BabyBear8* g2 = nullptr;
    BabyBear8* f1_init = nullptr;
    BabyBear8* g1_init = nullptr;

    // Phase B ping-pong (TensorBatches × Scale_Tensor each).
    BabyBear8* f1_tensor = nullptr;  BabyBear8* g1_tensor = nullptr;
    BabyBear8* f2_tensor = nullptr;  BabyBear8* g2_tensor = nullptr;

    // Phase C in-place (GPUBatches × Scale_GPU).
    BabyBear8* f_gpu = nullptr;  BabyBear8* g_gpu = nullptr;

    // Per-round Fiat-Shamir state (sized for GPUBatches regardless of phase).
    BabyBear8* r_gpu      = nullptr;  // [Rounds × GPUBatches]
    uint8_t*   r_ex_gpu   = nullptr;  // [Rounds × GPUBatches × 2*Fsize*Fsize]
    uint8_t*   ir_ex_gpu  = nullptr;
    uint64_t*  h_data_gpu = nullptr;  // [Rounds × GPUBatches × 24]
    BabyBear8* h_msg_gpu  = nullptr;  // [Rounds × GPUBatches × 3]

    void alloc() {
        const uint64_t f_outer = sizeof(BabyBear8) * (uint64_t)Scale        * OuterBatches;
        const uint64_t f_tens  = sizeof(BabyBear8) * (uint64_t)Scale_Tensor * TensorBatches;
        const uint64_t f_gpu_b = sizeof(BabyBear8) * (uint64_t)Scale_GPU    * GPUBatches;

        CUDA_CALL(cudaMalloc(&f1,        f_outer));
        CUDA_CALL(cudaMalloc(&f2,        f_outer));
        CUDA_CALL(cudaMalloc(&f1_init,   f_outer));
        CUDA_CALL(cudaMalloc(&g1,        f_outer));
        CUDA_CALL(cudaMalloc(&g2,        f_outer));
        CUDA_CALL(cudaMalloc(&g1_init,   f_outer));
        CUDA_CALL(cudaMalloc(&f1_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&f2_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&g1_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&g2_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&f_gpu,     f_gpu_b));
        CUDA_CALL(cudaMalloc(&g_gpu,     f_gpu_b));
        CUDA_CALL(cudaMalloc(&r_gpu,     sizeof(BabyBear8) * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&r_ex_gpu,  (size_t)2 * Fsize * Fsize * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&ir_ex_gpu, (size_t)2 * Fsize * Fsize * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&h_data_gpu,sizeof(uint64_t) * 24 * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&h_msg_gpu, sizeof(BabyBear8) * 3 * GPUBatches * Rounds));
    }

    void zero_h_data() const {
        CUDA_CALL(cudaMemset(h_data_gpu, 0, sizeof(uint64_t) * 24 * GPUBatches * Rounds));
    }

    void reset_f_from_init() const {
        const uint64_t bytes = sizeof(BabyBear8) * (uint64_t)Scale * OuterBatches;
        CUDA_CALL(cudaMemcpy(f1, f1_init, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CALL(cudaMemcpy(g1, g1_init, bytes, cudaMemcpyDeviceToDevice));
    }

    void free() {
        cudaFree(f1);         f1         = nullptr;
        cudaFree(f2);         f2         = nullptr;
        cudaFree(f1_init);    f1_init    = nullptr;
        cudaFree(g1);         g1         = nullptr;
        cudaFree(g2);         g2         = nullptr;
        cudaFree(g1_init);    g1_init    = nullptr;
        cudaFree(f1_tensor);  f1_tensor  = nullptr;
        cudaFree(f2_tensor);  f2_tensor  = nullptr;
        cudaFree(g1_tensor);  g1_tensor  = nullptr;
        cudaFree(g2_tensor);  g2_tensor  = nullptr;
        cudaFree(f_gpu);      f_gpu      = nullptr;
        cudaFree(g_gpu);      g_gpu      = nullptr;
        cudaFree(r_gpu);      r_gpu      = nullptr;
        cudaFree(r_ex_gpu);   r_ex_gpu   = nullptr;
        cudaFree(ir_ex_gpu);  ir_ex_gpu  = nullptr;
        cudaFree(h_data_gpu); h_data_gpu = nullptr;
        cudaFree(h_msg_gpu);  h_msg_gpu  = nullptr;
    }
};

// =========================================================================
// Driver: mirrors sumcheck_d1_hybrid::run but with {f, g} throughout and D2
// Fiat-Shamir (3-point h → 96-byte BLAKE3 input).
// =========================================================================
template <typename WS>
void run(WS& ws) {
    constexpr uint32_t LOG_Scale        = WS::LOG_Scale;
    constexpr uint32_t GPUBatches       = WS::GPUBatches;
    constexpr uint32_t TensorBatches    = WS::TensorBatches;
    constexpr uint32_t OuterBatches     = WS::OuterBatches;
    constexpr uint32_t LOG_Scale_Tensor = WS::LOG_Scale_Tensor;
    constexpr uint32_t LOG_Scale_GPU    = WS::LOG_Scale_GPU;
    constexpr uint32_t Scale_Tensor     = WS::Scale_Tensor;
    constexpr uint32_t Scale_GPU        = WS::Scale_GPU;
    constexpr uint32_t Rounds           = WS::Rounds;
    constexpr uint32_t Fsize            = WS::Fsize;

    constexpr uint32_t Rounds_A = LOG_Scale        - LOG_Scale_Tensor;
    constexpr uint32_t Rounds_B = LOG_Scale_Tensor - LOG_Scale_GPU;
    constexpr uint32_t Rounds_C = LOG_Scale_GPU    - 1;
    static_assert(Rounds_A + Rounds_B + Rounds_C == Rounds);

    constexpr uint32_t DeriveThreads = 128;
    const uint32_t DeriveBlocksAll  = (GPUBatches + DeriveThreads - 1) / DeriveThreads;

    // Per-round pointer helpers.
    auto p_r      = [&](uint32_t rnd) { return ws.r_gpu      + (uint64_t)rnd * GPUBatches; };
    auto p_r_ex   = [&](uint32_t rnd) { return ws.r_ex_gpu   + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_ir_ex  = [&](uint32_t rnd) { return ws.ir_ex_gpu  + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_h_data = [&](uint32_t rnd) { return ws.h_data_gpu + (uint64_t)rnd * 24 * GPUBatches; };
    auto p_h_msg  = [&](uint32_t rnd) { return ws.h_msg_gpu  + (uint64_t)rnd * 3 * GPUBatches; };

    // Round 0 seed r for ALL GPUBatches (single launch, thread-idx = batch-idx).
    sumcheck_d2_blake3::derive_r_seed_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
        p_r(0), GPUBatches);

    for (uint32_t i = 0; i < GPUBatches / TensorBatches; ++i) {
        const uint32_t eff_base_i = i * TensorBatches;

        // ===== Phase A ===== 16 (j) slices × Rounds_A compile-time rounds ===
        for (uint32_t j = 0; j < TensorBatches / OuterBatches; ++j) {
            const uint32_t eff_base_ij  = eff_base_i + j * OuterBatches;
            const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ([&] {
                    constexpr uint32_t round_idx   = Is;
                    constexpr uint32_t C_LOG_Scale = LOG_Scale - Is;
                    constexpr bool     is_last_A   = (round_idx == Rounds_A - 1);

                    // --- r derivation ---------------------------------------
                    if (round_idx > 0) {
                        sumcheck_d2_blake3::derive_r_kernel<<<1, OuterBatches>>>(
                            p_h_msg(round_idx - 1) + eff_base_ij * 3,
                            p_r(round_idx) + eff_base_ij,
                            OuterBatches);
                    }

                    // --- r extend (reuse D1 hybrid's kernel) ----------------
                    sumcheck_d1_hybrid::build_r_ex_kernel<<<1, OuterBatches>>>(
                        p_r(round_idx) + eff_base_ij,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        OuterBatches);

                    // --- Ping-pong I/O for f and g --------------------------
                    BabyBear8* f_in = (Is % 2 == 0) ? ws.f1 : ws.f2;
                    BabyBear8* g_in = (Is % 2 == 0) ? ws.g1 : ws.g2;
                    BabyBear8* f_out;  BabyBear8* g_out;
                    if (is_last_A) {
                        f_out = ws.f1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                        g_out = ws.g1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                    } else {
                        f_out = (Is % 2 == 0) ? ws.f2 : ws.f1;
                        g_out = (Is % 2 == 0) ? ws.g2 : ws.g1;
                    }

                    // --- Tensor-core D2 fold --------------------------------
                    sumcheck_d2_tensor_test::sumcheck_d2_tensor_kernel_fixed<C_LOG_Scale, OuterBatches>(
                        f_in, g_in, f_out, g_out,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        p_h_data(round_idx) + eff_base_ij * 24);

                    // --- Reduce h_data → h_msg (3-point) --------------------
                    sumcheck_d2_blake3::reduce_h_to_bb8_kernel<<<1, OuterBatches>>>(
                        p_h_data(round_idx) + eff_base_ij * 24,
                        p_h_msg(round_idx)  + eff_base_ij * 3,
                        OuterBatches);
                }(), ...);
            }(std::make_index_sequence<Rounds_A>{});
        }

        // ===== Phase B ===== Rounds_B compile-time rounds on 64-batch chunk =
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ([&] {
                constexpr uint32_t round_idx   = Rounds_A + Is;
                constexpr uint32_t C_LOG_Scale = LOG_Scale_Tensor - Is;
                constexpr bool     is_last_B   = (Is == Rounds_B - 1);
                const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

                uint32_t blks = (TensorBatches + DeriveThreads - 1) / DeriveThreads;
                sumcheck_d2_blake3::derive_r_kernel<<<blks, DeriveThreads>>>(
                    p_h_msg(round_idx - 1) + eff_base_i * 3,
                    p_r(round_idx) + eff_base_i,
                    TensorBatches);

                sumcheck_d1_hybrid::build_r_ex_kernel<<<blks, DeriveThreads>>>(
                    p_r(round_idx) + eff_base_i,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    TensorBatches);

                BabyBear8* f_in = (Is % 2 == 0) ? ws.f1_tensor : ws.f2_tensor;
                BabyBear8* g_in = (Is % 2 == 0) ? ws.g1_tensor : ws.g2_tensor;
                BabyBear8* f_out;  BabyBear8* g_out;
                if (is_last_B) {
                    f_out = ws.f_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                    g_out = ws.g_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                } else {
                    f_out = (Is % 2 == 0) ? ws.f2_tensor : ws.f1_tensor;
                    g_out = (Is % 2 == 0) ? ws.g2_tensor : ws.g1_tensor;
                }

                sumcheck_d2_tensor_test::sumcheck_d2_tensor_kernel_fixed<C_LOG_Scale, TensorBatches>(
                    f_in, g_in, f_out, g_out,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    p_h_data(round_idx) + eff_base_i * 24);

                sumcheck_d2_blake3::reduce_h_to_bb8_kernel<<<blks, DeriveThreads>>>(
                    p_h_data(round_idx) + eff_base_i * 24,
                    p_h_msg(round_idx)  + eff_base_i * 3,
                    TensorBatches);
            }(), ...);
        }(std::make_index_sequence<Rounds_B>{});
    }

    // ===== Phase C ===== in-place CUDA-core folds on f_gpu, g_gpu ==========
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        ([&] {
            constexpr uint32_t round_idx   = Rounds_A + Rounds_B + Is;
            constexpr uint32_t C_LOG_Scale = LOG_Scale_GPU - Is;
            constexpr uint32_t CurScale    = 1u << C_LOG_Scale;
            constexpr uint32_t QuarScale   = CurScale / 4;
            constexpr uint32_t BlocksPerBatch = (GPUBatches > 1024) ? 1u : (1024u / GPUBatches);
            constexpr uint32_t Threads     = QuarScale > 128 ? 128 :
                                             (QuarScale < 8 ? 8 : QuarScale);

            sumcheck_d2_blake3::derive_r_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_msg(round_idx - 1), p_r(round_idx), GPUBatches);

            dim3 grid(BlocksPerBatch, GPUBatches);
            dim3 block(Threads);
            // D2 CUDA kernel needs 3 smem slots per thread (h(0), h(1), h(2)).
            sumcheck_d2_blake3::sumcheck_d2_gpu_kernel_strided<<<grid, block,
                                                                 sizeof(BabyBear8) * Threads * 3>>>(
                ws.f_gpu, ws.g_gpu, p_h_data(round_idx), p_r(round_idx),
                QuarScale, /*batch_stride=*/Scale_GPU);

            sumcheck_d2_blake3::reduce_h_to_bb8_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_data(round_idx), p_h_msg(round_idx), GPUBatches);
        }(), ...);
    }(std::make_index_sequence<Rounds_C>{});
}

// =========================================================================
// Timing probe: replays ONLY the outer `for i` loop body from run() —
// i.e. full Phase A + Phase B across all 16 i-slices — and skips Phase C.
// Same launch shape + operand topology as run(), so elapsed time reflects
// the real wall-clock contribution of the outer loop.  Values computed in
// h_data / ping-pong buffers are irrelevant for timing.
// =========================================================================
template <typename WS>
void run_outer_only(WS& ws) {
    constexpr uint32_t LOG_Scale        = WS::LOG_Scale;
    constexpr uint32_t GPUBatches       = WS::GPUBatches;
    constexpr uint32_t TensorBatches    = WS::TensorBatches;
    constexpr uint32_t OuterBatches     = WS::OuterBatches;
    constexpr uint32_t LOG_Scale_Tensor = WS::LOG_Scale_Tensor;
    constexpr uint32_t LOG_Scale_GPU    = WS::LOG_Scale_GPU;
    constexpr uint32_t Scale_Tensor     = WS::Scale_Tensor;
    constexpr uint32_t Scale_GPU        = WS::Scale_GPU;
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
    auto p_h_data = [&](uint32_t rnd) { return ws.h_data_gpu + (uint64_t)rnd * 24 * GPUBatches; };
    auto p_h_msg  = [&](uint32_t rnd) { return ws.h_msg_gpu  + (uint64_t)rnd * 3 * GPUBatches; };

    sumcheck_d2_blake3::derive_r_seed_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
        p_r(0), GPUBatches);

    for (uint32_t i = 0; i < GPUBatches / TensorBatches; ++i) {
        const uint32_t eff_base_i = i * TensorBatches;

        for (uint32_t j = 0; j < TensorBatches / OuterBatches; ++j) {
            const uint32_t eff_base_ij  = eff_base_i + j * OuterBatches;
            const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ([&] {
                    constexpr uint32_t round_idx   = Is;
                    constexpr uint32_t C_LOG_Scale = LOG_Scale - Is;
                    constexpr bool     is_last_A   = (round_idx == Rounds_A - 1);

                    if (round_idx > 0) {
                        sumcheck_d2_blake3::derive_r_kernel<<<1, OuterBatches>>>(
                            p_h_msg(round_idx - 1) + eff_base_ij * 3,
                            p_r(round_idx) + eff_base_ij,
                            OuterBatches);
                    }
                    sumcheck_d1_hybrid::build_r_ex_kernel<<<1, OuterBatches>>>(
                        p_r(round_idx) + eff_base_ij,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        OuterBatches);

                    BabyBear8* f_in = (Is % 2 == 0) ? ws.f1 : ws.f2;
                    BabyBear8* g_in = (Is % 2 == 0) ? ws.g1 : ws.g2;
                    BabyBear8* f_out;  BabyBear8* g_out;
                    if (is_last_A) {
                        f_out = ws.f1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                        g_out = ws.g1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                    } else {
                        f_out = (Is % 2 == 0) ? ws.f2 : ws.f1;
                        g_out = (Is % 2 == 0) ? ws.g2 : ws.g1;
                    }

                    sumcheck_d2_tensor_test::sumcheck_d2_tensor_kernel_fixed<C_LOG_Scale, OuterBatches>(
                        f_in, g_in, f_out, g_out,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        p_h_data(round_idx) + eff_base_ij * 24);

                    sumcheck_d2_blake3::reduce_h_to_bb8_kernel<<<1, OuterBatches>>>(
                        p_h_data(round_idx) + eff_base_ij * 24,
                        p_h_msg(round_idx)  + eff_base_ij * 3,
                        OuterBatches);
                }(), ...);
            }(std::make_index_sequence<Rounds_A>{});
        }

        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ([&] {
                constexpr uint32_t round_idx   = Rounds_A + Is;
                constexpr uint32_t C_LOG_Scale = LOG_Scale_Tensor - Is;
                constexpr bool     is_last_B   = (Is == Rounds_B - 1);
                const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

                uint32_t blks = (TensorBatches + DeriveThreads - 1) / DeriveThreads;
                sumcheck_d2_blake3::derive_r_kernel<<<blks, DeriveThreads>>>(
                    p_h_msg(round_idx - 1) + eff_base_i * 3,
                    p_r(round_idx) + eff_base_i,
                    TensorBatches);

                sumcheck_d1_hybrid::build_r_ex_kernel<<<blks, DeriveThreads>>>(
                    p_r(round_idx) + eff_base_i,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    TensorBatches);

                BabyBear8* f_in = (Is % 2 == 0) ? ws.f1_tensor : ws.f2_tensor;
                BabyBear8* g_in = (Is % 2 == 0) ? ws.g1_tensor : ws.g2_tensor;
                BabyBear8* f_out;  BabyBear8* g_out;
                if (is_last_B) {
                    f_out = ws.f_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                    g_out = ws.g_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                } else {
                    f_out = (Is % 2 == 0) ? ws.f2_tensor : ws.f1_tensor;
                    g_out = (Is % 2 == 0) ? ws.g2_tensor : ws.g1_tensor;
                }

                sumcheck_d2_tensor_test::sumcheck_d2_tensor_kernel_fixed<C_LOG_Scale, TensorBatches>(
                    f_in, g_in, f_out, g_out,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    p_h_data(round_idx) + eff_base_i * 24);

                sumcheck_d2_blake3::reduce_h_to_bb8_kernel<<<blks, DeriveThreads>>>(
                    p_h_data(round_idx) + eff_base_i * 24,
                    p_h_msg(round_idx)  + eff_base_i * 3,
                    TensorBatches);
            }(), ...);
        }(std::make_index_sequence<Rounds_B>{});
    }
    // Phase C intentionally skipped.
}

// =========================================================================
// Timing probe: launches ONLY the build_r_ex_kernel calls in the exact same
// launch pattern as run() — Phase A (per-slice, OuterBatches wide) and
// Phase B (per-i, TensorBatches wide).  Phase C has no build_r_ex.  Used to
// measure the "r-extend" preprocessing cost in isolation.  Reads r_gpu /
// writes r_ex_gpu & ir_ex_gpu; values are irrelevant since kernel runtime
// depends only on launch shape.
// =========================================================================
template <typename WS>
void run_build_r_ex_only(WS& ws) {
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

    auto p_r      = [&](uint32_t rnd) { return ws.r_gpu      + (uint64_t)rnd * GPUBatches; };
    auto p_r_ex   = [&](uint32_t rnd) { return ws.r_ex_gpu   + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_ir_ex  = [&](uint32_t rnd) { return ws.ir_ex_gpu  + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };

    for (uint32_t i = 0; i < GPUBatches / TensorBatches; ++i) {
        const uint32_t eff_base_i = i * TensorBatches;

        for (uint32_t j = 0; j < TensorBatches / OuterBatches; ++j) {
            const uint32_t eff_base_ij  = eff_base_i + j * OuterBatches;
            const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ([&] {
                    constexpr uint32_t round_idx = Is;
                    sumcheck_d1_hybrid::build_r_ex_kernel<<<1, OuterBatches>>>(
                        p_r(round_idx) + eff_base_ij,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        OuterBatches);
                }(), ...);
            }(std::make_index_sequence<Rounds_A>{});
        }

        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ([&] {
                constexpr uint32_t round_idx = Rounds_A + Is;
                const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;
                uint32_t blks = (TensorBatches + DeriveThreads - 1) / DeriveThreads;
                sumcheck_d1_hybrid::build_r_ex_kernel<<<blks, DeriveThreads>>>(
                    p_r(round_idx) + eff_base_i,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    TensorBatches);
            }(), ...);
        }(std::make_index_sequence<Rounds_B>{});
    }
    // Phase C has no build_r_ex launches.
}

}  // namespace sumcheck_d2_hybrid

#endif  // __WGSPMM_SUMCHECK_D2_HYBRID_CUH__
