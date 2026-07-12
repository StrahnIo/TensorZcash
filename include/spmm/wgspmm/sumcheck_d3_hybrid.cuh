#ifndef __WGSPMM_SUMCHECK_D3_HYBRID_CUH__
#define __WGSPMM_SUMCHECK_D3_HYBRID_CUH__

// Hybrid degree-3 sumcheck driver — mirror of sumcheck_d2_hybrid, extended
// with a third polynomial m and a 4-point h message.  Differences from D2:
//
//   * Three input polynomials f, g, m (Phase A/B have 3× the ping-pong
//     buffers; Phase C holds f, g, m side-by-side in f_gpu / g_gpu / m_gpu).
//   * Per-round h message is 4 BabyBear8 (h(0), h(1), h(2), h(3)).
//   * Tensor kernel output is 64 u64/batch (8 Boolean corners × 8 lanes);
//     reduced to 4 BB8 via sumcheck_d3_tensor_test::reduce_corners_to_bb8_kernel.
//   * CUDA-core kernel output is 32 u64/batch (4 eval points × 8 lanes);
//     reduced via sumcheck_d3_blake3::reduce_h_to_bb8_kernel.
//   * BLAKE3 Fiat-Shamir derive hashes 128 bytes (4 BB8) per round.
//   * h_data uses TWO separate buffers because the Phase-A/B tensor kernel
//     writes stride 64 while the Phase-C CUDA kernel writes stride 32 and
//     neither should be forced to match the other — cleaner than threading
//     an h_stride parameter through the shared kernels.
//
// Phase cutoffs unchanged: LOG_Scale_Tensor=21, LOG_Scale_GPU=14.

#include <cstdint>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d1_hybrid.cuh"           // reuse build_r_ex_kernel
#include "spmm/wgspmm/sumcheck_d3_blake3.cuh"
#include "spmm/wgspmm/sumcheck_d3_tensor_test.cuh"
#include "utils/basic_utils.h"

namespace sumcheck_d3_hybrid {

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
    static constexpr uint32_t Rounds_A         = LOG_Scale        - LOG_Scale_Tensor;
    static constexpr uint32_t Rounds_B         = LOG_Scale_Tensor - LOG_Scale_GPU;
    static constexpr uint32_t Rounds_C         = LOG_Scale_GPU    - 1;
    static constexpr uint32_t Rounds_AB        = Rounds_A + Rounds_B;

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
    static_assert(Rounds_A + Rounds_B + Rounds_C == Rounds);

    // Phase A skew ping-pong (per Option C memory layout).  Round 0 reads
    // directly from *_init (full Scale), writes folded output to f1 / g1 / m1
    // (Scale/2).  Round 1 reads from f1, writes f2 (Scale/4).  Round k >= 2
    // writes Scale / 2^(k+1) elements into the head of whichever buffer is
    // the write-target for that round — always covered by Scale/2 or Scale/4.
    // Per polynomial total: Scale + Scale/2 + Scale/4 = 1.75 × Scale per OB,
    // down from 3 × Scale in the original symmetric layout.
    BabyBear8* f1 = nullptr;  BabyBear8* g1 = nullptr;  BabyBear8* m1 = nullptr;          // size Scale/2 × OB
    BabyBear8* f2 = nullptr;  BabyBear8* g2 = nullptr;  BabyBear8* m2 = nullptr;          // size Scale/4 × OB
    BabyBear8* f1_init = nullptr;  BabyBear8* g1_init = nullptr;  BabyBear8* m1_init = nullptr;  // size Scale × OB

    // Phase B ping-pong (TensorBatches × Scale_Tensor each).
    BabyBear8* f1_tensor = nullptr;  BabyBear8* g1_tensor = nullptr;  BabyBear8* m1_tensor = nullptr;
    BabyBear8* f2_tensor = nullptr;  BabyBear8* g2_tensor = nullptr;  BabyBear8* m2_tensor = nullptr;

    // Phase C in-place (GPUBatches × Scale_GPU).
    BabyBear8* f_gpu = nullptr;  BabyBear8* g_gpu = nullptr;  BabyBear8* m_gpu = nullptr;

    // Per-round Fiat-Shamir state.
    BabyBear8* r_gpu             = nullptr;  // [Rounds × GPUBatches]
    uint8_t*   r_ex_gpu          = nullptr;  // [Rounds × GPUBatches × 2·Fsize·Fsize]
    uint8_t*   ir_ex_gpu         = nullptr;
    uint64_t*  h_data_tensor_gpu = nullptr;  // [Rounds_AB × 64 × GPUBatches]
    uint64_t*  h_data_cuda_gpu   = nullptr;  // [Rounds_C  × 32 × GPUBatches]
    BabyBear8* h_msg_gpu         = nullptr;  // [Rounds × 4 × GPUBatches]

    void alloc() {
        const uint64_t f_outer_init = sizeof(BabyBear8) * (uint64_t)Scale        * OuterBatches;
        const uint64_t f_outer_1    = f_outer_init / 2;  // f1/g1/m1 receive Scale/2 max
        const uint64_t f_outer_2    = f_outer_init / 4;  // f2/g2/m2 receive Scale/4 max
        const uint64_t f_tens  = sizeof(BabyBear8) * (uint64_t)Scale_Tensor * TensorBatches;
        const uint64_t f_gpu_b = sizeof(BabyBear8) * (uint64_t)Scale_GPU    * GPUBatches;

        CUDA_CALL(cudaMalloc(&f1,        f_outer_1));
        CUDA_CALL(cudaMalloc(&f2,        f_outer_2));
        CUDA_CALL(cudaMalloc(&f1_init,   f_outer_init));
        CUDA_CALL(cudaMalloc(&g1,        f_outer_1));
        CUDA_CALL(cudaMalloc(&g2,        f_outer_2));
        CUDA_CALL(cudaMalloc(&g1_init,   f_outer_init));
        CUDA_CALL(cudaMalloc(&m1,        f_outer_1));
        CUDA_CALL(cudaMalloc(&m2,        f_outer_2));
        CUDA_CALL(cudaMalloc(&m1_init,   f_outer_init));
        CUDA_CALL(cudaMalloc(&f1_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&f2_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&g1_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&g2_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&m1_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&m2_tensor, f_tens));
        CUDA_CALL(cudaMalloc(&f_gpu,     f_gpu_b));
        CUDA_CALL(cudaMalloc(&g_gpu,     f_gpu_b));
        CUDA_CALL(cudaMalloc(&m_gpu,     f_gpu_b));
        CUDA_CALL(cudaMalloc(&r_gpu,     sizeof(BabyBear8) * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&r_ex_gpu,  (size_t)2 * Fsize * Fsize * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&ir_ex_gpu, (size_t)2 * Fsize * Fsize * GPUBatches * Rounds));
        CUDA_CALL(cudaMalloc(&h_data_tensor_gpu, sizeof(uint64_t) * 64 * GPUBatches * Rounds_AB));
        CUDA_CALL(cudaMalloc(&h_data_cuda_gpu,   sizeof(uint64_t) * 32 * GPUBatches * Rounds_C));
        CUDA_CALL(cudaMalloc(&h_msg_gpu,         sizeof(BabyBear8) * 4 * GPUBatches * Rounds));
    }

    void zero_h_data() const {
        CUDA_CALL(cudaMemset(h_data_tensor_gpu, 0, sizeof(uint64_t) * 64 * GPUBatches * Rounds_AB));
        CUDA_CALL(cudaMemset(h_data_cuda_gpu,   0, sizeof(uint64_t) * 32 * GPUBatches * Rounds_C));
    }

    void reset_f_from_init() const {
        // Option C: no-op. The driver reads f1_init / g1_init / m1_init directly
        // in Phase A round 0, eliminating the previous Scale·OB cudaMemcpy
        // (saves ~3 GB·OB of device→device traffic per benchmark iteration).
        // Kept for API compatibility with existing call sites.
    }

    void free() {
        cudaFree(f1);       cudaFree(f2);       cudaFree(f1_init);
        cudaFree(g1);       cudaFree(g2);       cudaFree(g1_init);
        cudaFree(m1);       cudaFree(m2);       cudaFree(m1_init);
        cudaFree(f1_tensor); cudaFree(f2_tensor);
        cudaFree(g1_tensor); cudaFree(g2_tensor);
        cudaFree(m1_tensor); cudaFree(m2_tensor);
        cudaFree(f_gpu);    cudaFree(g_gpu);    cudaFree(m_gpu);
        cudaFree(r_gpu);    cudaFree(r_ex_gpu); cudaFree(ir_ex_gpu);
        cudaFree(h_data_tensor_gpu); cudaFree(h_data_cuda_gpu); cudaFree(h_msg_gpu);
        f1 = f2 = f1_init = g1 = g2 = g1_init = m1 = m2 = m1_init = nullptr;
        f1_tensor = f2_tensor = g1_tensor = g2_tensor = m1_tensor = m2_tensor = nullptr;
        f_gpu = g_gpu = m_gpu = nullptr;
        r_gpu = nullptr; r_ex_gpu = nullptr; ir_ex_gpu = nullptr;
        h_data_tensor_gpu = h_data_cuda_gpu = nullptr; h_msg_gpu = nullptr;
    }
};

// =========================================================================
// Driver: three-phase D3 sumcheck with BLAKE3 Fiat-Shamir.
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
    constexpr uint32_t Rounds_A         = WS::Rounds_A;
    constexpr uint32_t Rounds_B         = WS::Rounds_B;
    constexpr uint32_t Rounds_C         = WS::Rounds_C;
    constexpr uint32_t Rounds_AB        = WS::Rounds_AB;
    constexpr uint32_t Fsize            = WS::Fsize;

    constexpr uint32_t DeriveThreads = 128;
    const uint32_t DeriveBlocksAll  = (GPUBatches + DeriveThreads - 1) / DeriveThreads;

    auto p_r      = [&](uint32_t rnd) { return ws.r_gpu      + (uint64_t)rnd * GPUBatches; };
    auto p_r_ex   = [&](uint32_t rnd) { return ws.r_ex_gpu   + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    auto p_ir_ex  = [&](uint32_t rnd) { return ws.ir_ex_gpu  + (uint64_t)rnd * 2 * Fsize * Fsize * GPUBatches; };
    // Tensor-phase h_data: 64 u64/batch/round, indexed 0..Rounds_AB-1.
    auto p_h_data_tensor = [&](uint32_t rnd) {
        return ws.h_data_tensor_gpu + (uint64_t)rnd * 64 * GPUBatches;
    };
    // CUDA-phase h_data: 32 u64/batch/round, indexed 0..Rounds_C-1 offset by Rounds_AB.
    auto p_h_data_cuda = [&](uint32_t rnd) {
        return ws.h_data_cuda_gpu + (uint64_t)(rnd - Rounds_AB) * 32 * GPUBatches;
    };
    auto p_h_msg = [&](uint32_t rnd) { return ws.h_msg_gpu + (uint64_t)rnd * 4 * GPUBatches; };

    // Round 0 seed r for ALL GPUBatches.
    sumcheck_d3_blake3::derive_r_seed_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
        p_r(0), GPUBatches);

    for (uint32_t i = 0; i < GPUBatches / TensorBatches; ++i) {
        const uint32_t eff_base_i = i * TensorBatches;

        // ===== Phase A ===== (TensorBatches / OuterBatches) slices × Rounds_A rounds.
        for (uint32_t j = 0; j < TensorBatches / OuterBatches; ++j) {
            const uint32_t eff_base_ij  = eff_base_i + j * OuterBatches;
            const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                ([&] {
                    constexpr uint32_t round_idx   = Is;
                    constexpr uint32_t C_LOG_Scale = LOG_Scale - Is;
                    constexpr bool     is_last_A   = (round_idx == Rounds_A - 1);

                    if (round_idx > 0) {
                        sumcheck_d3_blake3::derive_r_kernel<<<1, OuterBatches>>>(
                            p_h_msg(round_idx - 1) + eff_base_ij * 4,
                            p_r(round_idx) + eff_base_ij,
                            OuterBatches);
                    }

                    sumcheck_d1_hybrid::build_r_ex_kernel<<<1, OuterBatches>>>(
                        p_r(round_idx) + eff_base_ij,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        OuterBatches);

                    // Phase A skew ping-pong (Option C):
                    //   Round 0 reads *_init (size Scale), writes f1/g1/m1 (Scale/2).
                    //   Round 1 reads f1/g1/m1, writes f2/g2/m2 (Scale/4).
                    //   Round k>=2 alternates f1↔f2, writing into the head.
                    //   Last A round writes to *_tensor + j-slice offset.
                    BabyBear8* f_in;  BabyBear8* g_in;  BabyBear8* m_in;
                    if constexpr (round_idx == 0) {
                        f_in = ws.f1_init;
                        g_in = ws.g1_init;
                        m_in = ws.m1_init;
                    } else if constexpr (round_idx % 2 == 1) {
                        f_in = ws.f1;
                        g_in = ws.g1;
                        m_in = ws.m1;
                    } else {
                        f_in = ws.f2;
                        g_in = ws.g2;
                        m_in = ws.m2;
                    }
                    BabyBear8* f_out;  BabyBear8* g_out;  BabyBear8* m_out;
                    if (is_last_A) {
                        f_out = ws.f1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                        g_out = ws.g1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                        m_out = ws.m1_tensor + (uint64_t)j * Scale_Tensor * OuterBatches;
                    } else if constexpr (round_idx % 2 == 0) {
                        // round 0 writes f1 (Scale/2); round 2/4/... write head of f1.
                        f_out = ws.f1;
                        g_out = ws.g1;
                        m_out = ws.m1;
                    } else {
                        // round 1 writes f2 (Scale/4); round 3/5/... write head of f2.
                        f_out = ws.f2;
                        g_out = ws.g2;
                        m_out = ws.m2;
                    }

                    sumcheck_d3_tensor_test::sumcheck_d3_tensor_kernel_fixed<C_LOG_Scale, OuterBatches>(
                        f_in, g_in, m_in, f_out, g_out, m_out,
                        p_r_ex(round_idx)  + eff_base_ij * r_slot_bytes,
                        p_ir_ex(round_idx) + eff_base_ij * r_slot_bytes,
                        p_h_data_tensor(round_idx) + eff_base_ij * 64);

                    sumcheck_d3_tensor_test::reduce_corners_to_bb8_kernel<<<1, OuterBatches>>>(
                        p_h_data_tensor(round_idx) + eff_base_ij * 64,
                        p_h_msg(round_idx)         + eff_base_ij * 4,
                        OuterBatches);
                }(), ...);
            }(std::make_index_sequence<Rounds_A>{});
        }

        // ===== Phase B ===== Rounds_B rounds on 64-batch tensor slice.
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            ([&] {
                constexpr uint32_t round_idx   = Rounds_A + Is;
                constexpr uint32_t C_LOG_Scale = LOG_Scale_Tensor - Is;
                constexpr bool     is_last_B   = (Is == Rounds_B - 1);
                const uint64_t r_slot_bytes = (uint64_t)2 * Fsize * Fsize;

                uint32_t blks = (TensorBatches + DeriveThreads - 1) / DeriveThreads;
                sumcheck_d3_blake3::derive_r_kernel<<<blks, DeriveThreads>>>(
                    p_h_msg(round_idx - 1) + eff_base_i * 4,
                    p_r(round_idx) + eff_base_i,
                    TensorBatches);

                sumcheck_d1_hybrid::build_r_ex_kernel<<<blks, DeriveThreads>>>(
                    p_r(round_idx) + eff_base_i,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    TensorBatches);

                BabyBear8* f_in = (Is % 2 == 0) ? ws.f1_tensor : ws.f2_tensor;
                BabyBear8* g_in = (Is % 2 == 0) ? ws.g1_tensor : ws.g2_tensor;
                BabyBear8* m_in = (Is % 2 == 0) ? ws.m1_tensor : ws.m2_tensor;
                BabyBear8* f_out;  BabyBear8* g_out;  BabyBear8* m_out;
                if (is_last_B) {
                    f_out = ws.f_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                    g_out = ws.g_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                    m_out = ws.m_gpu + (uint64_t)i * Scale_GPU * TensorBatches;
                } else {
                    f_out = (Is % 2 == 0) ? ws.f2_tensor : ws.f1_tensor;
                    g_out = (Is % 2 == 0) ? ws.g2_tensor : ws.g1_tensor;
                    m_out = (Is % 2 == 0) ? ws.m2_tensor : ws.m1_tensor;
                }

                sumcheck_d3_tensor_test::sumcheck_d3_tensor_kernel_fixed<C_LOG_Scale, TensorBatches>(
                    f_in, g_in, m_in, f_out, g_out, m_out,
                    p_r_ex(round_idx)  + eff_base_i * r_slot_bytes,
                    p_ir_ex(round_idx) + eff_base_i * r_slot_bytes,
                    p_h_data_tensor(round_idx) + eff_base_i * 64);

                sumcheck_d3_tensor_test::reduce_corners_to_bb8_kernel<<<blks, DeriveThreads>>>(
                    p_h_data_tensor(round_idx) + eff_base_i * 64,
                    p_h_msg(round_idx)         + eff_base_i * 4,
                    TensorBatches);
            }(), ...);
        }(std::make_index_sequence<Rounds_B>{});
    }

    // ===== Phase C ===== in-place CUDA-core folds on f_gpu, g_gpu, m_gpu.
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        ([&] {
            constexpr uint32_t round_idx   = Rounds_A + Rounds_B + Is;
            constexpr uint32_t C_LOG_Scale = LOG_Scale_GPU - Is;
            constexpr uint32_t CurScale    = 1u << C_LOG_Scale;
            constexpr uint32_t QuarScale   = CurScale / 4;
            constexpr uint32_t BlocksPerBatch = (GPUBatches > 1024) ? 1u : (1024u / GPUBatches);
            constexpr uint32_t Threads     = QuarScale > 128 ? 128 :
                                             (QuarScale < 8 ? 8 : QuarScale);

            sumcheck_d3_blake3::derive_r_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_msg(round_idx - 1), p_r(round_idx), GPUBatches);

            dim3 grid(BlocksPerBatch, GPUBatches);
            dim3 block(Threads);
            // D3 CUDA kernel needs 4 smem slots per thread (h(0..3) reduction).
            sumcheck_d3_blake3::sumcheck_d3_gpu_kernel_strided<<<grid, block,
                                                                 sizeof(BabyBear8) * Threads * 4>>>(
                ws.f_gpu, ws.g_gpu, ws.m_gpu,
                p_h_data_cuda(round_idx), p_r(round_idx),
                QuarScale, /*batch_stride=*/Scale_GPU);

            sumcheck_d3_blake3::reduce_h_to_bb8_kernel<<<DeriveBlocksAll, DeriveThreads>>>(
                p_h_data_cuda(round_idx), p_h_msg(round_idx), GPUBatches);
        }(), ...);
    }(std::make_index_sequence<Rounds_C>{});
}

}  // namespace sumcheck_d3_hybrid

#endif  // __WGSPMM_SUMCHECK_D3_HYBRID_CUH__
