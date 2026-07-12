#ifndef __WGSPMM_SUMCHECK_D2_BLAKE3_CUH__
#define __WGSPMM_SUMCHECK_D2_BLAKE3_CUH__

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/blake3.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "spmm/wgspmm/sumcheck_d1_blake3.cuh"  // reuses bytes32_to_babybear8,
                                                // encode_babybear8_le, P,
                                                // fill_batch_f_host, blake3_self_check
#include "utils/basic_utils.h"

namespace sumcheck_d2_blake3 {

// Degree-2 sumcheck targets T = Σ f(x) · g(x).  Each round sends three eval
// points h(0), h(1), h(2) (since the univariate message is degree 2 in the
// folded variable), and Fiat-Shamir hashes those three BabyBear8 values.

static constexpr uint32_t DS_LEN = 17;  // strlen("tzkp/d2/blake3/v1")

__host__ __device__ __forceinline__
void write_ds(uint8_t out[DS_LEN]) {
    constexpr char DS_LOCAL[DS_LEN + 1] = "tzkp/d2/blake3/v1";
    for (uint32_t i = 0; i < DS_LEN; ++i) out[i] = (uint8_t)DS_LOCAL[i];
}

// Derive r[b] = hash(encode(h[b][0]) || encode(h[b][1]) || encode(h[b][2])).
// 3 × 32 = 96 bytes of input.
__global__ void derive_r_kernel(const BabyBear8* h_msg /* [3 * Batches] */,
                                 BabyBear8*       r_out /* [Batches] */,
                                 uint32_t         batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;

    uint8_t buf[96];
    sumcheck_d1_blake3::encode_babybear8_le(h_msg[b * 3 + 0], buf);
    sumcheck_d1_blake3::encode_babybear8_le(h_msg[b * 3 + 1], buf + 32);
    sumcheck_d1_blake3::encode_babybear8_le(h_msg[b * 3 + 2], buf + 64);

    uint8_t digest[32];
    blake3::hash_short(buf, 96, digest);
    r_out[b] = sumcheck_d1_blake3::bytes32_to_babybear8(digest);
}

// First-round seed: hash(DS_d2 || batch_idx).
__global__ void derive_r_seed_kernel(BabyBear8* r_out, uint32_t batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;

    uint8_t buf[DS_LEN + 4];
    write_ds(buf);
    blake3::store_le_u32(buf + DS_LEN, b);

    uint8_t digest[32];
    blake3::hash_short(buf, DS_LEN + 4, digest);
    r_out[b] = sumcheck_d1_blake3::bytes32_to_babybear8(digest);
}

// Reduce sumcheck kernel's 24 uint64 lanes per batch into 3 BabyBear8 values.
__global__ void reduce_h_to_bb8_kernel(const uint64_t* h_data /* [24 * Batches] */,
                                        BabyBear8*      h_msg  /* [3 * Batches] */,
                                        uint32_t        batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;

    uint32_t red[24];
    for (int i = 0; i < 24; ++i) red[i] = Utils::mod(h_data[b * 24 + i]);
    BabyBear8* as_bb8 = reinterpret_cast<BabyBear8*>(red);
    h_msg[b * 3 + 0] = as_bb8[0];
    h_msg[b * 3 + 1] = as_bb8[1];
    h_msg[b * 3 + 2] = as_bb8[2];
}

// Strided variant of the degree-2 sumcheck CUDA-core kernel.  Takes batch
// stride explicitly so a single-allocation f/g buffer of original Scale per
// batch works across all rounds (the production `sumcheck_d2_gpu_kernel` at
// sumcheck.h:1510 hard-codes batch_stride = QuarScale*4, which is wrong for
// multi-round use on a fixed buffer — same issue as the D1 kernel).
__global__ void sumcheck_d2_gpu_kernel_strided(BabyBear8* f_data,
                                               BabyBear8* g_data,
                                               uint64_t*  h_data,
                                               BabyBear8* r_data,
                                               uint32_t   QuarScale,
                                               uint32_t   batch_stride) {
    uint32_t batch_idx    = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear8* f_data_batch = f_data + (uint64_t)batch_idx * batch_stride;
    BabyBear8* g_data_batch = g_data + (uint64_t)batch_idx * batch_stride;
    BabyBear8 r = r_data[batch_idx];

    extern __shared__ BabyBear8 local_sum[];
    BabyBear8 h_acc[3] = {Utils::from_poly_coeffs((uint32_t)0),
                          Utils::from_poly_coeffs((uint32_t)0),
                          Utils::from_poly_coeffs((uint32_t)0)};

    for (uint32_t i = tid_in_batch; i < QuarScale; i += tnum_in_batch) {
        BabyBear8 hf0 = f_data_batch[i];
        BabyBear8 hf1 = f_data_batch[i + QuarScale * 2];
        BabyBear8 f0  = r * (hf1 - hf0) + hf0;
        f_data_batch[i] = f0;

        BabyBear8 hf2 = f_data_batch[i + QuarScale];
        BabyBear8 hf3 = f_data_batch[i + QuarScale * 3];
        BabyBear8 f1  = r * (hf3 - hf2) + hf2;
        f_data_batch[i + QuarScale] = f1;

        BabyBear8 hg0 = g_data_batch[i];
        BabyBear8 hg1 = g_data_batch[i + QuarScale * 2];
        BabyBear8 g0  = r * (hg1 - hg0) + hg0;
        g_data_batch[i] = g0;

        BabyBear8 hg2 = g_data_batch[i + QuarScale];
        BabyBear8 hg3 = g_data_batch[i + QuarScale * 3];
        BabyBear8 g1  = r * (hg3 - hg2) + hg2;
        g_data_batch[i + QuarScale] = g1;

        BabyBear8 f2 = f0 + f0 - f1;  // f evaluated at X = 2
        BabyBear8 g2 = g0 + g0 - g1;  // g evaluated at X = 2

        h_acc[0] = h_acc[0] + f0 * g0;
        h_acc[1] = h_acc[1] + f1 * g1;
        h_acc[2] = h_acc[2] + f2 * g2;
    }

    local_sum[threadIdx.x]                  = h_acc[0];
    local_sum[threadIdx.x +     blockDim.x] = h_acc[1];
    local_sum[threadIdx.x + 2 * blockDim.x] = h_acc[2];
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            local_sum[threadIdx.x] =
                local_sum[threadIdx.x] + local_sum[threadIdx.x + stride];
            local_sum[threadIdx.x + blockDim.x] =
                local_sum[threadIdx.x + blockDim.x] +
                local_sum[threadIdx.x + blockDim.x + stride];
            local_sum[threadIdx.x + 2 * blockDim.x] =
                local_sum[threadIdx.x + 2 * blockDim.x] +
                local_sum[threadIdx.x + 2 * blockDim.x + stride];
        }
        __syncthreads();
    }

    uint32_t* smem_h0 = reinterpret_cast<uint32_t*>(local_sum);
    uint32_t* smem_h1 = reinterpret_cast<uint32_t*>(local_sum + blockDim.x);
    uint32_t* smem_h2 = reinterpret_cast<uint32_t*>(local_sum + 2 * blockDim.x);

    if (threadIdx.x < 8) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &h_data[threadIdx.x + batch_idx * 24]),
                  static_cast<unsigned long long>(smem_h0[threadIdx.x]));
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &h_data[threadIdx.x + batch_idx * 24 + 8]),
                  static_cast<unsigned long long>(smem_h1[threadIdx.x]));
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &h_data[threadIdx.x + batch_idx * 24 + 16]),
                  static_cast<unsigned long long>(smem_h2[threadIdx.x]));
    }
}

// Pre-allocated device workspace, identical discipline to D1: alloc()/free()
// once outside the timer, run() then contains only kernel launches.
template <uint32_t LOG_Scale_, uint32_t Batches_>
struct Workspace {
    static constexpr uint32_t LOG_Scale = LOG_Scale_;
    static constexpr uint32_t Batches   = Batches_;
    static constexpr uint32_t Rounds    = LOG_Scale - 1;

    uint64_t*  h_data_gpu = nullptr;  // [Rounds * 24 * Batches]
    BabyBear8* h_msg_gpu  = nullptr;  // [Rounds * 3  * Batches]
    BabyBear8* r_gpu      = nullptr;  // [Rounds       * Batches]

    void alloc() {
        CUDA_CALL(cudaMalloc(&h_data_gpu,
                             sizeof(uint64_t) * 24 * Batches * Rounds));
        CUDA_CALL(cudaMalloc(&h_msg_gpu,
                             sizeof(BabyBear8) * 3 * Batches * Rounds));
        CUDA_CALL(cudaMalloc(&r_gpu,
                             sizeof(BabyBear8) * Batches * Rounds));
    }

    void zero_h_data() const {
        CUDA_CALL(cudaMemset(h_data_gpu, 0,
                             sizeof(uint64_t) * 24 * Batches * Rounds));
    }

    void free() {
        cudaFree(h_data_gpu); h_data_gpu = nullptr;
        cudaFree(h_msg_gpu);  h_msg_gpu  = nullptr;
        cudaFree(r_gpu);      r_gpu      = nullptr;
    }
};

// Driver — kernel launches only; no alloc / copy / memset.
template <uint32_t LOG_Scale_, uint32_t Batches_>
void run(BabyBear8* f_gpu, BabyBear8* g_gpu,
         const Workspace<LOG_Scale_, Batches_>& ws) {
    constexpr uint32_t LOG_Scale = LOG_Scale_;
    constexpr uint32_t Batches   = Batches_;
    constexpr uint32_t Rounds    = LOG_Scale - 1;
    constexpr uint32_t Scale     = 1u << LOG_Scale;
    constexpr uint32_t Blocks    = 1024;
    constexpr uint32_t BlocksPerBatch = Blocks / Batches;

    static_assert(Blocks >= Batches && Blocks % Batches == 0, "grid/batch mismatch");
    static_assert(LOG_Scale >= 2, "need at least 2 variables");

    constexpr uint32_t DeriveThreads = 128;
    const uint32_t     DeriveBlocks  = (Batches + DeriveThreads - 1) / DeriveThreads;

    for (uint32_t round_idx = 0; round_idx < Rounds; ++round_idx) {
        const uint32_t CurLOG    = LOG_Scale - round_idx;
        const uint32_t CurScale  = 1u << CurLOG;
        const uint32_t QuarScale = CurScale / 4;
        uint32_t Threads = QuarScale > 128 ? 128u : QuarScale;
        if (Threads < 8) Threads = 8;

        uint64_t*  h_data_round = ws.h_data_gpu +
                                  (uint64_t)round_idx * 24 * Batches;
        BabyBear8* h_msg_round  = ws.h_msg_gpu  +
                                  (uint64_t)round_idx * 3  * Batches;
        BabyBear8* r_round      = ws.r_gpu      +
                                            round_idx       * Batches;

        if (round_idx == 0) {
            derive_r_seed_kernel<<<DeriveBlocks, DeriveThreads>>>(
                r_round, Batches);
        } else {
            BabyBear8* h_msg_prev = ws.h_msg_gpu +
                                    (uint64_t)(round_idx - 1) * 3 * Batches;
            derive_r_kernel<<<DeriveBlocks, DeriveThreads>>>(
                h_msg_prev, r_round, Batches);
        }

        dim3 grid(BlocksPerBatch, Batches);
        dim3 block(Threads);
        sumcheck_d2_gpu_kernel_strided<<<grid, block,
                                         sizeof(BabyBear8) * Threads * 3>>>(
            f_gpu, g_gpu, h_data_round, r_round, QuarScale,
            /*batch_stride=*/Scale);

        reduce_h_to_bb8_kernel<<<DeriveBlocks, DeriveThreads>>>(
            h_data_round, h_msg_round, Batches);
    }
}

// Flatten device-resident h and r into host vectors.  Layout:
//   h_flat_out[round * Batches * 3 + batch * 3 + k]   for k in {0,1,2}
//   r_flat_out[round * Batches + batch]
template <uint32_t LOG_Scale_, uint32_t Batches_>
void copy_results_to_host(const Workspace<LOG_Scale_, Batches_>& ws,
                          std::vector<BabyBear8>& h_flat_out,
                          std::vector<BabyBear8>& r_flat_out) {
    constexpr uint32_t Batches = Batches_;
    constexpr uint32_t Rounds  = LOG_Scale_ - 1;
    h_flat_out.assign(Rounds * Batches * 3, BabyBear8{});
    r_flat_out.assign(Rounds * Batches,     BabyBear8{});
    CUDA_CALL(cudaMemcpy(h_flat_out.data(), ws.h_msg_gpu,
                         sizeof(BabyBear8) * 3 * Batches * Rounds,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(r_flat_out.data(), ws.r_gpu,
                         sizeof(BabyBear8) * Batches * Rounds,
                         cudaMemcpyDeviceToHost));
}

// --- CPU reference -------------------------------------------------------

// Fold a single batch's f and g across all rounds using the supplied r sequence.
// Mirrors sumcheck_d2_gpu_kernel_strided's inner loop byte-for-byte.
template <uint32_t LOG_Scale_>
void cpu_fold_one_batch(BabyBear8* fb /* [Scale] */,
                        BabyBear8* gb /* [Scale] */,
                        const BabyBear8* r_for_batch /* [Rounds] */,
                        BabyBear8* h_ref_for_batch   /* [Rounds * 3] */) {
    constexpr uint32_t LOG_Scale = LOG_Scale_;
    constexpr uint32_t Rounds    = LOG_Scale - 1;

    BabyBear8 zero = Utils::from_poly_coeffs((uint32_t)0);

    for (uint32_t round_idx = 0; round_idx < Rounds; ++round_idx) {
        const uint32_t CurLOG    = LOG_Scale - round_idx;
        const uint32_t CurScale  = 1u << CurLOG;
        const uint32_t QuarScale = CurScale / 4;

        BabyBear8 R  = r_for_batch[round_idx];
        BabyBear8 s0 = zero;
        BabyBear8 s1 = zero;
        BabyBear8 s2 = zero;

        for (uint32_t i = 0; i < QuarScale; ++i) {
            BabyBear8 hf0 = fb[i];
            BabyBear8 hf1 = fb[i + 2u * QuarScale];
            BabyBear8 hf2 = fb[i + QuarScale];
            BabyBear8 hf3 = fb[i + 3u * QuarScale];
            BabyBear8 f0  = R * (hf1 - hf0) + hf0;
            BabyBear8 f1  = R * (hf3 - hf2) + hf2;
            fb[i]             = f0;
            fb[i + QuarScale] = f1;

            BabyBear8 hg0 = gb[i];
            BabyBear8 hg1 = gb[i + 2u * QuarScale];
            BabyBear8 hg2 = gb[i + QuarScale];
            BabyBear8 hg3 = gb[i + 3u * QuarScale];
            BabyBear8 g0  = R * (hg1 - hg0) + hg0;
            BabyBear8 g1  = R * (hg3 - hg2) + hg2;
            gb[i]             = g0;
            gb[i + QuarScale] = g1;

            BabyBear8 f2 = f0 + f0 - f1;
            BabyBear8 g2 = g0 + g0 - g1;

            s0 = s0 + f0 * g0;
            s1 = s1 + f1 * g1;
            s2 = s2 + f2 * g2;
        }

        h_ref_for_batch[round_idx * 3 + 0] = s0;
        h_ref_for_batch[round_idx * 3 + 1] = s1;
        h_ref_for_batch[round_idx * 3 + 2] = s2;
    }
}

// Per-batch sumcheck oracle.  Returns {round, batch, side ∈ {0,1,2}} on the
// first mismatch; round = -1 means all passed.
struct VerifyResult {
    int32_t  first_fail_round = -1;
    uint32_t first_fail_batch = 0;
    uint32_t first_fail_side  = 0;
};

template <uint32_t LOG_Scale_, uint32_t Batches_>
VerifyResult verify_against_cpu(const std::vector<BabyBear8>& h_flat,
                                const std::vector<BabyBear8>& r_flat,
                                uint32_t base_seed_f,
                                uint32_t base_seed_g) {
    constexpr uint32_t LOG_Scale = LOG_Scale_;
    constexpr uint32_t Batches   = Batches_;
    constexpr uint32_t Scale     = 1u << LOG_Scale;
    constexpr uint32_t Rounds    = LOG_Scale - 1;

    std::vector<BabyBear8> fb(Scale);
    std::vector<BabyBear8> gb(Scale);
    std::vector<BabyBear8> r_batch(Rounds);
    std::vector<BabyBear8> h_ref(Rounds * 3);

    VerifyResult out;
    for (uint32_t b = 0; b < Batches; ++b) {
        sumcheck_d1_blake3::fill_batch_f_host(fb.data(), Scale, base_seed_f + b);
        sumcheck_d1_blake3::fill_batch_f_host(gb.data(), Scale, base_seed_g + b);

        for (uint32_t rnd = 0; rnd < Rounds; ++rnd) {
            r_batch[rnd] = r_flat[rnd * Batches + b];
        }

        cpu_fold_one_batch<LOG_Scale>(fb.data(), gb.data(),
                                      r_batch.data(), h_ref.data());

        for (uint32_t rnd = 0; rnd < Rounds; ++rnd) {
            for (uint32_t k = 0; k < 3; ++k) {
                BabyBear8 gpu_k = h_flat[rnd * Batches * 3 + b * 3 + k];
                BabyBear8 ref_k = h_ref[rnd * 3 + k];
                if (!(gpu_k == ref_k)) {
                    out.first_fail_round = (int32_t)rnd;
                    out.first_fail_batch = b;
                    out.first_fail_side  = k;
                    return out;
                }
            }
        }
    }
    return out;
}

// Independent host recomputation of r[round][batch] via host BLAKE3 on the
// GPU-produced h values.  Detects GPU-BLAKE3 divergence without relying on
// the fold oracle above.
template <uint32_t LOG_Scale_, uint32_t Batches_>
bool verify_r_derivation(const std::vector<BabyBear8>& h_flat,
                         const std::vector<BabyBear8>& r_flat) {
    constexpr uint32_t Batches = Batches_;
    constexpr uint32_t Rounds  = LOG_Scale_ - 1;

    for (uint32_t b = 0; b < Batches; ++b) {
        uint8_t buf[96];
        uint8_t digest[32];

        // Round 0: seed = DS_d2 || u32_le(b).
        uint8_t seed_buf[DS_LEN + 4];
        write_ds(seed_buf);
        blake3::store_le_u32(seed_buf + DS_LEN, b);
        blake3::hash_short(seed_buf, DS_LEN + 4, digest);
        BabyBear8 r0_ref = sumcheck_d1_blake3::bytes32_to_babybear8(digest);
        if (!(r0_ref == r_flat[0 * Batches + b])) return false;

        // Rounds 1..Rounds-1: hash of previous round's three h points.
        for (uint32_t rnd = 1; rnd < Rounds; ++rnd) {
            sumcheck_d1_blake3::encode_babybear8_le(
                h_flat[(rnd - 1) * Batches * 3 + b * 3 + 0], buf);
            sumcheck_d1_blake3::encode_babybear8_le(
                h_flat[(rnd - 1) * Batches * 3 + b * 3 + 1], buf + 32);
            sumcheck_d1_blake3::encode_babybear8_le(
                h_flat[(rnd - 1) * Batches * 3 + b * 3 + 2], buf + 64);
            blake3::hash_short(buf, 96, digest);
            BabyBear8 r_ref = sumcheck_d1_blake3::bytes32_to_babybear8(digest);
            if (!(r_ref == r_flat[rnd * Batches + b])) return false;
        }
    }
    return true;
}

}  // namespace sumcheck_d2_blake3

#endif  // __WGSPMM_SUMCHECK_D2_BLAKE3_CUH__
