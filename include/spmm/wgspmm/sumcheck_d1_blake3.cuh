#ifndef __WGSPMM_SUMCHECK_D1_BLAKE3_CUH__
#define __WGSPMM_SUMCHECK_D1_BLAKE3_CUH__

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/blake3.cuh"
#include "spmm/wgspmm/sumcheck.h"
#include "utils/basic_utils.h"

namespace sumcheck_d1_blake3 {

static constexpr uint32_t P = 0x78000001u;

// Domain-separator length for the first-round BLAKE3 seed.  The byte string
// itself is written out locally inside each function (kept in sync below); a
// constexpr char array at namespace scope is not accessible from __device__
// code, so local-constexpr duplication is the portable workaround.
static constexpr uint32_t DS_LEN = 17;  // strlen("tzkp/d1/blake3/v1")

__host__ __device__ __forceinline__
void write_ds(uint8_t out[DS_LEN]) {
    constexpr char DS_LOCAL[DS_LEN + 1] = "tzkp/d1/blake3/v1";
    for (uint32_t i = 0; i < DS_LEN; ++i) out[i] = (uint8_t)DS_LOCAL[i];
}

// Reduce 32 hash bytes to 8 F_p lanes, then reinterpret as BabyBear8 in the
// same raw memory layout the kernel uses (h_data -> reinterpret_cast<BabyBear8*>).
__host__ __device__ __forceinline__
BabyBear8 bytes32_to_babybear8(const uint8_t digest[32]) {
    uint32_t lanes[8];
    for (int i = 0; i < 8; ++i) {
        uint32_t v = blake3::load_le_u32(digest + i * 4);
        lanes[i] = v % P;
    }
    BabyBear8 out;
    for (int i = 0; i < 8; ++i) reinterpret_cast<uint32_t*>(&out)[i] = lanes[i];
    return out;
}

// Encode one BabyBear8 into 32 little-endian bytes (dumps the 8 internal
// uint32 lanes in their native struct order; matches bytes32_to_babybear8).
__host__ __device__ __forceinline__
void encode_babybear8_le(BabyBear8 x, uint8_t out[32]) {
    const uint32_t* lanes = reinterpret_cast<const uint32_t*>(&x);
    for (int i = 0; i < 8; ++i) blake3::store_le_u32(out + i * 4, lanes[i]);
}

// Derive r[b] = hash(encode(h[b][0]) || encode(h[b][1])) for each batch.
__global__ void derive_r_kernel(const BabyBear8* h_msg /* [2 * Batches] */,
                                 BabyBear8*       r_out /* [Batches] */,
                                 uint32_t         batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;

    uint8_t buf[64];
    encode_babybear8_le(h_msg[b * 2 + 0], buf);
    encode_babybear8_le(h_msg[b * 2 + 1], buf + 32);

    uint8_t digest[32];
    blake3::hash_short(buf, 64, digest);
    r_out[b] = bytes32_to_babybear8(digest);
}

// Derive r[b] = hash(DS || u32_le(batch_idx)) for the first round seed.
__global__ void derive_r_seed_kernel(BabyBear8* r_out, uint32_t batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;

    uint8_t buf[DS_LEN + 4];
    write_ds(buf);
    blake3::store_le_u32(buf + DS_LEN, b);

    uint8_t digest[32];
    blake3::hash_short(buf, DS_LEN + 4, digest);
    r_out[b] = bytes32_to_babybear8(digest);
}

// Strided variant of the degree-1 sumcheck CUDA-core kernel.
//
// The production `sumcheck_d1_gpu_kernel` (sumcheck.h:574) computes the per-
// batch base pointer as `f_data + batch_idx * QuarScale * 4`, i.e. it assumes
// the f buffer is repacked at the *current* CurScale stride every round.  For
// our single-allocation driver (`f_gpu` allocated once at the initial Scale *
// Batches), that would make rounds 1+ read from the wrong memory for any
// batch > 0.  This variant takes the batch stride explicitly so the caller can
// pass the original allocation stride for every round.  Otherwise identical to
// the production kernel (same smem layout, same per-lane atomicAdd).
__global__ void sumcheck_d1_gpu_kernel_strided(BabyBear8* f_data,
                                               uint64_t*  h_data,
                                               BabyBear8* r_data,
                                               uint32_t   QuarScale,
                                               uint32_t   batch_stride) {
    uint32_t batch_idx    = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear8* f_data_batch = f_data + (uint64_t)batch_idx * batch_stride;
    BabyBear8 r = r_data[batch_idx];

    extern __shared__ BabyBear8 local_sum[];
    BabyBear8 h_acc[2] = {Utils::from_poly_coeffs((uint32_t)0),
                          Utils::from_poly_coeffs((uint32_t)0)};

    for (uint32_t i = tid_in_batch; i < QuarScale; i += tnum_in_batch) {
        BabyBear8 hf0 = f_data_batch[i];
        BabyBear8 hf1 = f_data_batch[i + QuarScale];
        BabyBear8 f0  = r * (hf1 - hf0) + hf0;
        f_data_batch[i] = f0;

        BabyBear8 hf2 = f_data_batch[i + QuarScale * 2];
        BabyBear8 hf3 = f_data_batch[i + QuarScale * 3];
        BabyBear8 f1  = r * (hf3 - hf2) + hf2;
        f_data_batch[i + QuarScale] = f1;

        h_acc[0] = h_acc[0] + f0;
        h_acc[1] = h_acc[1] + f1;
    }

    local_sum[threadIdx.x]                = h_acc[0];
    local_sum[threadIdx.x + blockDim.x]   = h_acc[1];
    __syncthreads();

    for (uint32_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            local_sum[threadIdx.x] =
                local_sum[threadIdx.x] + local_sum[threadIdx.x + stride];
            local_sum[threadIdx.x + blockDim.x] =
                local_sum[threadIdx.x + blockDim.x] +
                local_sum[threadIdx.x + blockDim.x + stride];
        }
        __syncthreads();
    }

    uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(local_sum);
    uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(local_sum + blockDim.x);

    if (threadIdx.x < 8) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &h_data[threadIdx.x + batch_idx * 16]),
                  static_cast<unsigned long long>(smem_d1[threadIdx.x]));
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &h_data[threadIdx.x + batch_idx * 16 + 8]),
                  static_cast<unsigned long long>(smem_d2[threadIdx.x]));
    }
}

// Reduce kernel's raw uint64 accumulators into a BabyBear8 pair per batch.
__global__ void reduce_h_to_bb8_kernel(const uint64_t* h_data /* [16 * Batches] */,
                                        BabyBear8*      h_msg  /* [2 * Batches] */,
                                        uint32_t        batches) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batches) return;

    uint32_t red[16];
    for (int i = 0; i < 16; ++i) red[i] = Utils::mod(h_data[b * 16 + i]);
    BabyBear8* as_bb8 = reinterpret_cast<BabyBear8*>(red);
    h_msg[b * 2 + 0] = as_bb8[0];
    h_msg[b * 2 + 1] = as_bb8[1];
}

// Pre-allocated device workspace.  `alloc()` is called once outside the timer
// and frees with `free()` at teardown — `run()` then does zero allocations and
// zero host/device copies.  Each round writes to its own slot in every buffer
// so we also avoid per-round cudaMemset inside the timed region (space vs. time
// trade the user has explicitly allowed).
template <uint32_t LOG_Scale_, uint32_t Batches_>
struct Workspace {
    static constexpr uint32_t LOG_Scale = LOG_Scale_;
    static constexpr uint32_t Batches   = Batches_;
    static constexpr uint32_t Rounds    = LOG_Scale - 1;

    // [Rounds * 16 * Batches]; each round's 16 uint32 lanes land in its slice.
    uint64_t*  h_data_gpu = nullptr;
    // [Rounds * 2 * Batches]; round i's two BabyBear8 messages at slice i.
    BabyBear8* h_msg_gpu  = nullptr;
    // [Rounds * Batches];     round i's per-batch challenge at slice i.
    BabyBear8* r_gpu      = nullptr;

    void alloc() {
        CUDA_CALL(cudaMalloc(&h_data_gpu,
                             sizeof(uint64_t) * 16 * Batches * Rounds));
        CUDA_CALL(cudaMalloc(&h_msg_gpu,
                             sizeof(BabyBear8) * 2 * Batches * Rounds));
        CUDA_CALL(cudaMalloc(&r_gpu,
                             sizeof(BabyBear8) * Batches * Rounds));
    }

    // Zero the h_data accumulators (required for atomicAdd correctness).
    // Call once per full sumcheck pass, outside the timer.
    void zero_h_data() const {
        CUDA_CALL(cudaMemset(h_data_gpu, 0,
                             sizeof(uint64_t) * 16 * Batches * Rounds));
    }

    void free() {
        cudaFree(h_data_gpu); h_data_gpu = nullptr;
        cudaFree(h_msg_gpu);  h_msg_gpu  = nullptr;
        cudaFree(r_gpu);      r_gpu      = nullptr;
    }
};

// Driver:
//   * Runs LOG_Scale - 1 rounds of sumcheck_d1_gpu_kernel_strided on `f_gpu`.
//   * Per round derives r on device via BLAKE3 (seed for round 0, h_prev otherwise).
//   * No cudaMalloc / cudaFree / cudaMemcpy / cudaMemset inside — assumes the
//     workspace is already allocated AND zeroed (h_data) by the caller.
template <uint32_t LOG_Scale_, uint32_t Batches_>
void run(BabyBear8* f_gpu, const Workspace<LOG_Scale_, Batches_>& ws) {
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
        // Must be a power of 2 and >= 8, so the kernel's per-lane atomicAdd
        // (guarded by `if (threadIdx.x < 8)`) covers all 8 BabyBear lanes of
        // the reduced h value.  Extra threads beyond QuarScale simply iterate
        // zero times and contribute 0 to the tree reduction.
        uint32_t Threads = QuarScale > 128 ? 128u : QuarScale;
        if (Threads < 8) Threads = 8;

        uint64_t*  h_data_round = ws.h_data_gpu +
                                  (uint64_t)round_idx * 16 * Batches;
        BabyBear8* h_msg_round  = ws.h_msg_gpu  +
                                  (uint64_t)round_idx * 2  * Batches;
        BabyBear8* r_round      = ws.r_gpu      +
                                            round_idx       * Batches;

        if (round_idx == 0) {
            derive_r_seed_kernel<<<DeriveBlocks, DeriveThreads>>>(
                r_round, Batches);
        } else {
            BabyBear8* h_msg_prev = ws.h_msg_gpu +
                                    (uint64_t)(round_idx - 1) * 2 * Batches;
            derive_r_kernel<<<DeriveBlocks, DeriveThreads>>>(
                h_msg_prev, r_round, Batches);
        }

        dim3 grid(BlocksPerBatch, Batches);
        dim3 block(Threads);
        sumcheck_d1_gpu_kernel_strided<<<grid, block,
                                         sizeof(BabyBear8) * Threads * 2>>>(
            f_gpu, h_data_round, r_round, QuarScale, /*batch_stride=*/Scale);

        reduce_h_to_bb8_kernel<<<DeriveBlocks, DeriveThreads>>>(
            h_data_round, h_msg_round, Batches);
    }
}

// Copy the workspace's device-resident h and r arrays down to host-side flat
// buffers.  Layout matches what the old `run()` used to produce:
//   h_flat_out[round * Batches * 2 + batch * 2 + k]
//   r_flat_out[round * Batches + batch]
// Call after the timer has stopped.
template <uint32_t LOG_Scale_, uint32_t Batches_>
void copy_results_to_host(const Workspace<LOG_Scale_, Batches_>& ws,
                          std::vector<BabyBear8>& h_flat_out,
                          std::vector<BabyBear8>& r_flat_out) {
    constexpr uint32_t Batches = Batches_;
    constexpr uint32_t Rounds  = LOG_Scale_ - 1;
    h_flat_out.assign(Rounds * Batches * 2, BabyBear8{});
    r_flat_out.assign(Rounds * Batches,     BabyBear8{});
    CUDA_CALL(cudaMemcpy(h_flat_out.data(), ws.h_msg_gpu,
                         sizeof(BabyBear8) * 2 * Batches * Rounds,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(r_flat_out.data(), ws.r_gpu,
                         sizeof(BabyBear8) * Batches * Rounds,
                         cudaMemcpyDeviceToHost));
}

// --- CPU reference -------------------------------------------------------

// Deterministic per-batch initial fill of f.  Must match what was uploaded.
inline void fill_batch_f_host(BabyBear8* f_batch, uint32_t scale, uint32_t batch_seed) {
    std::mt19937 rng(batch_seed);
    for (uint32_t i = 0; i < scale; ++i) {
        uint32_t lanes[8];
        for (int j = 0; j < 8; ++j) lanes[j] = rng() % P;
        f_batch[i] = Utils::from_poly_coeffs(lanes);
    }
}

// Fold a single batch across all rounds using the supplied r sequence.
// Emits h_ref_for_batch[round * 2 + 0..1].
template <uint32_t LOG_Scale_>
void cpu_fold_one_batch(BabyBear8* fb /* [Scale] */,
                        const BabyBear8* r_for_batch /* [Rounds] */,
                        BabyBear8* h_ref_for_batch   /* [Rounds * 2] */) {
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

        for (uint32_t i = 0; i < QuarScale; ++i) {
            BabyBear8 hf0 = fb[i];
            BabyBear8 hf1 = fb[i + QuarScale];
            BabyBear8 hf2 = fb[i + 2u * QuarScale];
            BabyBear8 hf3 = fb[i + 3u * QuarScale];

            BabyBear8 f0 = R * (hf1 - hf0) + hf0;
            BabyBear8 f1 = R * (hf3 - hf2) + hf2;

            fb[i]             = f0;
            fb[i + QuarScale] = f1;

            s0 = s0 + f0;
            s1 = s1 + f1;
        }

        h_ref_for_batch[round_idx * 2 + 0] = s0;
        h_ref_for_batch[round_idx * 2 + 1] = s1;
    }
}

// Verify GPU h against CPU-recomputed h on a per-batch basis to keep host RAM
// at one batch at a time.  Returns {batches_checked, first_failing_round} — a
// negative round index means all passed.
struct VerifyResult {
    int32_t  first_fail_round = -1;
    uint32_t first_fail_batch = 0;
    uint32_t first_fail_side  = 0;  // 0 or 1
};

template <uint32_t LOG_Scale_, uint32_t Batches_>
VerifyResult verify_against_cpu(const std::vector<BabyBear8>& h_flat,
                                const std::vector<BabyBear8>& r_flat,
                                uint32_t base_seed) {
    constexpr uint32_t LOG_Scale = LOG_Scale_;
    constexpr uint32_t Batches   = Batches_;
    constexpr uint32_t Scale     = 1u << LOG_Scale;
    constexpr uint32_t Rounds    = LOG_Scale - 1;

    std::vector<BabyBear8> fb(Scale);
    std::vector<BabyBear8> r_batch(Rounds);
    std::vector<BabyBear8> h_ref(Rounds * 2);

    VerifyResult out;
    for (uint32_t b = 0; b < Batches; ++b) {
        fill_batch_f_host(fb.data(), Scale, base_seed + b);

        for (uint32_t rnd = 0; rnd < Rounds; ++rnd) {
            r_batch[rnd] = r_flat[rnd * Batches + b];
        }

        cpu_fold_one_batch<LOG_Scale>(fb.data(), r_batch.data(), h_ref.data());

        for (uint32_t rnd = 0; rnd < Rounds; ++rnd) {
            BabyBear8 gpu0 = h_flat[rnd * Batches * 2 + b * 2 + 0];
            BabyBear8 gpu1 = h_flat[rnd * Batches * 2 + b * 2 + 1];
            BabyBear8 ref0 = h_ref[rnd * 2 + 0];
            BabyBear8 ref1 = h_ref[rnd * 2 + 1];
            if (!(gpu0 == ref0)) {
                out.first_fail_round = (int32_t)rnd;
                out.first_fail_batch = b;
                out.first_fail_side  = 0;
                return out;
            }
            if (!(gpu1 == ref1)) {
                out.first_fail_round = (int32_t)rnd;
                out.first_fail_batch = b;
                out.first_fail_side  = 1;
                return out;
            }
        }
    }
    return out;
}

// Also cross-check that r[round][batch] == BLAKE3(h[round-1][batch]) and that
// r[0][batch] matches the seeded hash.  Catches GPU-BLAKE3 bugs independently
// of the fold oracle above.
template <uint32_t LOG_Scale_, uint32_t Batches_>
bool verify_r_derivation(const std::vector<BabyBear8>& h_flat,
                         const std::vector<BabyBear8>& r_flat) {
    constexpr uint32_t Batches = Batches_;
    constexpr uint32_t Rounds  = LOG_Scale_ - 1;

    for (uint32_t b = 0; b < Batches; ++b) {
        uint8_t buf[64];
        uint8_t digest[32];

        // Round 0: seed = DS || batch_idx (LE u32).
        uint8_t seed_buf[DS_LEN + 4];
        write_ds(seed_buf);
        blake3::store_le_u32(seed_buf + DS_LEN, b);
        blake3::hash_short(seed_buf, DS_LEN + 4, digest);
        BabyBear8 r0_ref = bytes32_to_babybear8(digest);
        if (!(r0_ref == r_flat[0 * Batches + b])) return false;

        // Rounds 1..Rounds-1: hash of previous round's two h points.
        for (uint32_t rnd = 1; rnd < Rounds; ++rnd) {
            encode_babybear8_le(h_flat[(rnd - 1) * Batches * 2 + b * 2 + 0], buf);
            encode_babybear8_le(h_flat[(rnd - 1) * Batches * 2 + b * 2 + 1], buf + 32);
            blake3::hash_short(buf, 64, digest);
            BabyBear8 r_ref = bytes32_to_babybear8(digest);
            if (!(r_ref == r_flat[rnd * Batches + b])) return false;
        }
    }
    return true;
}

// BLAKE3 self-check against the official empty-input test vector.  This proves
// the IV table, round permutation, and final XOR are wired correctly.  The full
// output hash of the empty byte string is deterministic in BLAKE3.
inline bool blake3_self_check() {
    static constexpr uint8_t EXPECTED_EMPTY[32] = {
        0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6,
        0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9, 0x49,
        0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7,
        0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62,
    };
    uint8_t digest[32];
    uint8_t empty[1] = {0};
    blake3::hash_short(empty, 0, digest);
    for (int i = 0; i < 32; ++i) if (digest[i] != EXPECTED_EMPTY[i]) return false;
    return true;
}

}  // namespace sumcheck_d1_blake3

#endif  // __WGSPMM_SUMCHECK_D1_BLAKE3_CUH__
