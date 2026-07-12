#ifndef __WGSPMM_MERKLE_BLAKE3_CUH__
#define __WGSPMM_MERKLE_BLAKE3_CUH__

#include <cstdint>

#include "field/primitives/babybear.cuh"
#include "spmm/wgspmm/blake3.cuh"

namespace merkle_blake3 {

static constexpr uint32_t DIGEST_BYTES = 32;
static constexpr uint32_t LEAF_BYTES   = sizeof(BabyBear8);  // 32 bytes

static constexpr uint32_t IV0 = 0x6A09E667u;
static constexpr uint32_t IV1 = 0xBB67AE85u;
static constexpr uint32_t IV2 = 0x3C6EF372u;
static constexpr uint32_t IV3 = 0xA54FF53Au;
static constexpr uint32_t IV4 = 0x510E527Fu;
static constexpr uint32_t IV5 = 0x9B05688Cu;
static constexpr uint32_t IV6 = 0x1F83D9ABu;
static constexpr uint32_t IV7 = 0x5BE0CD19u;

// Specialised single-block BLAKE3 compression for the Merkle use case: counter=0,
// cv=IV, flags = CHUNK_START|CHUNK_END|ROOT, block_len known at compile time.
// Reusing blake3::round_fn / blake3::permute keeps the mixing schedule identical
// to blake3::hash_short so the digest is byte-for-byte compatible.
template <uint32_t BLOCK_LEN>
__device__ __forceinline__
void compress_single_block(uint32_t m[16], uint32_t out8[8]) {
    constexpr uint32_t FLAGS = blake3::CHUNK_START | blake3::CHUNK_END | blake3::ROOT;

    uint32_t s[16];
    s[0]  = IV0; s[1]  = IV1; s[2]  = IV2; s[3]  = IV3;
    s[4]  = IV4; s[5]  = IV5; s[6]  = IV6; s[7]  = IV7;
    s[8]  = IV0; s[9]  = IV1; s[10] = IV2; s[11] = IV3;
    s[12] = 0u;  s[13] = 0u; s[14] = BLOCK_LEN; s[15] = FLAGS;

    blake3::round_fn(s, m); blake3::permute(m);
    blake3::round_fn(s, m); blake3::permute(m);
    blake3::round_fn(s, m); blake3::permute(m);
    blake3::round_fn(s, m); blake3::permute(m);
    blake3::round_fn(s, m); blake3::permute(m);
    blake3::round_fn(s, m); blake3::permute(m);
    blake3::round_fn(s, m);

    #pragma unroll
    for (int i = 0; i < 8; ++i) out8[i] = s[i] ^ s[i + 8];
}

__device__ __forceinline__
void store_digest(uint32_t* dst_u32, const uint32_t out8[8]) {
    uint4* dst = reinterpret_cast<uint4*>(dst_u32);
    uint4 d0 = { out8[0], out8[1], out8[2], out8[3] };
    uint4 d1 = { out8[4], out8[5], out8[6], out8[7] };
    dst[0] = d0;
    dst[1] = d1;
}

__global__ void leaf_hash_kernel(const BabyBear8* __restrict__ leaves,
                                 uint32_t* __restrict__ digests_u32,
                                 uint64_t n) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    // 32-byte leaf = two uint4s. BabyBear8 / cudaMalloc are 16-byte aligned.
    const uint4* lu4 = reinterpret_cast<const uint4*>(leaves + tid);
    uint4 a = __ldg(lu4 + 0);
    uint4 b = __ldg(lu4 + 1);

    uint32_t m[16];
    m[0]  = a.x; m[1]  = a.y; m[2]  = a.z; m[3]  = a.w;
    m[4]  = b.x; m[5]  = b.y; m[6]  = b.z; m[7]  = b.w;
    #pragma unroll
    for (int i = 8; i < 16; ++i) m[i] = 0u;

    uint32_t out8[8];
    compress_single_block<LEAF_BYTES>(m, out8);
    store_digest(digests_u32 + tid * 8, out8);
}

__global__ void internal_hash_kernel(const uint32_t* __restrict__ children_u32,
                                     uint32_t* __restrict__ parents_u32,
                                     uint64_t n_parents) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_parents) return;

    // 64-byte sibling pair = four uint4s, all 16-byte aligned.
    const uint4* cu4 = reinterpret_cast<const uint4*>(children_u32 + tid * 16);
    uint4 a = __ldg(cu4 + 0);
    uint4 b = __ldg(cu4 + 1);
    uint4 c = __ldg(cu4 + 2);
    uint4 d = __ldg(cu4 + 3);

    uint32_t m[16];
    m[0]  = a.x; m[1]  = a.y; m[2]  = a.z; m[3]  = a.w;
    m[4]  = b.x; m[5]  = b.y; m[6]  = b.z; m[7]  = b.w;
    m[8]  = c.x; m[9]  = c.y; m[10] = c.z; m[11] = c.w;
    m[12] = d.x; m[13] = d.y; m[14] = d.z; m[15] = d.w;

    uint32_t out8[8];
    compress_single_block<2 * DIGEST_BYTES>(m, out8);
    store_digest(parents_u32 + tid * 8, out8);
}

// Build a binary BLAKE3 Merkle tree over `n` BabyBear8 leaves (n must be a power of two).
//   leaves_gpu : device pointer to n BabyBear8 leaves.
//   scratch_a  : device scratch of at least n * 32 bytes (receives level-0 leaf digests).
//   scratch_b  : device scratch of at least (n/2) * 32 bytes (alternates with scratch_a
//                as the tree collapses upward).
// Returns a device pointer to the 32-byte root digest (lives in one of the two scratches).
inline const uint8_t* build(const BabyBear8* leaves_gpu,
                            uint64_t         n,
                            uint8_t*         scratch_a,
                            uint8_t*         scratch_b,
                            cudaStream_t     stream = 0) {
    constexpr uint32_t TPB = 256;
    uint32_t* a32 = reinterpret_cast<uint32_t*>(scratch_a);
    uint32_t* b32 = reinterpret_cast<uint32_t*>(scratch_b);

    // Level 0: hash each leaf.
    {
        uint64_t blocks = (n + TPB - 1) / TPB;
        leaf_hash_kernel<<<(uint32_t)blocks, TPB, 0, stream>>>(leaves_gpu, a32, n);
    }

    uint32_t* cur = a32;
    uint32_t* nxt = b32;
    uint64_t count = n;

    while (count > 1) {
        uint64_t parents = count / 2;
        uint64_t blocks  = (parents + TPB - 1) / TPB;
        internal_hash_kernel<<<(uint32_t)blocks, TPB, 0, stream>>>(cur, nxt, parents);

        uint32_t* tmp = cur;
        cur = nxt;
        nxt = tmp;
        count = parents;
    }

    return reinterpret_cast<const uint8_t*>(cur);
}

}  // namespace merkle_blake3

#endif  // __WGSPMM_MERKLE_BLAKE3_CUH__
