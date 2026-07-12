#ifndef __WGSPMM_BLAKE3_CUH__
#define __WGSPMM_BLAKE3_CUH__

#include <cstdint>
#include <cstddef>
#include <cstring>

#define BLAKE3_HOST_DEVICE __host__ __device__ __forceinline__

namespace blake3 {

// Flag bits (scalar constants are trivially accessible in both host and device).
static constexpr uint32_t CHUNK_START = 1u << 0;
static constexpr uint32_t CHUNK_END   = 1u << 1;
static constexpr uint32_t ROOT        = 1u << 3;

// The IV and message permutation tables are intentionally kept as local
// constexpr arrays inside their using functions — namespace-scope constexpr
// arrays are not visible from __device__ code in CUDA without an explicit
// __device__/__constant__ qualifier, which would in turn make them invisible
// to __host__ callers.  Local constexpr avoids that duality.

BLAKE3_HOST_DEVICE uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

BLAKE3_HOST_DEVICE void g(uint32_t s[16], int a, int b, int c, int d,
                          uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

BLAKE3_HOST_DEVICE void round_fn(uint32_t s[16], const uint32_t m[16]) {
    g(s, 0, 4,  8, 12, m[0],  m[1]);
    g(s, 1, 5,  9, 13, m[2],  m[3]);
    g(s, 2, 6, 10, 14, m[4],  m[5]);
    g(s, 3, 7, 11, 15, m[6],  m[7]);
    g(s, 0, 5, 10, 15, m[8],  m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7,  8, 13, m[12], m[13]);
    g(s, 3, 4,  9, 14, m[14], m[15]);
}

BLAKE3_HOST_DEVICE void permute(uint32_t m[16]) {
    constexpr uint8_t MSG_PERMUTATION[16] = {
        2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8,
    };
    uint32_t tmp[16];
    for (int i = 0; i < 16; ++i) tmp[i] = m[MSG_PERMUTATION[i]];
    for (int i = 0; i < 16; ++i) m[i] = tmp[i];
}

BLAKE3_HOST_DEVICE uint32_t load_le_u32(const uint8_t* p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

BLAKE3_HOST_DEVICE void store_le_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8)  & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

BLAKE3_HOST_DEVICE void compress(const uint32_t cv[8],
                                  const uint8_t block[64],
                                  uint64_t counter,
                                  uint32_t block_len,
                                  uint32_t flags,
                                  uint32_t out[16]) {
    constexpr uint32_t IV_LOCAL[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
    };
    uint32_t s[16];
    s[0] = cv[0]; s[1] = cv[1]; s[2] = cv[2]; s[3] = cv[3];
    s[4] = cv[4]; s[5] = cv[5]; s[6] = cv[6]; s[7] = cv[7];
    s[8]  = IV_LOCAL[0]; s[9]  = IV_LOCAL[1]; s[10] = IV_LOCAL[2]; s[11] = IV_LOCAL[3];
    s[12] = (uint32_t)(counter & 0xFFFFFFFFu);
    s[13] = (uint32_t)(counter >> 32);
    s[14] = block_len;
    s[15] = flags;

    uint32_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = load_le_u32(block + i * 4);

    round_fn(s, m); permute(m);
    round_fn(s, m); permute(m);
    round_fn(s, m); permute(m);
    round_fn(s, m); permute(m);
    round_fn(s, m); permute(m);
    round_fn(s, m); permute(m);
    round_fn(s, m);

    for (int i = 0; i < 8; ++i) out[i]     = s[i] ^ s[i + 8];
    for (int i = 0; i < 8; ++i) out[i + 8] = s[i + 8] ^ cv[i];
}

// Hash inputs of length <= 1024 bytes (single chunk).  Writes 32 bytes (the
// default BLAKE3 output length) to `out`.  Sufficient for Fiat-Shamir.
BLAKE3_HOST_DEVICE void hash_short(const uint8_t* data, uint32_t len, uint8_t out[32]) {
    constexpr uint32_t IV_LOCAL[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
    };
    uint32_t cv[8];
    for (int i = 0; i < 8; ++i) cv[i] = IV_LOCAL[i];

    uint32_t full_blocks = len / 64;
    uint32_t tail = len % 64;
    uint32_t total_blocks = (len == 0) ? 1 : (full_blocks + (tail > 0 ? 1 : 0));

    uint32_t cmp[16];
    uint8_t block[64];

    for (uint32_t j = 0; j < total_blocks; ++j) {
        bool is_first = (j == 0);
        bool is_last  = (j + 1 == total_blocks);

        uint32_t flags = 0;
        if (is_first) flags |= CHUNK_START;
        if (is_last)  flags |= CHUNK_END | ROOT;

        uint32_t block_len = 64;
        if (is_last) block_len = (tail == 0 && len != 0) ? 64u : tail;

        for (int b = 0; b < 64; ++b) {
            uint32_t src_idx = j * 64 + (uint32_t)b;
            block[b] = (src_idx < len) ? data[src_idx] : 0;
        }

        compress(cv, block, /*counter=*/0, block_len, flags, cmp);

        if (!is_last) {
            for (int i = 0; i < 8; ++i) cv[i] = cmp[i];
        }
    }

    for (int i = 0; i < 8; ++i) store_le_u32(out + i * 4, cmp[i]);
}

}  // namespace blake3

#endif  // __WGSPMM_BLAKE3_CUH__
