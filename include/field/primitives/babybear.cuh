#pragma once

#include <cstdlib>

#define HOST_INLINE        __host__ __forceinline__
#define DEVICE_INLINE      __device__ __forceinline__
#define HOST_DEVICE_INLINE __host__ __device__ __forceinline__

struct BabyBear {
    static constexpr uint32_t P = 0x78000001;

    uint32_t value;

    constexpr HOST_DEVICE_INLINE BabyBear() : value(0) {}
    constexpr HOST_DEVICE_INLINE BabyBear(uint32_t v) : value(v < P ? v : v % P) {}

    __host__ static BabyBear rand_host() {
        return BabyBear(static_cast<uint32_t>(std::rand()) % P);
    }

    constexpr HOST_DEVICE_INLINE BabyBear operator+(BabyBear rhs) const {
        uint32_t sum = value + rhs.value;
        return BabyBear(sum >= P ? sum - P : sum);
    }

    constexpr HOST_DEVICE_INLINE BabyBear operator-(BabyBear rhs) const {
        uint32_t sub = value < rhs.value ? value + P - rhs.value : value - rhs.value;
        return BabyBear(sub);
    }

    constexpr HOST_DEVICE_INLINE BabyBear operator*(BabyBear rhs) const {
        uint64_t prod = (uint64_t)value * rhs.value;
        #ifdef __CUDA_ARCH__
            uint64_t q = __umul64hi(prod, 9162596893ULL);
        #else
            uint64_t q = (uint64_t)(((__uint128_t)prod * 9162596893ULL) >> 64);
        #endif
        uint32_t r = prod - q * P;
        if (r >= P)  r -= P;
        return BabyBear(r);
    }

    constexpr HOST_DEVICE_INLINE BabyBear& operator=(uint32_t v) {
        value = (v < P) ? v : v % P;
        return *this;
    }
    
    HOST_DEVICE_INLINE bool operator==(const BabyBear& rhs) const { return value == rhs.value; }
    HOST_DEVICE_INLINE bool operator!=(const BabyBear& rhs) const { return value != rhs.value; }
};


template <typename BaseField>
struct BinomialExtension {
    BaseField c0;
    BaseField c1; 

    constexpr HOST_DEVICE_INLINE BinomialExtension() : c0(), c1() {}
    constexpr HOST_DEVICE_INLINE BinomialExtension(BaseField _c0) : c0(_c0), c1() {}
    constexpr HOST_DEVICE_INLINE BinomialExtension(BaseField _c0, BaseField _c1) : c0(_c0), c1(_c1) {}

    constexpr HOST_DEVICE_INLINE BinomialExtension operator+(const BinomialExtension& rhs) const {
        return {c0 + rhs.c0, c1 + rhs.c1};
    }

    constexpr HOST_DEVICE_INLINE BinomialExtension operator-(const BinomialExtension& rhs) const {
        return {c0 - rhs.c0, c1 - rhs.c1};
    }

    constexpr HOST_DEVICE_INLINE BinomialExtension operator*(const BinomialExtension& rhs) const {
        BaseField a0 = c0, a1 = c1;
        BaseField b0 = rhs.c0, b1 = rhs.c1;

        BaseField t0 = a0 * b0;
        BaseField t1 = a1 * b1;

        BaseField beta_t1 = t1 * get_non_residue();

        BaseField res_c0 = t0 + beta_t1;
        BaseField res_c1 = (a0 + a1) * (b0 + b1) - t0 - t1;

        return {res_c0, res_c1};
    }
    static constexpr HOST_DEVICE_INLINE BaseField get_non_residue();

    __host__ static BinomialExtension rand_host() {
        return BinomialExtension(BaseField::rand_host(), BaseField::rand_host());
    }

    constexpr HOST_DEVICE_INLINE bool operator==(const BinomialExtension& rhs) const {
        return c0 == rhs.c0 && c1 == rhs.c1;
    }

    constexpr HOST_DEVICE_INLINE bool operator!=(const BinomialExtension& rhs) const {
        return !(*this == rhs);
    }
};

using BabyBear2 = BinomialExtension<BabyBear>;

template<>
constexpr HOST_DEVICE_INLINE BabyBear BabyBear2::get_non_residue() {
    return BabyBear(11);
}

using BabyBear4 = BinomialExtension<BabyBear2>;

template<>
constexpr HOST_DEVICE_INLINE BabyBear2 BabyBear4::get_non_residue() {
    return BabyBear2(BabyBear(0), BabyBear(1));
}

using BabyBear8 = BinomialExtension<BabyBear4>;

template<>
constexpr HOST_DEVICE_INLINE BabyBear4 BabyBear8::get_non_residue() {
    return BabyBear4(BabyBear2(0, 0), BabyBear2(1, 0));
}

struct Utils {

    static constexpr HOST_DEVICE_INLINE BabyBear8 from_poly_coeffs(const uint32_t val) {
        return {
            { {val, 0}, {0, 0} },
            { {0, 0}, {0, 0} }
        };
    }

    static constexpr HOST_DEVICE_INLINE BabyBear8 from_poly_coeffs(const BabyBear val) {
        return {
            { {val, 0}, {0, 0} },
            { {0, 0}, {0, 0} }
        };
    }


    static constexpr HOST_DEVICE_INLINE BabyBear8 from_poly_coeffs(const uint32_t arr[8]) {
        return {
            { {arr[0], arr[4]}, {arr[2], arr[6]} },
            { {arr[1], arr[5]}, {arr[3], arr[7]} }
        };
    }

    static constexpr HOST_DEVICE_INLINE BabyBear8 from_poly_coeffs(const BabyBear arr[8]) {
        return {
            { {arr[0], arr[4]}, {arr[2], arr[6]} },
            { {arr[1], arr[5]}, {arr[3], arr[7]} }
        };
    }

    static constexpr HOST_DEVICE_INLINE void extend_int(const BabyBear ext[64], uint8_t ext_int[64 * 32]){
        for(size_t i=0; i<8; i++){
            for(size_t j=0; j<8; j++){
                const uint8_t* ext_addr = (const uint8_t*)(ext + i * 8 + j);

                size_t row_base = (i * 8 + 0) * 32 + j * 4;
                ext_int[row_base + 0] = ext_addr[0]; ext_int[row_base + 1] = 0;             ext_int[row_base + 2] = 0;           ext_int[row_base + 3] = 0; 
                row_base = (i * 8 + 1) * 32 + j * 4;
                ext_int[row_base + 0] = ext_addr[1]; ext_int[row_base + 1] = ext_addr[0];   ext_int[row_base + 2] = 0;           ext_int[row_base + 3] = 0; 
                row_base = (i * 8 + 2) * 32 + j * 4;
                ext_int[row_base + 0] = ext_addr[2]; ext_int[row_base + 1] = ext_addr[1];   ext_int[row_base + 2] = ext_addr[0]; ext_int[row_base + 3] = 0; 
                row_base = (i * 8 + 3) * 32 + j * 4;
                ext_int[row_base + 0] = ext_addr[3]; ext_int[row_base + 1] = ext_addr[2];   ext_int[row_base + 2] = ext_addr[1]; ext_int[row_base + 3] = ext_addr[0]; 
                row_base = (i * 8 + 4) * 32 + j * 4;
                ext_int[row_base + 0] = 0;           ext_int[row_base + 1] = ext_addr[3];   ext_int[row_base + 2] = ext_addr[2]; ext_int[row_base + 3] = ext_addr[1]; 
                row_base = (i * 8 + 5) * 32 + j * 4;
                ext_int[row_base + 0] = 0;           ext_int[row_base + 1] = 0;             ext_int[row_base + 2] = ext_addr[3]; ext_int[row_base + 3] = ext_addr[2]; 
                row_base = (i * 8 + 6) * 32 + j * 4;
                ext_int[row_base + 0] = 0;           ext_int[row_base + 1] = 0;             ext_int[row_base + 2] = 0;           ext_int[row_base + 3] = ext_addr[3]; 
                row_base = (i * 8 + 7) * 32 + j * 4;
                ext_int[row_base + 0] = 0;           ext_int[row_base + 1] = 0;             ext_int[row_base + 2] = 0;           ext_int[row_base + 3] = 0; 
            }
        }
    }


    static constexpr HOST_DEVICE_INLINE void extend_bear(const BabyBear arr_o[8], BabyBear ext[64]){
        BabyBear arr_r[8];
        for(size_t i=0; i<8; i++) arr_r[i] = arr_o[i] * BabyBear(11);

        BabyBear* bias = ext;
        bias[0] = arr_o[0]; bias[1] = arr_r[4]; bias[2] = arr_r[6]; bias[3] = arr_r[2];
        bias[4] = arr_r[7]; bias[5] = arr_r[3]; bias[6] = arr_r[5]; bias[7] = arr_r[1];

        bias = ext + 8;
        bias[0] = arr_o[1]; bias[1] = arr_r[5]; bias[2] = arr_r[7]; bias[3] = arr_r[3];
        bias[4] = arr_o[0]; bias[5] = arr_r[4]; bias[6] = arr_r[6]; bias[7] = arr_r[2];

        bias = ext + 16;
        bias[0] = arr_o[2]; bias[1] = arr_r[6]; bias[2] = arr_o[0]; bias[3] = arr_r[4];
        bias[4] = arr_o[1]; bias[5] = arr_r[5]; bias[6] = arr_r[7]; bias[7] = arr_r[3];

        bias = ext + 24;
        bias[0] = arr_o[3]; bias[1] = arr_r[7]; bias[2] = arr_o[1]; bias[3] = arr_r[5];
        bias[4] = arr_o[2]; bias[5] = arr_r[6]; bias[6] = arr_o[0]; bias[7] = arr_r[4];

        bias = ext + 32;
        bias[0] = arr_o[4]; bias[1] = arr_o[0]; bias[2] = arr_o[2]; bias[3] = arr_r[6];
        bias[4] = arr_o[3]; bias[5] = arr_r[7]; bias[6] = arr_o[1]; bias[7] = arr_r[5];

        bias = ext + 40;
        bias[0] = arr_o[5]; bias[1] = arr_o[1]; bias[2] = arr_o[3]; bias[3] = arr_r[7];
        bias[4] = arr_o[4]; bias[5] = arr_o[0]; bias[6] = arr_o[2]; bias[7] = arr_r[6];

        bias = ext + 48;
        bias[0] = arr_o[6]; bias[1] = arr_o[2]; bias[2] = arr_o[4]; bias[3] = arr_o[0];
        bias[4] = arr_o[5]; bias[5] = arr_o[1]; bias[6] = arr_o[3]; bias[7] = arr_r[7];

        bias = ext + 56;
        bias[0] = arr_o[7]; bias[1] = arr_o[3]; bias[2] = arr_o[5]; bias[3] = arr_o[1];
        bias[4] = arr_o[6]; bias[5] = arr_o[2]; bias[6] = arr_o[4]; bias[7] = arr_o[0];
    }

    static constexpr HOST_DEVICE_INLINE void extend(const BabyBear arr[8], uint8_t ext_int[64 * 32]){
        BabyBear ext[64];
        extend_bear(arr, ext);
        extend_int(ext, ext_int);
    }

    static constexpr HOST_DEVICE_INLINE void extend(const BabyBear8 arr, uint8_t ext_int[64 * 32]){
        BabyBear arr_bear[8];
        arr_bear[0] = arr.c0.c0.c0; arr_bear[1] = arr.c1.c0.c0;
        arr_bear[2] = arr.c0.c1.c0; arr_bear[3] = arr.c1.c1.c0;
        arr_bear[4] = arr.c0.c0.c1; arr_bear[5] = arr.c1.c0.c1;
        arr_bear[6] = arr.c0.c1.c1; arr_bear[7] = arr.c1.c1.c1;
        BabyBear ext[64];
        extend_bear(arr_bear, ext);
        extend_int(ext, ext_int);
    }

    static constexpr HOST_DEVICE_INLINE uint32_t mod(uint64_t val){
        #ifdef __CUDA_ARCH__
            uint64_t q = __umul64hi(val, 9162596893ULL);
        #else
            uint64_t q = (uint64_t)(((__uint128_t)val * 9162596893ULL) >> 64);
        #endif
        uint32_t r = val - q * 0x78000001;
        if (r >= 0x78000001)  r -= 0x78000001;
        return r;
    }


    static constexpr  HOST_DEVICE_INLINE BabyBear mul_by_11(BabyBear t) {
        BabyBear t2 = t + t;
        BabyBear t4 = t2 + t2;
        BabyBear t8 = t4 + t4;
        return t8 + t2 + t;
    }


    // static constexpr HOST_DEVICE_INLINE  void mul_deg1_karatsuba(BabyBear a0, BabyBear a1, BabyBear b0, BabyBear b1, BabyBear &r0, BabyBear &r1, BabyBear &r2) {
    //     BabyBear m0 = a0 * b0;
    //     BabyBear m1 = a1 * b1;
    //     BabyBear sa = a0 + a1;
    //     BabyBear sb = b0 + b1;
    //     BabyBear m2 = sa * sb;
    //     r1 = m2 - m0 - m1;
    //     r0 = m0;
    //     r2 = m1;
    // }


    // static constexpr HOST_DEVICE_INLINE BabyBear2 mul(const BabyBear2& a, const BabyBear2& b) {
    //     BabyBear a0 = a.c0, a1 = a.c1;
    //     BabyBear b0 = b.c0, b1 = b.c1;

    //     BabyBear t0 = a0 * b0;
    //     BabyBear t1 = a1 * b1;
        
    //     BabyBear beta_t1 = mul_by_11(t1);

    //     BabyBear res_c0 = t0 + beta_t1;

    //     BabyBear res_c1 = (a0 + a1) * (b0 + b1) - t0 - t1;

    //     return {res_c0, res_c1};
    // }

    // static constexpr HOST_DEVICE_INLINE BabyBear4 mul(const BabyBear4& a, const BabyBear4& b) {
    //     BabyBear2 a0 = a.c0, a1 = a.c1;
    //     BabyBear2 b0 = b.c0, b1 = b.c1;

    //     BabyBear2 t0 = a0 * b0;
    //     BabyBear2 t1 = a1 * b1;
        
    //     BabyBear2 beta_t1 = {{mul_by_11(t1.c1), t1.c0}};

    //     BabyBear2 res_c0 = t0 + beta_t1;

    //     BabyBear2 res_c1 = (a0 + a1) * (b0 + b1) - t0 - t1;

    //     return {res_c0, res_c1};
    // }



    static constexpr HOST_DEVICE_INLINE BabyBear8 mul(const BabyBear8& a, const BabyBear8& b) {
        BabyBear4 a0 = a.c0, a1 = a.c1;
        BabyBear4 b0 = b.c0, b1 = b.c1;

        BabyBear4 t0 = a0 * b0;
        BabyBear4 t1 = a1 * b1;
        
        BabyBear4 beta_t1 = {{mul_by_11(t1.c1.c1), t1.c1.c0}, {t1.c0.c0, t1.c0.c1}};

        BabyBear4 res_c0 = t0 + beta_t1;

        BabyBear4 res_c1 = (a0 + a1) * (b0 + b1) - t0 - t1;

        return {res_c0, res_c1};
    }

    static constexpr HOST_DEVICE_INLINE BabyBear8 mul(const BabyBear8& a, const BabyBear& b) {
        return {
            { {a.c0.c0.c0 * b, a.c0.c0.c1 * b}, {a.c0.c1.c0 * b, a.c0.c1.c1 * b} },
            { {a.c1.c0.c0 * b, a.c1.c0.c1 * b}, {a.c1.c1.c0 * b, a.c1.c1.c1 * b} }
        };
    }

    static constexpr HOST_DEVICE_INLINE BabyBear8 add(const BabyBear8& a, const BabyBear& b) {
        return {
            { {a.c0.c0.c0 + b, a.c0.c0.c1 + b}, {a.c0.c1.c0 + b, a.c0.c1.c1 + b} },
            { {a.c1.c0.c0 + b, a.c1.c0.c1 + b}, {a.c1.c1.c0 + b, a.c1.c1.c1 + b} }
        };
    }
    

    
};