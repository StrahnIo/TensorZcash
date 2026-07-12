#ifndef __WGSPMM_H__
#define __WGSPMM_H__

#define CURVE_ID BLS12_381

#include <cuda.h>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/fast_math.h>
#include <driver_types.h>
#include <cstdint>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>
#include <cute/numeric/numeric_types.hpp>
#include "spmm/wgspmm/mma_utils.h"
#include "spmm/wgspmm/scheduler.h"
#include "spmm/wgspmm/tma_utils.h"
#include "spmm/wgspmm/wgmma_utils.h"
#include "utils/basic_utils.h"
#include "field/primitives/field.cuh"
#include "field/primitives/projective.cuh"
#include "field/curves/curve_config.cuh"
#include "field/utils/ptx.cuh"

using namespace libff;

template <uint32_t n, uint32_t k, uint32_t gk, uint32_t stages>
struct SumCheckConfig {
  static constexpr uint32_t SHAPE_M = n * 2;
  static constexpr uint32_t SHAPE_N = n * 2;
  static constexpr uint32_t SHAPE_K = k / 2; 

  static constexpr uint32_t BLOCK_M = 64;
  static constexpr uint32_t BLOCK_N = 64;
  static constexpr uint32_t BLOCK_K = 128;
  static constexpr uint32_t GRID_K = gk / 2;

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = 32;
  static constexpr uint32_t MMA_K = 32;
  
  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = 1;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_K;
  static constexpr uint32_t kNumIterations =
      ceil_div(GRID_K, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum = BLOCK_M * BLOCK_N / 256;

  static constexpr uint32_t SMEM_F_SIZE_PER_STAGE =
      BLOCK_M * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_G_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_U_SIZE_PER_STAGE =
      BLOCK_M * BLOCK_K * sizeof(uint8_t);

  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);
  static constexpr uint32_t SMEM_D_SIZE = BLOCK_M * BLOCK_N * sizeof(uint32_t);

  static constexpr uint32_t SMEM_F_SIZE = kNumStages * SMEM_F_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_G_SIZE = kNumStages * SMEM_G_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_R_SIZE = SHAPE_M * SHAPE_N * sizeof(uint8_t);
  static constexpr uint32_t SMEM_U_SIZE = kNumStages * SMEM_U_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_BARRIER_SIZE =
      kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE = SMEM_F_SIZE + SMEM_G_SIZE +  
                                        + SMEM_BARRIER_SIZE + SMEM_D_SIZE + SMEM_R_SIZE + SMEM_U_SIZE;


  static_assert(SMEM_SIZE <= 232448); // for H100
  static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_K, GRID_K);
  static constexpr uint32_t GRID_DIM_Y = 1;

  static constexpr uint32_t kNumTMAThreads = 32;
  static constexpr uint32_t kNumComputeThreads = 256;
  static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;

  static_assert(SHAPE_N % 8 == 0);
  static_assert(SHAPE_M >= BLOCK_M && SHAPE_M % BLOCK_M == 0);
  static_assert(SHAPE_N >= BLOCK_N && SHAPE_N % BLOCK_N == 0);
  static_assert(SHAPE_K >= BLOCK_K && SHAPE_K % BLOCK_K == 0);
};

__device__ __forceinline__ void matrix_trans(uint32_t& a00, uint32_t& a01, uint32_t& a10, uint32_t& a11)
{
  const uint32_t lane_idx = get_lane_id();
  uint32_t t0, t1, t2, t3;
  t0 = __byte_perm(a00, a01, 0x5410);
  t1 = __byte_perm(a00, a01, 0x7632);
  t2 = __byte_perm(a10, a11, 0x5410);
  t3 = __byte_perm(a10, a11, 0x7632);

  a00 = __byte_perm(t0, t2, 0x6420);
  a01 = __byte_perm(t0, t2, 0x7531); 
  a10 = __byte_perm(t1, t3, 0x6420);
  a11 = __byte_perm(t1, t3, 0x7531);

  int groupID =  (lane_idx % 4) + (lane_idx >> 4) * 4;
  int threadID_in_group = (lane_idx % 16) >> 2;
  
  uint32_t readA, readB, readC, readD;
  if(threadID_in_group == 0){
    readA = a01;
    readB = a10;
    readC = a11;
    readD = a00;
  }
  if(threadID_in_group == 1) {
    readA = a10;
    readB = a11;
    readC = a00;
    readD = a01;
  }
  if(threadID_in_group == 2) {
    readA = a11;
    readB = a00;
    readC = a01;
    readD = a10;
  }
  if(threadID_in_group == 3) {
    readA = a00;
    readB = a01;
    readC = a10;
    readD = a11;
  }

  uint32_t v00, v01, v10, v11;
  v00 = __shfl_sync(0xffffffff, readA, (lane_idx - 4) % 16 + (lane_idx >> 4) * 16);
  v01 = __shfl_sync(0xffffffff, readB, (lane_idx - 8) % 16 + (lane_idx >> 4) * 16);
  v10 = __shfl_sync(0xffffffff, readC, (lane_idx - 12) % 16 + (lane_idx >> 4) * 16);
  v11 = __shfl_sync(0xffffffff, readD, (lane_idx - 16) % 16 + (lane_idx >> 4) * 16);;

  if(threadID_in_group == 0){
    a11 = v00;
    a10 = v01;
    a01 = v10;
    a00 = v11;
  }
  if(threadID_in_group == 1) {
    a00 = v00;
    a11 = v01;
    a10 = v10;
    a01 = v11;
  }
  if(threadID_in_group == 2) {
    a01 = v00;
    a00 = v01;
    a11 = v10;
    a10 = v11; 
  }
  if(threadID_in_group == 3) {
    a10 = v00;
    a01 = v01;
    a00 = v10;
    a11 = v11;
  }
  t0 = __byte_perm(a00, a01, 0x5410);
  t1 = __byte_perm(a00, a01, 0x7632);
  t2 = __byte_perm(a10, a11, 0x5410);
  t3 = __byte_perm(a10, a11, 0x7632);

  a00 = __byte_perm(t0, t2, 0x6420);
  a01 = __byte_perm(t0, t2, 0x7531); 
  a10 = __byte_perm(t1, t3, 0x6420);
  a11 = __byte_perm(t1, t3, 0x7531);
}

__device__ __forceinline__ void matrix_exchange(uint32_t& a00, uint32_t& a01, uint32_t& a10, uint32_t& a11)
{
  const uint32_t lane_idx = get_lane_id();
  uint32_t t0, t1, t2, t3;

  int groupID =  lane_idx >> 2;
  int threadID_in_group = lane_idx % 4;
  
  uint32_t readA, readB, readC, readD;
  if(threadID_in_group == 0){
    readA = a01;
    readB = a10;
    readC = a11;
    readD = a00;
  }
  if(threadID_in_group == 1) {
    readA = a10;
    readB = a11;
    readC = a00;
    readD = a01;
  }
  if(threadID_in_group == 2) {
    readA = a11;
    readB = a00;
    readC = a01;
    readD = a10;
  }
  if(threadID_in_group == 3) {
    readA = a00;
    readB = a01;
    readC = a10;
    readD = a11;
  }

  uint32_t v00, v01, v10, v11;
  v00 = __shfl_sync(0xffffffff, readA, (threadID_in_group - 1) % 4 + groupID * 4);
  v01 = __shfl_sync(0xffffffff, readB, (threadID_in_group - 2) % 4 + groupID * 4);
  v10 = __shfl_sync(0xffffffff, readC, (threadID_in_group - 3) % 4 + groupID * 4);
  v11 = __shfl_sync(0xffffffff, readD, (threadID_in_group - 4) % 4 + groupID * 4);;

  if(threadID_in_group == 0){
    a11 = v00;
    a10 = v01;
    a01 = v10;
    a00 = v11;
  }
  if(threadID_in_group == 1) {
    a00 = v00;
    a11 = v01;
    a10 = v10;
    a01 = v11;
  }
  if(threadID_in_group == 2) {
    a01 = v00;
    a00 = v01;
    a11 = v10;
    a10 = v11; 
  }
  if(threadID_in_group == 3) {
    a10 = v00;
    a01 = v01;
    a00 = v10;
    a11 = v11;
  }
}

template <typename Config>
__global__ void sumcheck(const __grid_constant__ CUtensorMap tensor_map_f,
                      const __grid_constant__ CUtensorMap tensor_map_g,
                      const uint8_t* r_data_gpu,
                       const __grid_constant__ CUtensorMap tensor_map_d,
                      const __grid_constant__ CUtensorMap tensor_map_u) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_u));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  static_assert(Config::SMEM_D_SIZE % 1024 == 0);

  auto smem_d = reinterpret_cast<uint32_t*>(smem_buffer);
  uint8_t* smem_f[Config::kNumStages];
  uint8_t* smem_g[Config::kNumStages];
  uint8_t* smem_u[Config::kNumStages];
  uint8_t* smem_r;
  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_f[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_D_SIZE +
                                        i * Config::SMEM_F_SIZE_PER_STAGE);

    smem_g[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_F_SIZE + 
                                        i * Config::SMEM_G_SIZE_PER_STAGE);

    smem_u[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_F_SIZE +  Config::SMEM_G_SIZE +
                                        i * Config::SMEM_U_SIZE_PER_STAGE);
  }

  smem_r = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_F_SIZE + 
                                        Config::SMEM_G_SIZE + Config::SMEM_U_SIZE);

  // Fill barriers
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_D_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + Config::SMEM_R_SIZE + Config::SMEM_U_SIZE);
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    full_barriers[i] = barrier + i;
    empty_barriers[i] = barrier + Config::kNumStages + i;
  }

  // Initialize barriers
  static_assert(Config::kNumTMAMulticast <= 32, "Too many TMA multicast");
  if (threadIdx.x == Config::kNumComputeThreads) {
#pragma unroll
    for (int i = 0; i < Config::kNumStages; i++) {
      full_barriers[i]->init(1);
      empty_barriers[i]->init(Config::kNumTMAMulticast *
                              Config::kNumComputeThreads / 32);
    }
    cutlass::arch::fence_view_async_shared();
    (Config::kNumTMAMulticast > 1) ? cutlass::arch::fence_barrier_init()
                                   : void();
  }
  (Config::kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

  // For pipeline unrolling
  struct DivisibleK {};
  struct NotDivisibleK {};
  auto launch_k_iterations = [](const auto& func) {
    if constexpr (Config::GRID_K % Config::kFullKOfAllStages == 0) {
      // #pragma unroll
      for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter)
        func(k_iter, DivisibleK{});
    } else {
      // #pragma unroll
      for (int k_iter = 0; k_iter < Config::kNumIterations - 1; ++k_iter)
        func(k_iter, DivisibleK{});
      func(Config::kNumIterations - 1, NotDivisibleK{});
    }
  };

  // Block scheduler
  uint32_t k_grid_idx = blockIdx.x;
  if (threadIdx.x >= Config::kNumComputeThreads) {

    cutlass::arch::warpgroup_reg_dealloc<40>();
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      launch_k_iterations([&](int k_iter, auto type) {
        constexpr bool kHasDivisibleStages =
            std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages =
            kHasDivisibleStages
                ? Config::kNumStages
                : (Config::GRID_K % Config::kFullKOfAllStages) /
                      Config::BLOCK_K;
        static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);

          auto& full_barrier = *full_barriers[s];
          int k_block_idx = k_iter * Config::kNumStages + s;

          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier),
                   smem_f[s], (k_block_idx + k_grid_idx * (Config::GRID_K / Config::BLOCK_K)) * Config::BLOCK_K,
                   0);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier),
                   smem_g[s], (k_block_idx + k_grid_idx * (Config::GRID_K / Config::BLOCK_K)) * Config::BLOCK_K,
                   0);

          full_barrier.arrive_and_expect_tx(Config::SMEM_F_SIZE_PER_STAGE +
                                            Config::SMEM_G_SIZE_PER_STAGE);
        }

// Wait unaligned cases
#pragma unroll
        for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
          empty_barriers[s]->wait((k_iter + 1) & 1);
          full_barriers[s]->arrive();
        }
      });

      // To safely deconstruct distributed shared barriers, we need another round of empty waits
      if constexpr (Config::kNumTMAMulticast > 1) {
#pragma unroll
        for (uint32_t s = 0; s < Config::kNumStages; s++) {
          empty_barriers[s]->wait(1);
        }
      }
    }
  }
  else {
    auto store_r = [&](auto m, auto k, uint32_t value) {
      auto r_u32_ptr = reinterpret_cast<uint32_t*>(smem_r);
      auto offset = m * Config::BLOCK_N + k;

      return store_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_64B>(
          r_u32_ptr, offset / 4, value);
    };

    for(size_t i=threadIdx.x; i < Config::SMEM_R_SIZE; i+= Config::kNumComputeThreads){
      size_t row = i / 64;
      size_t col = i % 64;
      store_r(row, col, r_data_gpu[i]);
    }

    // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
    const auto math_wg_idx =
        __shfl_sync(0xffffffff, threadIdx.x / Config::kNumComputeThreads, 0);

    // Compute warpgroup
    uint32_t accum[Config::kNumAccum] = {};

    // Empty barrier arrival
    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    launch_k_iterations([&](int k_iter, auto type) {
      constexpr bool kHasDivisibleStages =
          std::is_same_v<decltype(type), DivisibleK>;
      constexpr int kNumInnerStages =
          kHasDivisibleStages
              ? Config::kNumStages
              : (Config::GRID_K % Config::kFullKOfAllStages) / Config::BLOCK_K;
      static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

          auto load_f = [&](auto m, auto k) {
            auto f_u32_ptr = reinterpret_cast<const uint32_t*>(smem_f[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
                f_u32_ptr, offset / 4);
          };
        
          auto load_g = [&](auto m, auto k) {
            auto g_u32_ptr = reinterpret_cast<const uint32_t*>(smem_g[s]);
            auto offset = m * Config::BLOCK_K + k;

            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
                g_u32_ptr, offset / 4);
          };

          auto store_u = [&](auto m, auto k, uint32_t value) {
            auto u_u32_ptr = reinterpret_cast<uint32_t*>(smem_u[s]);
            auto offset = m * 128 + k;

            return store_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_128B>(
            u_u32_ptr, offset / 4, value);
          };


          uint32_t a00, a01, a10, a11;
          uint32_t b00, b01, b10, b11;
          {
            int groupID =  (lane_idx % 4) + (lane_idx >> 4) * 4;
            int threadID_in_group = (lane_idx % 16) >> 2;
            int m_base = (groupID % 4) * 4; 
            int k_base = warp_idx * 16 + (warp_idx >> 2) * Config::MMA_M;  

            int lane_m = threadID_in_group * 4;
            int lane_k = (groupID >> 2) * 4;

            int m = m_base + lane_m;
            int k = k_base + lane_k;

            a00 = load_f(m + 0, k + 0);
            a01 = load_f(m + 16, k + 0);
            a10 = load_f(m + 0, k + 8);
            a11 = load_f(m + 16, k + 8);

            b00 = load_f(m + 32, k + 0);
            b01 = load_f(m + 48, k + 0);
            b10 = load_f(m + 32, k + 8);
            b11 = load_f(m + 48, k + 8);
          }
          matrix_trans(a00, a01, a10, a11);
          matrix_trans(b00, b01, b10, b11);

#pragma unroll 1
        for (int iter_n = 0; iter_n < Config::BLOCK_N / Config::MMA_N / 2; iter_n++) {
          {
            uint32_t accum[16] = {};
    #pragma unroll
            for (int i = 0; i < 16; i++) {
              warpgroup_fence_operand(accum[i]);
            }
            warpgroup_arrive();
            auto desc_r1 = make_smem_desc(smem_r + iter_n * 32 * 64, 2, 0, 512);
            MMA_64x32x32_S32U8U8_RS_TN::fma(
              a00, a10, a01, a11,
              desc_r1,
              accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7],
              accum[8], accum[9], accum[10], accum[11], accum[12], accum[13], accum[14], accum[15]
            );

            auto desc_r2 = make_smem_desc(smem_r + Config::MMA_K + iter_n * 32 * 64, 2, 0, 512);
            MMA_64x32x32_S32U8U8_RS_TN::fma(
              b00, b10, b01, b11,
              desc_r2,
              accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7],
              accum[8], accum[9], accum[10], accum[11], accum[12], accum[13], accum[14], accum[15]
            );
            warpgroup_commit_batch();
    #pragma unroll
            for (int i = 0; i < 16; i++) {
              warpgroup_fence_operand(accum[i]);
            }
            warpgroup_wait<0>();

    #pragma unroll
            for(size_t i=0; i<16; i++) accum[i] &= 0x7F;

            uint32_t t0, t1;
            t0 = __byte_perm(accum[0], accum[2], 0x5410);
            t1 = __byte_perm(accum[1], accum[3], 0x5410);
            uint32_t a1 = __byte_perm(t0, t1, 0x6420);

            t0 = __byte_perm(accum[4], accum[6], 0x5410);
            t1 = __byte_perm(accum[5], accum[7], 0x5410);
            uint32_t a2 = __byte_perm(t0, t1, 0x6420);

            t0 = __byte_perm(accum[8], accum[10], 0x5410);
            t1 = __byte_perm(accum[9], accum[11], 0x5410);
            uint32_t a3 = __byte_perm(t0, t1, 0x6420);

            t0 = __byte_perm(accum[12], accum[14], 0x5410);
            t1 = __byte_perm(accum[13], accum[15], 0x5410);
            uint32_t a4 = __byte_perm(t0, t1, 0x6420);

            uint32_t publish_1 = (lane_idx & 4) ? a1 : a2;
            uint32_t got_1 = __shfl_sync(0xFFFFFFFF, publish_1, lane_idx ^ 4);
            uint32_t publish_2 = (lane_idx & 4) ? a3 : a4;
            uint32_t got_2 = __shfl_sync(0xFFFFFFFF, publish_2, lane_idx ^ 4);

            uint32_t target_1 = (lane_idx & 4) ? a2 : a1;
            uint32_t target_2 = (lane_idx & 4) ? a4 : a3;

            a1 = __byte_perm(got_1, target_1, 0x5410);
            a2 = __byte_perm(got_1, target_1, 0x7632);
            a3 = __byte_perm(got_2, target_2, 0x5410);
            a4 = __byte_perm(got_2, target_2, 0x7632);

            uint32_t row_1 = (threadIdx.x & 0x7) * 2;
            uint32_t row_2 = (threadIdx.x & 0x7) * 2 + 1;
            uint32_t row_3 = (threadIdx.x & 0x7) * 2 + 16;
            uint32_t row_4 = (threadIdx.x & 0x7) * 2 + 17;
            uint32_t col = (threadIdx.x >> 3) * 4;

            store_u(row_1, col, a1);
            store_u(row_2, col, a2);
            store_u(row_3, col, a3);
            store_u(row_4, col, a4);
          }
        }

        {
          int groupID =  (lane_idx % 4) + (lane_idx >> 4) * 4;
          int threadID_in_group = (lane_idx % 16) >> 2;
          int m_base = (groupID % 4) * 4; 
          int k_base = warp_idx * 16 + (warp_idx >> 2) * Config::MMA_M; 

          int lane_m = threadID_in_group * 4;
          int lane_k = (groupID >> 2) * 4;

          int m = m_base + lane_m;
          int k = k_base + lane_k;

          a00 = load_g(m + 0, k + 0);
          a01 = load_g(m + 16, k + 0);
          a10 = load_g(m + 0, k + 8);
          a11 = load_g(m + 16, k + 8);

          b00 = load_g(m + 32, k + 0);
          b01 = load_g(m + 48, k + 0);
          b10 = load_g(m + 32, k + 8);
          b11 = load_g(m + 48, k + 8);
        }
        matrix_trans(a00, a01, a10, a11);
        matrix_trans(b00, b01, b10, b11);

#pragma unroll 1
        for (int iter_n = 0; iter_n < Config::BLOCK_N / Config::MMA_N / 2; iter_n++) {
          {
            uint32_t accum[16] = {};
    #pragma unroll
            for (int i = 0; i < 16; i++) {
              warpgroup_fence_operand(accum[i]);
            }
            warpgroup_arrive();
            auto desc_r1 = make_smem_desc(smem_r + iter_n * 32 * 64, 2, 0, 512);
            MMA_64x32x32_S32U8U8_RS_TN::fma(
              a00, a10, a01, a11,
              desc_r1,
              accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7],
              accum[8], accum[9], accum[10], accum[11], accum[12], accum[13], accum[14], accum[15]
            );
            auto desc_r2 = make_smem_desc(smem_r + Config::MMA_K + iter_n * 32 * 64, 2, 0, 512);
            MMA_64x32x32_S32U8U8_RS_TN::fma(
              b00, b10, b01, b11,
              desc_r2,
              accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7],
              accum[8], accum[9], accum[10], accum[11], accum[12], accum[13], accum[14], accum[15]
            );
            warpgroup_commit_batch();
    #pragma unroll
            for (int i = 0; i < 16; i++) {
              warpgroup_fence_operand(accum[i]);
            }
            warpgroup_wait<0>();

    #pragma unroll
            for(size_t i=0; i<16; i++) accum[i] &= 0x7F;
            
            uint32_t t0, t1;
            t0 = __byte_perm(accum[0], accum[2], 0x5410);
            t1 = __byte_perm(accum[1], accum[3], 0x5410);
            uint32_t a1 = __byte_perm(t0, t1, 0x6420);

            t0 = __byte_perm(accum[4], accum[6], 0x5410);
            t1 = __byte_perm(accum[5], accum[7], 0x5410);
            uint32_t a2 = __byte_perm(t0, t1, 0x6420);

            t0 = __byte_perm(accum[8], accum[10], 0x5410);
            t1 = __byte_perm(accum[9], accum[11], 0x5410);
            uint32_t a3 = __byte_perm(t0, t1, 0x6420);

            t0 = __byte_perm(accum[12], accum[14], 0x5410);
            t1 = __byte_perm(accum[13], accum[15], 0x5410);
            uint32_t a4 = __byte_perm(t0, t1, 0x6420);

            uint32_t publish_1 = (lane_idx & 4) ? a1 : a2;
            uint32_t got_1 = __shfl_sync(0xFFFFFFFF, publish_1, lane_idx ^ 4);
            uint32_t publish_2 = (lane_idx & 4) ? a3 : a4;
            uint32_t got_2 = __shfl_sync(0xFFFFFFFF, publish_2, lane_idx ^ 4);

            uint32_t target_1 = (lane_idx & 4) ? a2 : a1;
            uint32_t target_2 = (lane_idx & 4) ? a4 : a3;

            a1 = __byte_perm(got_1, target_1, 0x5410);
            a2 = __byte_perm(got_1, target_1, 0x7632);
            a3 = __byte_perm(got_2, target_2, 0x5410);
            a4 = __byte_perm(got_2, target_2, 0x7632);

            uint32_t row_1 = (threadIdx.x & 0x7) * 2 + 32;
            uint32_t row_2 = (threadIdx.x & 0x7) * 2 + 33;
            uint32_t row_3 = (threadIdx.x & 0x7) * 2 + 48;
            uint32_t row_4 = (threadIdx.x & 0x7) * 2 + 49;
            uint32_t col = (threadIdx.x >> 3) * 4;

            store_u(row_1, col, a1);
            store_u(row_2, col, a2);
            store_u(row_3, col, a3);
            store_u(row_4, col, a4);
          }
        }

        if (threadIdx.x == 0){
            int k_block_idx = k_iter * Config::kNumStages + s;
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_u, smem_u[s],
                  (k_block_idx + k_grid_idx * (Config::GRID_K / Config::BLOCK_K)) * Config::BLOCK_K,
                  0);
            cute::tma_store_arrive();
        }

#pragma unroll
          for (int i = 0; i < Config::kNumAccum; i++) {
            warpgroup_fence_operand(accum[i]);
          }
          warpgroup_arrive();
#pragma unroll
          for (int iter_k = 0; iter_k < Config::BLOCK_K / Config::MMA_K; iter_k++) {
            auto desc_f = make_smem_desc(smem_f[s] + iter_k * Config::MMA_K, 1);
            auto desc_g = make_smem_desc(smem_g[s] + iter_k * Config::MMA_K + iter_k * Config::MMA_K + (warp_idx >> 2) * Config::BLOCK_K * Config::BLOCK_N / 2, 1);
            MMA_64x32x32_S32U8U8_SS_TN::fma(
              desc_f,
              desc_g,
              accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7],
              accum[8], accum[9], accum[10], accum[11], accum[12], accum[13], accum[14], accum[15]
            );
          }
          warpgroup_commit_batch();

#pragma unroll
          for (int i = 0; i < Config::kNumAccum; i++) {
            warpgroup_fence_operand(accum[i]);
          }
          warpgroup_wait<0>();

        if(threadIdx.x == 0) cute::tma_store_wait<0>();

        empty_barrier_arrive(s);
      }

// Wait unaligned cases
#pragma unroll
      for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
        full_barriers[s]->wait(k_iter & 1);
        empty_barrier_arrive(s);
      }
    });

    // Write back to shared memory using STSM
    static_assert(Config::kNumAccum % 4 == 0, "Invalid STSM x2 vectorization");


    for (int iter_n = 0; iter_n < 4; iter_n++){
      int m_base = (warp_idx & 3) * 16;
      int n_base = (warp_idx >> 2) * 32 + iter_n * 8;
      int groupID           = lane_idx >> 2;
      int threadID_in_group = lane_idx & 3;
      smem_d[(m_base + groupID) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 0] = accum[iter_n * 4 + 0];
      smem_d[(m_base + groupID) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 1] = accum[iter_n * 4 + 1];
      smem_d[(m_base + groupID + 8) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 0] = accum[iter_n * 4 + 2];
      smem_d[(m_base + groupID + 8) * Config::BLOCK_N + n_base + (threadID_in_group * 2) + 1] = accum[iter_n * 4 + 3];
    }

    cute::tma_store_fence();
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // Use TMA store to write back to global memory
    if (threadIdx.x == 0) {
      cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d,
                                    0 * Config::BLOCK_N,
                                    k_grid_idx * Config::BLOCK_M);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    __syncwarp();
  }
}

template <uint32_t n, uint32_t k, uint32_t gk, uint32_t stages>
void sumcheck(uint8_t* f_data_gpu, uint8_t* g_data_gpu, uint8_t* r_data_gpu, uint32_t* output_gpu, uint8_t* u_data_gpu) {
  using Config = SumCheckConfig<n, k, gk, stages>;

  // tensor map
  auto tma_f_desc = make_2d_tma_desc(
      (uint8_t*) f_data_gpu, Layout::RowMajor, 2*n, k/2, Config::BLOCK_N,
      Config::BLOCK_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_g_desc = make_2d_tma_desc(
      (uint8_t*) g_data_gpu, Layout::RowMajor, 2*n, k/2, Config::BLOCK_N, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);
  auto tma_u_desc = make_2d_tma_desc(
      (uint8_t*) g_data_gpu, Layout::RowMajor, 2*n, k/2, Config::BLOCK_N, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B);

  auto tma_d_desc = make_2d_tma_desc(
      output_gpu, Layout::RowMajor, 2 * n * (Config::SHAPE_K / Config::GRID_K), 2 * n , Config::BLOCK_M, Config::BLOCK_N,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = sumcheck<Config>;
  CUDA_CALL(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Config::SMEM_SIZE));

  // Cluster launch
  cudaLaunchConfig_t config;
  config.gridDim = grid_dim;
  config.blockDim = block_dim;
  config.dynamicSmemBytes = Config::SMEM_SIZE;
  config.stream = nullptr;

  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {1, 1, 1};
  config.attrs = &attr;
  config.numAttrs = 1;

  // // Launch
  CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_f_desc, 
                               tma_g_desc, r_data_gpu, tma_d_desc, tma_u_desc));
  CUDA_CALL(cudaDeviceSynchronize());
}

#endif  // __WGSPMM_H__