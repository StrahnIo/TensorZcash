#ifndef __SUMCHECK_H__
#define __SUMCHECK_H__

#define CURVE_ID BLS12_381

#include <openssl/sha.h>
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
#include "field/primitives/babybear.cuh"
#include "field/primitives/projective.cuh"
#include "field/curves/curve_config.cuh"
#include "field/utils/ptx.cuh"
#include <thread>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

using namespace libff;


BabyBear8 secure_hash_ptr(const void* data, size_t length) {
    uint32_t digest[8];
    SHA256_CTX ctx;
    SHA256_Init(&ctx);
    SHA256_Update(&ctx, data, length * sizeof(BabyBear8));
    SHA256_Final((unsigned char*)digest, &ctx);
    return Utils::from_poly_coeffs(digest);
}


template <uint32_t Fsize, uint32_t Scale, uint32_t Blocks_pre_Batch, uint32_t Batches,  uint32_t stages>
struct SumCheck_D1_Config {
  static constexpr uint32_t SHAPE_M = Scale;
  static constexpr uint32_t SHAPE_N = 2 * Fsize;
  static constexpr uint32_t SHAPE_K = Fsize; 

  static constexpr uint32_t BLOCK_M = 128;
  static constexpr uint32_t BLOCK_N = 2 * Fsize;
  static constexpr uint32_t BLOCK_K = Fsize;

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = 16;
  static constexpr uint32_t MMA_K = 32;
  
  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = 1;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_M;
  static constexpr uint32_t kNumIterations = ceil_div(SHAPE_M / Blocks_pre_Batch, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum = MMA_M * MMA_N / 128;


static constexpr uint32_t SMEM_QF0_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_QF1_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_QF2_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_QF3_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);

static constexpr uint32_t SMEM_R_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_IR_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

static constexpr uint32_t SMEM_D1_SIZE = BLOCK_M * (BLOCK_K / 4) * sizeof(uint32_t);
static constexpr uint32_t SMEM_D2_SIZE = BLOCK_M * (BLOCK_K / 4) * sizeof(uint32_t);

static constexpr uint32_t SMEM_QF0_SIZE = kNumStages * SMEM_QF0_SIZE_PER_STAGE;
static constexpr uint32_t SMEM_QF1_SIZE = kNumStages * SMEM_QF1_SIZE_PER_STAGE;
static constexpr uint32_t SMEM_QF2_SIZE = kNumStages * SMEM_QF2_SIZE_PER_STAGE;
static constexpr uint32_t SMEM_QF3_SIZE = kNumStages * SMEM_QF3_SIZE_PER_STAGE;

static constexpr uint32_t SMEM_F_SIZE = SMEM_QF0_SIZE + SMEM_QF1_SIZE + SMEM_QF2_SIZE + SMEM_QF3_SIZE;
static constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

static constexpr uint32_t SMEM_SIZE = SMEM_F_SIZE + SMEM_R_SIZE + SMEM_IR_SIZE + SMEM_BARRIER_SIZE + SMEM_D1_SIZE + SMEM_D2_SIZE;

static constexpr uint32_t GRID_DIM_X = Blocks_pre_Batch;
static constexpr uint32_t GRID_DIM_Y = Batches;

static constexpr uint32_t kNumTMAThreads = 32;
static constexpr uint32_t kNumComputeThreads = 256;
static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;

};


template <typename Config>
__global__ void sumcheck_d1_tensor_kernel(const __grid_constant__ CUtensorMap tensor_map_r,
                      const __grid_constant__ CUtensorMap tensor_map_ir,
                       const __grid_constant__ CUtensorMap tensor_map_f,
                       const __grid_constant__ CUtensorMap tensor_map_d,
                        uint64_t* h_data) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_ir));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  uint8_t* smem_r = reinterpret_cast<uint8_t*>(smem_buffer);
  uint8_t* smem_ir = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE);
  uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE +  Config::SMEM_IR_SIZE);
  uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE +  Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE);
  uint8_t* smem_qf0[Config::kNumStages];
  uint8_t* smem_qf1[Config::kNumStages];
  uint8_t* smem_qf2[Config::kNumStages];
  uint8_t* smem_qf3[Config::kNumStages];

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_qf0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF0_SIZE_PER_STAGE);
    smem_qf1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF1_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE);
    smem_qf2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF2_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE + Config::SMEM_QF1_SIZE);
    smem_qf3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_QF3_SIZE_PER_STAGE + Config::SMEM_QF0_SIZE + Config::SMEM_QF1_SIZE + Config::SMEM_QF2_SIZE);
  }

  // Fill barriers
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE);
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
    for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter)
        func(k_iter, DivisibleK{});
  };

  // Block scheduler
  uint32_t k_grid_idx = blockIdx.x;
  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      launch_k_iterations([&](int k_iter, auto type) {
        constexpr bool kHasDivisibleStages = std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);

          auto& full_barrier = *full_barriers[s];
          int global_stage = k_iter * Config::kNumStages + s;
          int tx_size = 0;

          if(global_stage == 0){
            tma_copy(&tensor_map_r, reinterpret_cast<uint64_t*>(&full_barrier), smem_r, 0, batch_idx * Config::SHAPE_N);
            tma_copy(&tensor_map_ir, reinterpret_cast<uint64_t*>(&full_barrier), smem_ir, 0, batch_idx * Config::SHAPE_N);
            tx_size += Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE;
          }

          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tx_size += Config::SMEM_QF0_SIZE_PER_STAGE + Config::SMEM_QF1_SIZE_PER_STAGE + Config::SMEM_QF2_SIZE_PER_STAGE + Config::SMEM_QF3_SIZE_PER_STAGE;

          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  }
  else {

    uint32_t accum[Config::kNumAccum] = {};
    uint64_t hval_0[4] = {};
    uint64_t hval_1[4] = {};

    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    uint32_t b0, b1, b2, b3;
    if(lane_idx % 4 == 0){
      b0 = 0xFFDDDDE;
      b1 = 0xFFFFFFE;
      b2 = 0x10000;
      b3 = 0x1;
    }
    if(lane_idx % 4 == 1){
      b0 = 0x1;
      b1 = 0xFFDDDDE;
      b2 = 0xFFFFFFE;
      b3 = 0x10000;
    }
    if(lane_idx % 4 == 2){
      b0 = 0x10000;
      b1 = 0x1;
      b2 = 0xFFDDDDE;
      b3 = 0xFFFFFFE;
    }
    if(lane_idx % 4 == 3){
      b0 = 0xFFFFFFE;
      b1 = 0x10000;
      b2 = 1;
      b3 = 0xFFDDDDE;
    }


    launch_k_iterations([&](int k_iter, auto type) {
      constexpr bool kHasDivisibleStages = std::is_same_v<decltype(type), DivisibleK>;
      constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        auto load_qf0 = [&](auto m, auto k) {
            auto qf0_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf0[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf0_u32_ptr, offset / 4);
          };
        
        auto load_qf2 = [&](auto m, auto k) {
            auto qf2_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf2[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf2_u32_ptr, offset / 4);
          };

          uint32_t a00, a01, a10, a11;
          {
            int m = (warp_idx * 16) + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qf0(m + 0, k + 0);
            a01 = load_qf0(m + 8, k + 0);
            a10 = load_qf0(m + 0, k + 16);
            a11 = load_qf0(m + 8, k + 16);
          }

          uint32_t b00, b01, b10, b11;
          {
            int m = (warp_idx * 16) + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qf2(m + 0, k + 0);
            b01 = load_qf2(m + 8, k + 0);
            b10 = load_qf2(m + 0, k + 16);
            b11 = load_qf2(m + 8, k + 16);
          }

#pragma unroll
        for(size_t i=0; i < 4; i++){

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          hval_0[i] += r;
          
          int m = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          // int k = i * 2 + ((lane_idx % 4) >> 1);
          int k = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
          smem_d1[m * 8 + k] = r;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        auto load_qf1 = [&](auto m, auto k) {
            auto qf1_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf1[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf1_u32_ptr, offset / 4);
          };
        
        auto load_qf3 = [&](auto m, auto k) {
            auto qf3_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf3[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf3_u32_ptr, offset / 4);
          };

          {
            int m = (warp_idx * 16) + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qf1(m + 0, k + 0);
            a01 = load_qf1(m + 8, k + 0);
            a10 = load_qf1(m + 0, k + 16);
            a11 = load_qf1(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qf3(m + 0, k + 0);
            b01 = load_qf3(m + 8, k + 0);
            b10 = load_qf3(m + 0, k + 16);
            b11 = load_qf3(m + 8, k + 16);
          }

#pragma unroll
        for(size_t i=0; i < 4; i++){

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          hval_1[i] += r;
          
          int m = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          // int k = i * 2 + ((lane_idx % 4) >> 1);
          int k = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
          smem_d2[m * 8 + k] = r;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        cute::tma_store_fence();
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        if (threadIdx.x == 0){
            int global_stage = k_iter * Config::kNumStages + s;
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d1, 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d2, 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
            cute::tma_store_arrive();
            cute::tma_store_wait<0>();
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        empty_barrier_arrive(s);
      }
    });

    for(size_t i=0; i < 4; i++){
        uint32_t h0 = Utils::mod(hval_0[i]);
        uint32_t h1 = Utils::mod(hval_1[i]);

        int m = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
        int k = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
        smem_d1[m * 8 + k] = h0;
        smem_d2[m * 8 + k] = h1;
    }
    __syncthreads();

    for(size_t stride = blockDim.x / 4; stride > 0; stride /= 2){
        if(threadIdx.x < stride){
            ((BabyBear8*)smem_d1)[threadIdx.x] = ((BabyBear8*)smem_d1)[threadIdx.x] + ((BabyBear8*)smem_d1)[threadIdx.x + stride];
            ((BabyBear8*)smem_d2)[threadIdx.x] = ((BabyBear8*)smem_d2)[threadIdx.x + blockDim.x] + ((BabyBear8*)smem_d2)[threadIdx.x + blockDim.x];
        }
        __syncthreads();
    }

    if(threadIdx.x < 8) atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 16]), static_cast<unsigned long long>(smem_d1[threadIdx.x]));
    if(threadIdx.x >= 9 && threadIdx.x < 16) atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 16]), static_cast<unsigned long long>(smem_d2[threadIdx.x - 8]));
  }
}


template<uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d1_tensor(BabyBear8* f_data_gpu, BabyBear8* d_data_gpu, BabyBear8 h[][2], BabyBear8 h_pre[][2]) {
    if (LOG_Scale <= 8) return;

    constexpr uint32_t Fsize = sizeof(BabyBear8);
    constexpr uint32_t Scale = 1 << LOG_Scale;
    constexpr uint32_t QuarScale = Scale / 4;
    constexpr uint32_t Blocks = 1024;

    using Config = SumCheck_D1_Config<Fsize, QuarScale, Blocks / Batches, Batches, 2>;

    BabyBear8 r[Batches];
    BabyBear8 ir[Batches];
    // for(size_t i = 0; i < Batches; i++){
    //     r[i] = secure_hash_ptr(h_pre[i], 2);
    //     ir[i] = Utils::from_poly_coeffs(1) - r[i];
    // }

    // extend r data
    uint8_t r_data[Batches][2 * Fsize * Fsize];
    uint8_t ir_data[Batches][2 * Fsize * Fsize];
    // for(size_t i=0; i < Batches; i++) {
    //     Utils::extend(r[i], r_data[i]);
    //     Utils::extend(ir[i], ir_data[i]);
    // }

    // copy r to gpu
    uint8_t* r_data_gpu;
    uint8_t* ir_data_gpu;
    CUDA_CALL(cudaMalloc(&r_data_gpu, 2 * Fsize * Fsize * Batches));
    CUDA_CALL(cudaMalloc(&ir_data_gpu, 2 * Fsize * Fsize * Batches));
    CUDA_CALL(cudaMemcpy(r_data_gpu, r_data, 2 * Fsize * Fsize * Batches , cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(ir_data_gpu, ir_data, 2 * Fsize * Fsize * Batches, cudaMemcpyHostToDevice));

  // tensor map
  auto tma_r_desc = make_2d_tma_desc( (uint8_t*) r_data_gpu, Layout::RowMajor, 
        Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_ir_desc = make_2d_tma_desc( (uint8_t*) ir_data_gpu, Layout::RowMajor, 
        Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_f_desc = make_2d_tma_desc( (uint8_t*) f_data_gpu, Layout::RowMajor,
       Config::SHAPE_M * 4 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_d_desc = make_2d_tma_desc( (uint8_t*) d_data_gpu, Layout::RowMajor,
      Config::SHAPE_M * 2 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = sumcheck_d1_tensor_kernel<Config>;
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

  uint64_t* h_data_gpu;
  CUDA_CALL(cudaMalloc((void**)&h_data_gpu, sizeof(uint64_t) * 16 * Batches));
  
  CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_r_desc, tma_ir_desc, tma_f_desc, tma_d_desc, h_data_gpu));
  CUDA_CALL(cudaDeviceSynchronize());

    uint64_t h_data_host[Batches][16];
    CUDA_CALL(cudaMemcpy(h_data_host, h_data_gpu, sizeof(uint64_t) * 16 * Batches, cudaMemcpyDeviceToHost));
    uint32_t h_data[Batches][16];
    for(size_t b=0; b < Batches; b++)
      for(size_t i=0; i<16; i++) h_data[b][i] = Utils::mod(h_data_host[b][i]);

    for(size_t b=0; b < Batches; b++) {
      h[b][0] = ((BabyBear8*) h_data[b])[0];
      h[b][1] = ((BabyBear8*) h_data[b])[1];
    }

}

__global__ void sumcheck_d1_gpu_kernel(BabyBear8* f_data, uint64_t* h_data, BabyBear8* r_data, uint32_t QuarScale) {
    uint32_t batch_idx = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear8* f_data_batch = f_data + batch_idx * QuarScale * 4;
    BabyBear8 r = r_data[batch_idx];

    extern __shared__ BabyBear8 local_sum[];
    BabyBear8 h[2] = {Utils::from_poly_coeffs((uint32_t)0), Utils::from_poly_coeffs((uint32_t)0)};

    for(size_t i = tid_in_batch; i < QuarScale; i += tnum_in_batch){
        BabyBear8 hf0 = f_data_batch[i];
        BabyBear8 hf1 = f_data_batch[i + QuarScale];
        BabyBear8 f0 = r * (hf1 - hf0) + hf0;
        f_data_batch[i] = f0;

        BabyBear8 hf2 = f_data_batch[i + QuarScale * 2];
        BabyBear8 hf3 = f_data_batch[i + QuarScale * 3];
        BabyBear8 f1 = r * (hf3 - hf2) + hf2;
        f_data_batch[i + QuarScale] = f1;
        h[0] = h[0] + f0;
        h[1] = h[1] + f1;
    }
    local_sum[threadIdx.x] = h[0];
    local_sum[threadIdx.x + blockDim.x] = h[1];
    __syncthreads();

    for(size_t stride = blockDim.x / 2; stride > 0; stride /= 2){
        if(threadIdx.x < stride){
            local_sum[threadIdx.x] = local_sum[threadIdx.x] + local_sum[threadIdx.x + stride];
            local_sum[threadIdx.x + blockDim.x] = local_sum[threadIdx.x + blockDim.x] + local_sum[threadIdx.x + blockDim.x + stride];
        }
        __syncthreads();
    }

    uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(local_sum);
    uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(local_sum + blockDim.x);

    if(threadIdx.x < 8){
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 16]), static_cast<unsigned long long>(smem_d1[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 16 + 8]), static_cast<unsigned long long>(smem_d2[threadIdx.x]));
    }
}


template<uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d1_gpu(BabyBear8* f_data_gpu, BabyBear8 h[][2], BabyBear8 h_pre[][2]) {
    if (LOG_Scale <= 1) return;

    uint32_t Scale = 1 << LOG_Scale;
    uint32_t QuarScale = Scale / 4;
    uint32_t Threads = QuarScale > 128 ? 128 : QuarScale;
    uint32_t Blocks= 1024;
    uint32_t Blocks_pre_Batch = Blocks / Batches;

    dim3 grid_dim(Blocks_pre_Batch, Batches);
    dim3 block_dim(Threads);

    uint64_t* h_data_gpu;
    CUDA_CALL(cudaMalloc((void**)&h_data_gpu, sizeof(uint64_t) * 16 * Batches));
    
    BabyBear8* r = new BabyBear8[Batches];
    // for(size_t i = 0; i < Batches; i++){
    //     r[i] = secure_hash_ptr(h_pre[i], 2);
    // }

    BabyBear8* r_gpu;
    CUDA_CALL(cudaMalloc((void**)&r_gpu, sizeof(BabyBear8) * Batches));
    CUDA_CALL(cudaMemcpy(r_gpu, r, sizeof(BabyBear8) * Batches, cudaMemcpyHostToDevice));

    sumcheck_d1_gpu_kernel<<<grid_dim, block_dim, sizeof(BabyBear8) * Threads * 2>>>(f_data_gpu, h_data_gpu, r_gpu, QuarScale);
    CUDA_CALL(cudaDeviceSynchronize());

    uint64_t h_data_host[Batches][16];
    CUDA_CALL(cudaMemcpy(h_data_host, h_data_gpu, sizeof(uint64_t) * 16 * Batches, cudaMemcpyDeviceToHost));
    uint32_t h_data[Batches][16];
    for(size_t b=0; b < Batches; b++)
      for(size_t i=0; i<16; i++) h_data[b][i] = Utils::mod(h_data_host[b][i]);

    for(size_t b=0; b < Batches; b++) {
      h[b][0] = ((BabyBear8*) h_data[b])[0];
      h[b][1] = ((BabyBear8*) h_data[b])[1];
    }
}

template <uint32_t Fsize, uint32_t Scale, uint32_t Blocks_pre_Batch, uint32_t Batches,  uint32_t stages>
struct SumCheck_D2_Config {
  static constexpr uint32_t SHAPE_M = Scale;
  static constexpr uint32_t SHAPE_N = 2 * Fsize;
  static constexpr uint32_t SHAPE_K = Fsize; 

  static constexpr uint32_t BLOCK_M = 64;
  static constexpr uint32_t BLOCK_N = 2 * Fsize;
  static constexpr uint32_t BLOCK_K = Fsize;

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = 16;
  static constexpr uint32_t MMA_K = 32;
  
  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = 1;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_M;
  static constexpr uint32_t kNumIterations = ceil_div(SHAPE_M / Blocks_pre_Batch, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum = MMA_M * MMA_N / 128;
  static constexpr uint32_t kNumVal = 4 * BLOCK_K * BLOCK_K / 256;


static constexpr uint32_t SMEM_QF_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_QG_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);

static constexpr uint32_t SMEM_R_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_IR_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

static constexpr uint32_t SMEM_QF_SIZE = kNumStages * SMEM_QF_SIZE_PER_STAGE;
static constexpr uint32_t SMEM_QG_SIZE = kNumStages * SMEM_QG_SIZE_PER_STAGE;

static constexpr uint32_t SMEM_F_SIZE = 4 * SMEM_QF_SIZE;
static constexpr uint32_t SMEM_G_SIZE = 4 * SMEM_QG_SIZE;
static constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

static constexpr uint32_t SMEM_SIZE = SMEM_F_SIZE + SMEM_G_SIZE + SMEM_R_SIZE + SMEM_IR_SIZE + SMEM_BARRIER_SIZE;

static constexpr uint32_t GRID_DIM_X = Blocks_pre_Batch;
static constexpr uint32_t GRID_DIM_Y = Batches;

static constexpr uint32_t kNumTMAThreads = 32;
static constexpr uint32_t kNumComputeThreads = 256;
static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;
};



template <typename Config>
__global__ void sumcheck_d2_tensor_kernel(const __grid_constant__ CUtensorMap tensor_map_r,
                      const __grid_constant__ CUtensorMap tensor_map_ir,
                       const __grid_constant__ CUtensorMap tensor_map_f,
                       const __grid_constant__ CUtensorMap tensor_map_g,
                        const __grid_constant__ CUtensorMap tensor_map_df,
                        const __grid_constant__ CUtensorMap tensor_map_dg,
                        uint64_t* h_data) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_ir));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_df));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_dg));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  uint8_t* smem_r = reinterpret_cast<uint8_t*>(smem_buffer);
  uint8_t* smem_ir = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE);
  uint8_t* smem_qf0[Config::kNumStages];
  uint8_t* smem_qf1[Config::kNumStages];
  uint8_t* smem_qf2[Config::kNumStages];
  uint8_t* smem_qf3[Config::kNumStages];

  uint8_t* smem_qg0[Config::kNumStages];
  uint8_t* smem_qg1[Config::kNumStages];
  uint8_t* smem_qg2[Config::kNumStages];
  uint8_t* smem_qg3[Config::kNumStages];

  // overlap with smem qf qg
  uint32_t* smem_d = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE);
  uint64_t* smem_dh = reinterpret_cast<uint64_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE);

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_qf0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 2 * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 3 * Config::SMEM_QF_SIZE_PER_STAGE);

    smem_qg0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qg2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 2 * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qg3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 3 * Config::SMEM_QF_SIZE_PER_STAGE);
  }

  // Fill barriers
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE);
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
    for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter)
        func(k_iter, DivisibleK{});
  };

  // Block scheduler
  uint32_t k_grid_idx = blockIdx.x;
  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      launch_k_iterations([&](int k_iter, auto type) {
        constexpr bool kHasDivisibleStages = std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);

          auto& full_barrier = *full_barriers[s];
          int global_stage = k_iter * Config::kNumStages + s;
          int tx_size = 0;

          if(global_stage == 0){
            tma_copy(&tensor_map_r, reinterpret_cast<uint64_t*>(&full_barrier), smem_r, 0, batch_idx * Config::SHAPE_N);
            tma_copy(&tensor_map_ir, reinterpret_cast<uint64_t*>(&full_barrier), smem_ir, 0, batch_idx * Config::SHAPE_N);
            tx_size += Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE;
          }

          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);

          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + batch_idx * 2 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + batch_idx * 2 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
          tx_size += 4 * Config::SMEM_QF_SIZE_PER_STAGE + 4 * Config::SMEM_QG_SIZE_PER_STAGE;

          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  }
  else {

    uint32_t accum[Config::kNumAccum] = {};
    uint32_t fg_val[Config::kNumVal] = {};

    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    uint32_t b0, b1, b2, b3;
    if(lane_idx % 4 == 0){
      b0 = 0xFFDDDDE;
      b1 = 0xFFFFFFE;
      b2 = 0x10000;
      b3 = 0x1;
    }
    if(lane_idx % 4 == 1){
      b0 = 0x1;
      b1 = 0xFFDDDDE;
      b2 = 0xFFFFFFE;
      b3 = 0x10000;
    }
    if(lane_idx % 4 == 2){
      b0 = 0x10000;
      b1 = 0x1;
      b2 = 0xFFDDDDE;
      b3 = 0xFFFFFFE;
    }
    if(lane_idx % 4 == 3){
      b0 = 0xFFFFFFE;
      b1 = 0x10000;
      b2 = 1;
      b3 = 0xFFDDDDE;
    }


    launch_k_iterations([&](int k_iter, auto type) {
      constexpr bool kHasDivisibleStages = std::is_same_v<decltype(type), DivisibleK>;
      constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        // f0
        auto load_qf0 = [&](auto m, auto k) {
            auto qf0_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf0[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf0_u32_ptr, offset / 4);
          };
        
        auto load_qf2 = [&](auto m, auto k) {
            auto qf2_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf2[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf2_u32_ptr, offset / 4);
          };

          uint32_t a00, a01, a10, a11;
          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qf0(m + 0, k + 0);
            a01 = load_qf0(m + 8, k + 0);
            a10 = load_qf0(m + 0, k + 16);
            a11 = load_qf0(m + 8, k + 16);
          }

          uint32_t b00, b01, b10, b11;
          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qf2(m + 0, k + 0);
            b01 = load_qf2(m + 8, k + 0);
            b10 = load_qf2(m + 0, k + 16);
            b11 = load_qf2(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for(size_t i=0; i < 2; i++){

          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          
          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qf0[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;

          smem_qf2[s][(k * 4 + 0)* 64 + m] = r0;
          smem_qf2[s][(k * 4 + 1)* 64 + m] = r1;
          smem_qf2[s][(k * 4 + 2)* 64 + m] = r2;
          smem_qf2[s][(k * 4 + 3)* 64 + m] = r3;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // f1 
        auto load_qf1 = [&](auto m, auto k) {
            auto qf1_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf1[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf1_u32_ptr, offset / 4);
          };

        auto load_qf3 = [&](auto m, auto k) {
            auto qf3_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf3[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf3_u32_ptr, offset / 4);
          };

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qf1(m + 0, k + 0);
            a01 = load_qf1(m + 8, k + 0);
            a10 = load_qf1(m + 0, k + 16);
            a11 = load_qf1(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qf3(m + 0, k + 0);
            b01 = load_qf3(m + 8, k + 0);
            b10 = load_qf3(m + 0, k + 16);
            b11 = load_qf3(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();


#pragma unroll
        for(size_t i=0; i < 2; i++){

          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          
          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qf1[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;

          smem_qf3[s][(k * 4 + 0)* 64 + m] = r0;
          smem_qf3[s][(k * 4 + 1)* 64 + m] = r1;
          smem_qf3[s][(k * 4 + 2)* 64 + m] = r2;
          smem_qf3[s][(k * 4 + 3)* 64 + m] = r3;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // g0
        auto load_qg0 = [&](auto m, auto k) {
            auto qg0_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg0[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg0_u32_ptr, offset / 4);
          };
        
        auto load_qg2 = [&](auto m, auto k) {
            auto qg2_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg2[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg2_u32_ptr, offset / 4);
          };
          
        {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qg0(m + 0, k + 0);
            a01 = load_qg0(m + 8, k + 0);
            a10 = load_qg0(m + 0, k + 16);
            a11 = load_qg0(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qg2(m + 0, k + 0);
            b01 = load_qg2(m + 8, k + 0);
            b10 = load_qg2(m + 0, k + 16);
            b11 = load_qg2(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for(size_t i=0; i < 2; i++){

          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          
          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qg0[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;

          smem_qg2[s][(k * 4 + 0)* 64 + m] = r0;
          smem_qg2[s][(k * 4 + 1)* 64 + m] = r1;
          smem_qg2[s][(k * 4 + 2)* 64 + m] = r2;
          smem_qg2[s][(k * 4 + 3)* 64 + m] = r3;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // g1
        auto load_qg1 = [&](auto m, auto k) {
            auto qg1_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg1[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg1_u32_ptr, offset / 4);
          };

        auto load_qg3 = [&](auto m, auto k) {
            auto qg3_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg3[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg3_u32_ptr, offset / 4);
          };

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qg1(m + 0, k + 0);
            a01 = load_qg1(m + 8, k + 0);
            a10 = load_qg1(m + 0, k + 16);
            a11 = load_qg1(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qg3(m + 0, k + 0);
            b01 = load_qg3(m + 8, k + 0);
            b10 = load_qg3(m + 0, k + 16);
            b11 = load_qg3(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for(size_t i=0; i < 2; i++){
          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qg1[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;

          smem_qg3[s][(k * 4 + 0)* 64 + m] = r0;
          smem_qg3[s][(k * 4 + 1)* 64 + m] = r1;
          smem_qg3[s][(k * 4 + 2)* 64 + m] = r2;
          smem_qg3[s][(k * 4 + 3)* 64 + m] = r3;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        cute::tma_store_fence();
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        if (threadIdx.x == 0){
            int global_stage = k_iter * Config::kNumStages + s;
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_df, smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_df, smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_dg, smem_qg0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_dg, smem_qg1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
            cute::tma_store_arrive();
            cute::tma_store_wait<0>();
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();
      
        #pragma unroll
          for (int i = 0; i < Config::kNumVal; i++) {
            warpgroup_fence_operand(fg_val[i]);
          }
          warpgroup_arrive();

          if ((warp_idx >> 2) == 0){
#pragma unroll
            for (int iter_k = 0; iter_k < Config::BLOCK_M / 32; iter_k++) {
              auto desc_g = make_smem_desc(smem_qg2[s] + iter_k * 32, 1, 0, 512);
              auto desc_f = make_smem_desc(smem_qf2[s] + iter_k * 32, 1, 0, 512);
              MMA_64x32x32_S32U8U8_SS_TN::fma(
                desc_g,
                desc_f,
                fg_val[0], fg_val[1], fg_val[2], fg_val[3], fg_val[4], fg_val[5], fg_val[6], fg_val[7],
                fg_val[8], fg_val[9], fg_val[10], fg_val[11], fg_val[12], fg_val[13], fg_val[14], fg_val[15]
              );
            }
          }
          else{
#pragma unroll
            for (int iter_k = 0; iter_k < Config::BLOCK_M / 32; iter_k++) {
              auto desc_g = make_smem_desc(smem_qg2[s] + iter_k * 32, 1, 0, 512);
              auto desc_f = make_smem_desc(smem_qf2[s] + iter_k * 32, 1, 0, 512);
              MMA_64x32x32_S32U8U8_SS_TN::fma(
                desc_g,
                desc_f,
                fg_val[0], fg_val[1], fg_val[2], fg_val[3], fg_val[4], fg_val[5], fg_val[6], fg_val[7],
                fg_val[8], fg_val[9], fg_val[10], fg_val[11], fg_val[12], fg_val[13], fg_val[14], fg_val[15]
              );
            }
          }
          warpgroup_commit_batch();

#pragma unroll
          for (int i = 0; i < Config::kNumVal; i++) {
            warpgroup_fence_operand(fg_val[i]);
          }
          warpgroup_wait<0>();

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        empty_barrier_arrive(s);
      }
    });

    // reduce and store
    uint32_t m = (warp_idx >> 1) * 16 + (lane_idx >> 2);
    uint32_t n = (warp_idx % 2) * 32 + (lane_idx % 4) * 8;

    smem_d[m * 64 + n] = fg_val[0]; smem_d[m * 64 + n + 1] = fg_val[1];
    smem_d[(m+8) * 64 + n] = fg_val[2];smem_d[(m+8) * 64 + n + 1] = fg_val[3];
    smem_d[m * 64 + n + 8] = fg_val[4]; smem_d[m * 64 + n + 9] = fg_val[5];
    smem_d[(m+8) * 64 + n + 8] = fg_val[6];smem_d[(m+8) * 64 + n + 9] = fg_val[7];

    smem_d[m * 64 + n + 16] = fg_val[8]; smem_d[m * 64 + n + 17] = fg_val[9];
    smem_d[(m+8) * 64 + n + 16] = fg_val[10];smem_d[(m+8) * 64 + n + 17] = fg_val[11];
    smem_d[m * 64 + n + 24] = fg_val[12]; smem_d[m * 64 + n + 25] = fg_val[13];
    smem_d[(m+8) * 64 + n + 24] = fg_val[14];smem_d[(m+8) * 64 + n + 25] = fg_val[15];

    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    m = threadIdx.x / 16 * 4;
    n = (threadIdx.x % 16) * 4;

    uint32_t m_val[7] = {};
    m_val[0] = smem_d[m * 64 + n];
    m_val[1] = smem_d[m * 64 + n + 1] + smem_d[(m + 1) * 64 + n];
    m_val[2] = smem_d[m * 64 + n + 2] + smem_d[(m + 2) * 64 + n] + smem_d[(m + 1) * 64 + n + 1];
    m_val[3] = smem_d[m * 64 + n + 3] + smem_d[(m + 3) * 64 + n] + smem_d[(m + 2) * 64 + n + 1] + smem_d[(m + 1) * 64 + n + 2];
    m_val[4] = smem_d[(m + 1) * 64 + n + 3] + smem_d[(m + 2) * 64 + n + 2] + smem_d[(m + 3) * 64 + n + 1];
    m_val[5] = smem_d[(m + 2) * 64 + n + 3] + smem_d[(m + 3) * 64 + n + 2];
    m_val[6] = smem_d[(m + 3) * 64 + n + 3];

    uint64_t val = (uint64_t)m_val[0] * 1 + (uint64_t)m_val[1] * 0x100 + (uint64_t)m_val[2] * 0x10000 + (uint64_t)m_val[3] * 0x1000000
                  + (uint64_t)m_val[4] * 0xFFFFFFE + (uint64_t)m_val[5] * 0xFFFFDDE + (uint64_t)m_val[6] * 0xFFDDDDE;
    uint32_t r = Utils::mod(val);
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    m = threadIdx.x / 16;
    n = threadIdx.x % 16;
    size_t idx;
    if((m >> 3) == 0 && (n >> 3) == 0) idx = 0;
    if((m >> 3) == 0 && (n >> 3) == 1) idx = 1;
    if((m >> 3) == 1 && (n >> 3) == 0) idx = 2;
    if((m >> 3) == 1 && (n >> 3) == 1) idx = 3;
    uint32_t h_idx[8] = {0, 4, 2, 6, 1, 5, 3, 7};

    if(h_idx[m % 8] + h_idx[n % 8] >= 8) atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[idx * 8 + h_idx[m % 8] + h_idx[n % 8]]), static_cast<unsigned long long>(r) * 11);
    else atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[idx * 8 + h_idx[m % 8] + h_idx[n % 8]]), static_cast<unsigned long long>(r));
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();


    if(threadIdx.x < 8){
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32]), static_cast<unsigned long long>(smem_dh[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32 + 8]), static_cast<unsigned long long>(smem_dh[8 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32 + 16]), static_cast<unsigned long long>(smem_dh[16 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32 + 26]), static_cast<unsigned long long>(smem_dh[24 + threadIdx.x]));
    }
  }
}



template<uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d2_tensor(BabyBear8* f_data_gpu, BabyBear8* g_data_gpu, BabyBear8* df_data_gpu, BabyBear8* dg_data_gpu, BabyBear8 h[][3], BabyBear8 h_pre[][3]) {
    if (LOG_Scale <= 8) return;

    constexpr uint32_t Fsize = sizeof(BabyBear8);
    constexpr uint32_t Scale = 1 << LOG_Scale;
    constexpr uint32_t QuarScale = Scale / 4;
    constexpr uint32_t Blocks = 2048 * 2;

    using Config = SumCheck_D2_Config<Fsize, QuarScale, Blocks / Batches, Batches, 2>;

    BabyBear8 r[Batches];
    BabyBear8 ir[Batches];
    // for(size_t i = 0; i < Batches; i++){
    //     r[i] = secure_hash_ptr(h_pre[i], 3);
    //     ir[i] = Utils::from_poly_coeffs(1) - r[i];
    // }

    // extend r data
    uint8_t r_data[Batches][2 * Fsize * Fsize];
    uint8_t ir_data[Batches][2 * Fsize * Fsize];
    // for(size_t i=0; i < Batches; i++) {
    //     Utils::extend(r[i], r_data[i]);
    //     Utils::extend(ir[i], ir_data[i]);
    // }

    // copy r to gpu
    uint8_t* r_data_gpu;
    uint8_t* ir_data_gpu;
    CUDA_CALL(cudaMalloc(&r_data_gpu, 2 * Fsize * Fsize * Batches));
    CUDA_CALL(cudaMalloc(&ir_data_gpu, 2 * Fsize * Fsize * Batches));
    CUDA_CALL(cudaMemcpy(r_data_gpu, r_data, 2 * Fsize * Fsize * Batches , cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(ir_data_gpu, ir_data, 2 * Fsize * Fsize * Batches, cudaMemcpyHostToDevice));

    // tensor map
    auto tma_r_desc = make_2d_tma_desc( (uint8_t*) r_data_gpu, Layout::RowMajor, 
          Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);   
    auto tma_ir_desc = make_2d_tma_desc( (uint8_t*) ir_data_gpu, Layout::RowMajor, 
          Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);
    auto tma_f_desc = make_2d_tma_desc( (uint8_t*) f_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 4 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    
    auto tma_g_desc = make_2d_tma_desc( (uint8_t*) g_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 4 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    
    auto tma_df_desc = make_2d_tma_desc( (uint8_t*) df_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 2 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    
    auto tma_dg_desc = make_2d_tma_desc( (uint8_t*) dg_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 2 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K, 
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    

    dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
    dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);
    auto kernel = sumcheck_d2_tensor_kernel<Config>;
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
    
    uint64_t* h_data_gpu;
    CUDA_CALL(cudaMalloc((void**)&h_data_gpu, sizeof(uint64_t) * 32 * Batches));
    CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_r_desc, tma_ir_desc, tma_f_desc, tma_g_desc, tma_df_desc, tma_dg_desc, h_data_gpu));
    CUDA_CALL(cudaDeviceSynchronize());

    uint64_t h_data_host[Batches][32];
    CUDA_CALL(cudaMemcpy(h_data_host, h_data_gpu, sizeof(uint64_t) * 32 * Batches, cudaMemcpyDeviceToHost));
    uint32_t h_data[Batches][32];
    for(size_t b=0; b < Batches; b++)
      for(size_t i=0; i<32; i++) h_data[b][i] = Utils::mod(h_data_host[b][i]);
    for(size_t b=0; b < Batches; b++) {
      h[b][0] = ((BabyBear8*) h_data[b])[0];
      h[b][1] = ((BabyBear8*) h_data[b])[3];
      h[b][2] = ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0]
              - ((BabyBear8*) h_data[b])[1] -  ((BabyBear8*) h_data[b])[1]
              - ((BabyBear8*) h_data[b])[2] - ((BabyBear8*) h_data[b])[2]
              + ((BabyBear8*) h_data[b])[3];
    }
}


__global__ void sumcheck_d2_gpu_kernel(BabyBear8* f_data, BabyBear8* g_data, uint64_t* h_data, BabyBear8* r_data, uint32_t QuarScale) {
    uint32_t batch_idx = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear8* f_data_batch = f_data + batch_idx * QuarScale * 4;
    BabyBear8* g_data_batch = g_data + batch_idx * QuarScale * 4;
    BabyBear8 r = r_data[batch_idx];

    extern __shared__ BabyBear8 local_sum[];
    BabyBear8 h[3] = {Utils::from_poly_coeffs((uint32_t)0), Utils::from_poly_coeffs((uint32_t)0), Utils::from_poly_coeffs((uint32_t)0)};

    for(size_t i = tid_in_batch; i < QuarScale; i += tnum_in_batch){
        BabyBear8 hf0 = f_data_batch[i];
        BabyBear8 hf1 = f_data_batch[i + QuarScale * 2];
        BabyBear8 f0 = r * (hf1 - hf0) + hf0;
        f_data_batch[i] = f0;

        BabyBear8 hf2 = f_data_batch[i + QuarScale];
        BabyBear8 hf3 = f_data_batch[i + QuarScale * 3];
        BabyBear8 f1 = r * (hf3 - hf2) + hf2;
        f_data_batch[i + QuarScale] = f1;

        BabyBear8 hg0 = g_data_batch[i];
        BabyBear8 hg1 = g_data_batch[i + QuarScale * 2];
        BabyBear8 g0 = r * (hg1 - hg0) + hg0;
        g_data_batch[i] = g0;

        BabyBear8 hg2 = g_data_batch[i + QuarScale];
        BabyBear8 hg3 = g_data_batch[i + QuarScale * 3];
        BabyBear8 g1 = r * (hg3 - hg2) + hg2;
        g_data_batch[i + QuarScale] = g1;

        BabyBear8 f2 = f0 + f0 - f1;
        BabyBear8 g2 = g0 + g0 - g1;
        h[0] = h[0] + f0 * g0;
        h[1] = h[1] + f1 * g1;
        h[2] = h[2] + f2 * g2;  
    }
    local_sum[threadIdx.x] = h[0];
    local_sum[threadIdx.x + blockDim.x] = h[1];   
    local_sum[threadIdx.x + 2 * blockDim.x] = h[2];
    __syncthreads();

    for(size_t stride = blockDim.x / 2; stride > 0; stride /= 2){
        if(threadIdx.x < stride){
            local_sum[threadIdx.x] = local_sum[threadIdx.x] + local_sum[threadIdx.x + stride];
            local_sum[threadIdx.x + blockDim.x] = local_sum[threadIdx.x + blockDim.x] + local_sum[threadIdx.x + blockDim.x + stride];
            local_sum[threadIdx.x + 2 * blockDim.x] = local_sum[threadIdx.x + 2 * blockDim.x] + local_sum[threadIdx.x + 2 * blockDim.x + stride];
        }
        __syncthreads();
    }

    uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(local_sum);
    uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(local_sum + blockDim.x);
    uint32_t* smem_d3 = reinterpret_cast<uint32_t*>(local_sum + 2 * blockDim.x);

    if(threadIdx.x < 8){
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 24]), static_cast<unsigned long long>(smem_d1[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 24 + 8]), static_cast<unsigned long long>(smem_d2[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 24 + 16]), static_cast<unsigned long long>(smem_d3[threadIdx.x]));
    }
}

template<uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d2_gpu(BabyBear8* f_data_gpu, BabyBear8* g_data_gpu, BabyBear8 h[][3], BabyBear8 h_pre[][3]) {
    if (LOG_Scale <= 1) return;

    uint32_t Scale = 1 << LOG_Scale;
    uint32_t QuarScale = Scale / 4;
    uint32_t Threads = QuarScale > 128 ? 128 : QuarScale;
    uint32_t Blocks= 1024;
    uint32_t Blocks_pre_Batch = Blocks / Batches; 

    dim3 grid_dim(Blocks_pre_Batch, Batches);
    dim3 block_dim(Threads);

    uint64_t* h_data_gpu;
    CUDA_CALL(cudaMalloc((void**)&h_data_gpu, sizeof(uint64_t) * 24 * Batches));  
    BabyBear8* r = new BabyBear8[Batches];
    // for(size_t i = 0; i < Batch; i++){
    //     r[i] = secure_hash_ptr(h_pre[i], 3);
    // }  

    BabyBear8* r_gpu;
    CUDA_CALL(cudaMalloc((void**)&r_gpu, sizeof(BabyBear8) * Batches));
    CUDA_CALL(cudaMemcpy(r_gpu, r, sizeof(BabyBear8) * Batches, cudaMemcpyHostToDevice));

    sumcheck_d2_gpu_kernel<<<grid_dim, block_dim, sizeof(BabyBear8) * Threads * 3>>>(f_data_gpu, g_data_gpu, h_data_gpu, r_gpu, QuarScale);
    CUDA_CALL(cudaDeviceSynchronize());

    uint64_t h_data_host[Batches][24];
    CUDA_CALL(cudaMemcpy(h_data_host, h_data_gpu, sizeof(uint64_t) * 24 * Batches, cudaMemcpyDeviceToHost));
    uint32_t h_data[Batches][24];
    for(size_t b=0; b < Batches; b++)
      for(size_t i=0; i<24; i++) h_data[b][i] = Utils::mod(h_data_host[b][i]);  

    for(size_t b=0; b < Batches; b++) {
      h[b][0] = ((BabyBear8*) h_data[b])[0];
      h[b][1] = ((BabyBear8*) h_data[b])[1];
      h[b][2] = ((BabyBear8*) h_data[b])[2];  
    }
}


template <uint32_t Fsize, uint32_t Scale, uint32_t Blocks_pre_Batch, uint32_t Batches,  uint32_t stages>
struct SumCheck_D3_Config {
  static constexpr uint32_t SHAPE_M = Scale;
  static constexpr uint32_t SHAPE_N = 2 * Fsize;
  static constexpr uint32_t SHAPE_K = Fsize; 

  static constexpr uint32_t BLOCK_M = 64;
  static constexpr uint32_t BLOCK_N = 2 * Fsize;
  static constexpr uint32_t BLOCK_K = Fsize;

  static constexpr uint32_t MMA_M = 64;
  static constexpr uint32_t MMA_N = 16;
  static constexpr uint32_t MMA_K = 32;
  
  static constexpr uint32_t kNumStages = stages;
  static constexpr uint32_t kNumTMAMulticast = 1;

  static constexpr uint32_t kFullKOfAllStages = kNumStages * BLOCK_M;
  static constexpr uint32_t kNumIterations = ceil_div(SHAPE_M / Blocks_pre_Batch, kFullKOfAllStages);
  static constexpr uint32_t kNumAccum = MMA_M * MMA_N / 128;
  static constexpr uint32_t kNumVal = 8 * BLOCK_K * BLOCK_K / 256;


static constexpr uint32_t SMEM_QF_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_QG_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_QM_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);

static constexpr uint32_t SMEM_R_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_IR_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

static constexpr uint32_t SMEM_QF_SIZE = kNumStages * SMEM_QF_SIZE_PER_STAGE;
static constexpr uint32_t SMEM_QG_SIZE = kNumStages * SMEM_QG_SIZE_PER_STAGE;
static constexpr uint32_t SMEM_QM_SIZE = kNumStages * SMEM_QM_SIZE_PER_STAGE;

static constexpr uint32_t SMEM_F_SIZE = 4 * SMEM_QF_SIZE;
static constexpr uint32_t SMEM_G_SIZE = 4 * SMEM_QG_SIZE;
static constexpr uint32_t SMEM_M_SIZE = 4 * SMEM_QM_SIZE;

static constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

// v4 outer reduction scatter buffer (smem_d): 4 × 64 rows × 33 uint32 per row
// = 4 × 2112 uint32 = 33792 bytes.  Row stride is 33 (+1 padding) instead of
// 32 so that consecutive rows' bank assignments shift by 1, breaking the
// 8-way bank conflict of plain row-major (where stride 32 = 0 mod 32).
// Per fg region: 64 × 33 = 2112 uint32 (8448 bytes); 4 regions × 8448 = 33792.
// Plus 512B for smem_dh corner accumulators.  Placed after barriers, so it
// doesn't conflict with fg byte-trans (in qf2/qf3/qg2/qg3) read by the outer
// WGMMA.
static constexpr uint32_t SMEM_OUTER_D_SIZE  = 33792;
static constexpr uint32_t SMEM_OUTER_DH_SIZE = 512;
static constexpr uint32_t SMEM_OUTER_SIZE    = SMEM_OUTER_D_SIZE + SMEM_OUTER_DH_SIZE;

static constexpr uint32_t SMEM_SIZE = SMEM_F_SIZE + SMEM_G_SIZE + SMEM_M_SIZE + SMEM_R_SIZE + SMEM_IR_SIZE + SMEM_BARRIER_SIZE + SMEM_OUTER_SIZE;

static constexpr uint32_t GRID_DIM_X = Blocks_pre_Batch;
static constexpr uint32_t GRID_DIM_Y = Batches;

static constexpr uint32_t kNumTMAThreads = 32;
static constexpr uint32_t kNumComputeThreads = 256;
static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;
};





template <typename Config>
__global__ void sumcheck_d3_tensor_kernel(const __grid_constant__ CUtensorMap tensor_map_r,
                      const __grid_constant__ CUtensorMap tensor_map_ir,
                       const __grid_constant__ CUtensorMap tensor_map_f,
                       const __grid_constant__ CUtensorMap tensor_map_g,
                       const __grid_constant__ CUtensorMap tensor_map_m,
                        const __grid_constant__ CUtensorMap tensor_map_df,
                        const __grid_constant__ CUtensorMap tensor_map_dg,
                        const __grid_constant__ CUtensorMap tensor_map_dm,
                        uint64_t* h_data) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();
  const uint32_t batch_idx = blockIdx.y;

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_ir));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_f));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_g));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_m));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_df));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_dg));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_dm));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  uint8_t* smem_r = reinterpret_cast<uint8_t*>(smem_buffer);
  uint8_t* smem_ir = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE);
  uint8_t* smem_qf0[Config::kNumStages];
  uint8_t* smem_qf1[Config::kNumStages];
  uint8_t* smem_qf2[Config::kNumStages];
  uint8_t* smem_qf3[Config::kNumStages];

  uint8_t* smem_qg0[Config::kNumStages];
  uint8_t* smem_qg1[Config::kNumStages];
  uint8_t* smem_qg2[Config::kNumStages];
  uint8_t* smem_qg3[Config::kNumStages];

  uint8_t* smem_qm0[Config::kNumStages];
  uint8_t* smem_qm1[Config::kNumStages];
  uint8_t* smem_qm2[Config::kNumStages];
  uint8_t* smem_qm3[Config::kNumStages];

  // overlap with smem qf qg
  uint32_t* smem_d = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE);
  uint64_t* smem_dh = reinterpret_cast<uint64_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE);

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_qf0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 2 * Config::SMEM_QF_SIZE_PER_STAGE);
    smem_qf3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + 4 * i * Config::SMEM_QF_SIZE_PER_STAGE + 3 * Config::SMEM_QF_SIZE_PER_STAGE);

    smem_qg0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 2 * Config::SMEM_QG_SIZE_PER_STAGE);
    smem_qg3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + 4 * i * Config::SMEM_QG_SIZE_PER_STAGE + 3 * Config::SMEM_QG_SIZE_PER_STAGE);

    smem_qm0[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE);
    smem_qm1[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE + Config::SMEM_QM_SIZE_PER_STAGE);
    smem_qm2[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE + 2 * Config::SMEM_QM_SIZE_PER_STAGE);
    smem_qm3[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + 4 * i * Config::SMEM_QM_SIZE_PER_STAGE + 3 * Config::SMEM_QM_SIZE_PER_STAGE);
  }

  // Fill barriers
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_F_SIZE + Config::SMEM_G_SIZE + Config::SMEM_M_SIZE);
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
    for (int k_iter = 0; k_iter < Config::kNumIterations; ++k_iter)
        func(k_iter, DivisibleK{});
  };

  // Block scheduler
  uint32_t k_grid_idx = blockIdx.x;
  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warpgroup
    if (threadIdx.x == Config::kNumComputeThreads) {
      launch_k_iterations([&](int k_iter, auto type) {
        constexpr bool kHasDivisibleStages = std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          empty_barriers[s]->wait((k_iter + 1) & 1);

          auto& full_barrier = *full_barriers[s];
          int global_stage = k_iter * Config::kNumStages + s;
          int tx_size = 0;

          if(global_stage == 0){
            tma_copy(&tensor_map_r, reinterpret_cast<uint64_t*>(&full_barrier), smem_r, 0, batch_idx * Config::SHAPE_N);
            tma_copy(&tensor_map_ir, reinterpret_cast<uint64_t*>(&full_barrier), smem_ir, 0, batch_idx * Config::SHAPE_N);
            tx_size += Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE;
          }

          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);
          tma_copy(&tensor_map_f, reinterpret_cast<uint64_t*>(&full_barrier), smem_qf3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 3 * Config::SHAPE_M + batch_idx * 4 * Config::SHAPE_M);

          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + batch_idx * 2 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + batch_idx * 2 * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
          tma_copy(&tensor_map_g, reinterpret_cast<uint64_t*>(&full_barrier), smem_qg3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);

          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + batch_idx * 2 * Config::SHAPE_M);
          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + batch_idx * 2 * Config::SHAPE_M);
          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm2[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
          tma_copy(&tensor_map_m, reinterpret_cast<uint64_t*>(&full_barrier), smem_qm3[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);

          tx_size += 4 * Config::SMEM_QF_SIZE_PER_STAGE + 4 * Config::SMEM_QG_SIZE_PER_STAGE + 4 * Config::SMEM_QM_SIZE_PER_STAGE;;

          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  }
  else {

    uint32_t accum[Config::kNumAccum] = {};
    uint32_t fgm_val[Config::kNumVal] = {};

    auto empty_barrier_arrive = [&](int s) {
      if constexpr (Config::kNumTMAMulticast == 1) {
        lane_idx == 0 ? empty_barriers[s]->arrive() : void();
      } else {
        lane_idx < Config::kNumTMAMulticast
            ? empty_barriers[s]->arrive(lane_idx)
            : void();
      }
    };

    uint32_t b0, b1, b2, b3;
    if(lane_idx % 4 == 0){
      b0 = 0xFFDDDDE;
      b1 = 0xFFFFFFE;
      b2 = 0x10000;
      b3 = 0x1;
    }
    if(lane_idx % 4 == 1){
      b0 = 0x1;
      b1 = 0xFFDDDDE;
      b2 = 0xFFFFFFE;
      b3 = 0x10000;
    }
    if(lane_idx % 4 == 2){
      b0 = 0x10000;
      b1 = 0x1;
      b2 = 0xFFDDDDE;
      b3 = 0xFFFFFFE;
    }
    if(lane_idx % 4 == 3){
      b0 = 0xFFFFFFE;
      b1 = 0x10000;
      b2 = 1;
      b3 = 0xFFDDDDE;
    }

    launch_k_iterations([&](int k_iter, auto type) {
      constexpr bool kHasDivisibleStages = std::is_same_v<decltype(type), DivisibleK>;
      constexpr int kNumInnerStages = Config::kNumStages;

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        full_barriers[s]->wait(k_iter & 1);

        // f0
        auto load_qf0 = [&](auto m, auto k) {
            auto qf0_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf0[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf0_u32_ptr, offset / 4);
          };
        
        auto load_qf2 = [&](auto m, auto k) {
            auto qf2_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf2[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf2_u32_ptr, offset / 4);
          };

          uint32_t a00, a01, a10, a11;
          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qf0(m + 0, k + 0);
            a01 = load_qf0(m + 8, k + 0);
            a10 = load_qf0(m + 0, k + 16);
            a11 = load_qf0(m + 8, k + 16);
          }

          uint32_t b00, b01, b10, b11;
          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qf2(m + 0, k + 0);
            b01 = load_qf2(m + 8, k + 0);
            b10 = load_qf2(m + 0, k + 16);
            b11 = load_qf2(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for(size_t i=0; i < 2; i++){

          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          
          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qf0[s])[m * 8 + k] = r;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // f1 
        auto load_qf1 = [&](auto m, auto k) {
            auto qf1_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf1[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf1_u32_ptr, offset / 4);
          };

        auto load_qf3 = [&](auto m, auto k) {
            auto qf3_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qf3[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qf3_u32_ptr, offset / 4);
          };

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qf1(m + 0, k + 0);
            a01 = load_qf1(m + 8, k + 0);
            a10 = load_qf1(m + 0, k + 16);
            a11 = load_qf1(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qf3(m + 0, k + 0);
            b01 = load_qf3(m + 8, k + 0);
            b10 = load_qf3(m + 0, k + 16);
            b11 = load_qf3(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();


#pragma unroll
        for(size_t i=0; i < 2; i++){

          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          
          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qf1[s])[m * 8 + k] = r;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // g0
        auto load_qg0 = [&](auto m, auto k) {
            auto qg0_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg0[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg0_u32_ptr, offset / 4);
          };
        
        auto load_qg2 = [&](auto m, auto k) {
            auto qg2_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg2[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg2_u32_ptr, offset / 4);
          };
          
        {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qg0(m + 0, k + 0);
            a01 = load_qg0(m + 8, k + 0);
            a10 = load_qg0(m + 0, k + 16);
            a11 = load_qg0(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qg2(m + 0, k + 0);
            b01 = load_qg2(m + 8, k + 0);
            b10 = load_qg2(m + 0, k + 16);
            b11 = load_qg2(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for(size_t i=0; i < 2; i++){

          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          
          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qg0[s])[m * 8 + k] = r;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // g1
        auto load_qg1 = [&](auto m, auto k) {
            auto qg1_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg1[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg1_u32_ptr, offset / 4);
          };

        auto load_qg3 = [&](auto m, auto k) {
            auto qg3_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qg3[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qg3_u32_ptr, offset / 4);
          };

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qg1(m + 0, k + 0);
            a01 = load_qg1(m + 8, k + 0);
            a10 = load_qg1(m + 0, k + 16);
            a11 = load_qg1(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qg3(m + 0, k + 0);
            b01 = load_qg3(m + 8, k + 0);
            b10 = load_qg3(m + 0, k + 16);
            b11 = load_qg3(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for(size_t i=0; i < 2; i++){
          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qg1[s])[m * 8 + k] = r;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // m0
        auto load_qm0 = [&](auto m, auto k) {
            auto qm0_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qm0[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qm0_u32_ptr, offset / 4);
          };  
        
        auto load_qm2 = [&](auto m, auto k) {
            auto qm2_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qm2[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qm2_u32_ptr, offset / 4);
          };
        
          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qm0(m + 0, k + 0);
            a01 = load_qm0(m + 8, k + 0);
            a10 = load_qm0(m + 0, k + 16);
            a11 = load_qm0(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qm2(m + 0, k + 0);
            b01 = load_qm2(m + 8, k + 0);
            b10 = load_qm2(m + 0, k + 16);
            b11 = load_qm2(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();


#pragma unroll
        for(size_t i=0; i < 2; i++){
          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qm0[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;

          smem_qm2[s][(k * 4 + 0)* 64 + m] = r0;
          smem_qm2[s][(k * 4 + 1)* 64 + m] = r1;
          smem_qm2[s][(k * 4 + 2)* 64 + m] = r2;
          smem_qm2[s][(k * 4 + 3)* 64 + m] = r3;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        // m1
        auto load_qm1 = [&](auto m, auto k) {
            auto qm1_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qm1[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qm1_u32_ptr, offset / 4);
          }; 
        
        auto load_qm3 = [&](auto m, auto k) {
            auto qm3_u32_ptr = reinterpret_cast<const uint32_t*>(smem_qm3[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                qm3_u32_ptr, offset / 4);
          };
        
          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_qm1(m + 0, k + 0);
            a01 = load_qm1(m + 8, k + 0);
            a10 = load_qm1(m + 0, k + 16);
            a11 = load_qm1(m + 8, k + 16);
          }

          {
            int m = (warp_idx * 16) % 64 + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            b00 = load_qm3(m + 0, k + 0);
            b01 = load_qm3(m + 8, k + 0);
            b10 = load_qm3(m + 0, k + 16);
            b11 = load_qm3(m + 8, k + 16);
          }
          cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

#pragma unroll
        for(size_t i=0; i < 2; i++){
          size_t i_idx = (i + (warp_idx >> 2) * 2);

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i_idx * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            b00, b01, b10, b11,
            desc_ir,
            accum[0], accum[1], accum[2], accum[3], accum[4], accum[5], accum[6], accum[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum[j*2] += (accum[j*2 + 1] << 8);
          exchange(accum[0], accum[2], accum[4], accum[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum[0];
          m1 = accum[2];
          m2 = accum[4];
          m3 = accum[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);

          int m = warp_idx * 16 % 64 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          int k = (((lane_idx % 4) >> 1) * 4) + ((i_idx & 1) << 1) | ((i_idx & 2) >> 1);
          ((uint32_t*)smem_qm1[s])[m * 8 + k] = r;

          uint8_t r0 = r & 0xFF;
          uint8_t r1 = (r >> 8) & 0xFF;
          uint8_t r2 = (r >> 16) & 0xFF;
          uint8_t r3 = (r >> 24) & 0xFF;

          smem_qm3[s][(k * 4 + 0)* 64 + m] = r0;
          smem_qm3[s][(k * 4 + 1)* 64 + m] = r1;
          smem_qm3[s][(k * 4 + 2)* 64 + m] = r2;
          smem_qm3[s][(k * 4 + 3)* 64 + m] = r3;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum[j] = 0;
          }
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        BabyBear8* smem_a;
        BabyBear8* smem_b;
        uint8_t* smem_c;
        if ((warp_idx >> 1) == 0) { smem_a = (BabyBear8*)smem_qf0[s]; smem_b = (BabyBear8*)smem_qg0[s]; smem_c = (uint8_t*)smem_qf2[s]; }
        if ((warp_idx >> 1) == 1) { smem_a = (BabyBear8*)smem_qf0[s]; smem_b = (BabyBear8*)smem_qg1[s]; smem_c = (uint8_t*)smem_qf3[s]; }
        if ((warp_idx >> 1) == 2) { smem_a = (BabyBear8*)smem_qf1[s]; smem_b = (BabyBear8*)smem_qg0[s]; smem_c = (uint8_t*)smem_qg2[s]; }
        if ((warp_idx >> 1) == 3) { smem_a = (BabyBear8*)smem_qf1[s]; smem_b = (BabyBear8*)smem_qg1[s]; smem_c = (uint8_t*)smem_qg2[s]; }
        BabyBear8 a = smem_a[threadIdx.x % 64];
        BabyBear8 b = smem_b[threadIdx.x % 64];
        BabyBear8 c = Utils::mul(a, b);

        // (BabyBear8 *)smem_c)[threadIdx.x % 64] = c;
        uint32_t r[8] = {c.c0.c0.c0.value, c.c0.c0.c1.value, c.c0.c1.c0.value, c.c0.c1.c1.value, c.c1.c0.c0.value, c.c1.c0.c1.value, c.c1.c1.c0.value, c.c1.c1.c1.value};
#pragma unroll
        for(int i=0; i < 8; i++){
          int m = threadIdx.x % 64;
          uint8_t r0 = r[i] & 0xFF;
          uint8_t r1 = (r[i] >> 8) & 0xFF;
          uint8_t r2 = (r[i] >> 16) & 0xFF;
          uint8_t r3 = (r[i] >> 24) & 0xFF;

          smem_c[(i * 4 + 0)* 64 + m] = r0;
          smem_c[(i * 4 + 1)* 64 + m] = r1;
          smem_c[(i * 4 + 2)* 64 + m] = r2;
          smem_c[(i * 4 + 3)* 64 + m] = r3;
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();
      
        #pragma unroll
          for (int i = 0; i < Config::kNumVal; i++) {
            warpgroup_fence_operand(fgm_val[i]);
          }
          warpgroup_arrive();

          if ((warp_idx >> 2) == 0){
#pragma unroll
            for (int iter_k = 0; iter_k < Config::BLOCK_M / 32; iter_k++) {
              auto desc_m = make_smem_desc(smem_qm2[s] + iter_k * 32, 1, 0, 512);
              auto desc_fg = make_smem_desc(smem_qf2[s] + iter_k * 32, 1, 0, 512);
              MMA_64x32x32_S32U8U8_SS_TN::fma(
                desc_m,
                desc_fg,
                fgm_val[0], fgm_val[1], fgm_val[2], fgm_val[3], fgm_val[4], fgm_val[5], fgm_val[6], fgm_val[7],
                fgm_val[8], fgm_val[9], fgm_val[10], fgm_val[11], fgm_val[12], fgm_val[13], fgm_val[14], fgm_val[15]
              );
            }

#pragma unroll
            for (int iter_k = 0; iter_k < Config::BLOCK_M / 32; iter_k++) {
              auto desc_m = make_smem_desc(smem_qm2[s] + iter_k * 32, 1, 0, 512);
              auto desc_fg = make_smem_desc(smem_qf3[s] + iter_k * 32, 1, 0, 512);
              MMA_64x32x32_S32U8U8_SS_TN::fma(
                desc_m,
                desc_fg,
                fgm_val[16], fgm_val[17], fgm_val[18], fgm_val[19], fgm_val[20], fgm_val[21], fgm_val[22], fgm_val[23],
                fgm_val[24], fgm_val[25], fgm_val[26], fgm_val[27], fgm_val[28], fgm_val[29], fgm_val[30], fgm_val[31]
              );
            }
          }
          else{
#pragma unroll
            for (int iter_k = 0; iter_k < Config::BLOCK_M / 32; iter_k++) {
              auto desc_m = make_smem_desc(smem_qm2[s] + iter_k * 32, 1, 0, 512);
              auto desc_fg = make_smem_desc(smem_qg2[s] + iter_k * 32, 1, 0, 512);
              MMA_64x32x32_S32U8U8_SS_TN::fma(
                desc_m,
                desc_fg,
                fgm_val[0], fgm_val[1], fgm_val[2], fgm_val[3], fgm_val[4], fgm_val[5], fgm_val[6], fgm_val[7],
                fgm_val[8], fgm_val[9], fgm_val[10], fgm_val[11], fgm_val[12], fgm_val[13], fgm_val[14], fgm_val[15]
              );
            }

#pragma unroll
            for (int iter_k = 0; iter_k < Config::BLOCK_M / 32; iter_k++) {
              auto desc_m = make_smem_desc(smem_qm2[s] + iter_k * 32, 1, 0, 512);
              auto desc_fg = make_smem_desc(smem_qg3[s] + iter_k * 32, 1, 0, 512);
              MMA_64x32x32_S32U8U8_SS_TN::fma(
                desc_m,
                desc_fg,
                fgm_val[16], fgm_val[17], fgm_val[18], fgm_val[19], fgm_val[20], fgm_val[21], fgm_val[22], fgm_val[23],
                fgm_val[24], fgm_val[25], fgm_val[26], fgm_val[27], fgm_val[28], fgm_val[29], fgm_val[30], fgm_val[31]
              );
            }
          }
          warpgroup_commit_batch();

#pragma unroll
          for (int i = 0; i < Config::kNumVal; i++) {
            warpgroup_fence_operand(fgm_val[i]);
          }
          warpgroup_wait<0>();

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();
        cute::tma_store_fence();

        if (threadIdx.x == 0){
            int global_stage = k_iter * Config::kNumStages + s;
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_df, smem_qf0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_df, smem_qf1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_dg, smem_qg0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_dg, smem_qg1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_dm, smem_qm0[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + 2 * batch_idx * Config::SHAPE_M);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_dm, smem_qm1[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M + 2 * batch_idx * Config::SHAPE_M);
            cute::tma_store_arrive();
            cute::tma_store_wait<0>();
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        empty_barrier_arrive(s);
      }
    });


    // reduce and store
    uint32_t m = (warp_idx % 4) * 16 + (lane_idx >> 2);
    uint32_t n = (warp_idx >> 2) * 64 + (lane_idx % 4) * 8;

    smem_d[m * 128 + n] = fgm_val[0]; smem_d[m * 128 + n + 1] = fgm_val[1]; smem_d[m * 128 + n + 32] = fgm_val[16]; smem_d[m * 128 + n + 33] = fgm_val[17]; 
    smem_d[(m+8) * 128 + n] = fgm_val[2];smem_d[(m+8) * 128 + n + 1] = fgm_val[3]; smem_d[(m+8) * 128 + n + 32] = fgm_val[18];smem_d[(m+8) * 128 + n + 33] = fgm_val[19];
    smem_d[m * 128 + n + 8] = fgm_val[4]; smem_d[m * 128 + n + 9] = fgm_val[5]; smem_d[m * 128 + n + 40] = fgm_val[20]; smem_d[m * 128 + n + 41] = fgm_val[21];
    smem_d[(m+8) * 128 + n + 8] = fgm_val[6];smem_d[(m+8) * 128 + n + 9] = fgm_val[7]; smem_d[(m+8) * 128 + n + 40] = fgm_val[22];smem_d[(m+8) * 128 + n + 41] = fgm_val[23];
    smem_d[m * 128 + n + 16] = fgm_val[8]; smem_d[m * 128 + n + 17] = fgm_val[9]; smem_d[m * 128 + n + 48] = fgm_val[24]; smem_d[m * 128 + n + 49] = fgm_val[25];
    smem_d[(m+8) * 128 + n + 16] = fgm_val[10]; smem_d[(m+8) * 128 + n + 17] = fgm_val[11]; smem_d[(m+8) * 128 + n + 48] = fgm_val[26]; smem_d[(m+8) * 128 + n + 49] = fgm_val[27];
    smem_d[m * 128 + n + 24] = fgm_val[12]; smem_d[m * 128 + n + 25] = fgm_val[13]; smem_d[m * 128 + n + 56] = fgm_val[28]; smem_d[m * 128 + n + 57] = fgm_val[29];
    smem_d[(m+8) * 128 + n + 24] = fgm_val[14]; smem_d[(m+8) * 128 + n + 25] = fgm_val[15]; smem_d[(m+8) * 128 + n + 56] = fgm_val[30]; smem_d[(m+8) * 128 + n + 57] = fgm_val[31];
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();


    m = threadIdx.x / 16 * 4;
    n = (threadIdx.x % 16) * 4;

    uint32_t m_val_1[7] = {};
    m_val_1[0] = smem_d[m * 128 + n];
    m_val_1[1] = smem_d[m * 128 + n + 1] + smem_d[(m + 1) * 128 + n];
    m_val_1[2] = smem_d[m * 128 + n + 2] + smem_d[(m + 2) * 128 + n] + smem_d[(m + 1) * 128 + n + 1];
    m_val_1[3] = smem_d[m * 128 + n + 3] + smem_d[(m + 3) * 128 + n] + smem_d[(m + 2) * 128 + n + 1] + smem_d[(m + 1) * 128 + n + 2];
    m_val_1[4] = smem_d[(m + 1) * 128 + n + 3] + smem_d[(m + 2) * 128 + n + 2] + smem_d[(m + 3) * 128 + n + 1];
    m_val_1[5] = smem_d[(m + 2) * 128 + n + 3] + smem_d[(m + 3) * 128 + n + 2];
    m_val_1[6] = smem_d[(m + 3) * 128 + n + 3];


    uint64_t val_1 = (uint64_t)m_val_1[0] * 1 + (uint64_t)m_val_1[1] * 0x100 + (uint64_t)m_val_1[2] * 0x10000 + (uint64_t)m_val_1[3] * 0x1000000
                  + (uint64_t)m_val_1[4] * 0xFFFFFFE + (uint64_t)m_val_1[5] * 0xFFFFDDE + (uint64_t)m_val_1[6] * 0xFFDDDDE;
    uint32_t r_1 = Utils::mod(val_1);

    m = threadIdx.x / 16 * 4;
    n = (threadIdx.x % 16) * 4 + 64;

    uint32_t m_val_2[7] = {};
    m_val_2[0] = smem_d[m * 128 + n];
    m_val_2[1] = smem_d[m * 128 + n + 1] + smem_d[(m + 1) * 128 + n];
    m_val_2[2] = smem_d[m * 128 + n + 2] + smem_d[(m + 2) * 128 + n] + smem_d[(m + 1) * 128 + n + 1];
    m_val_2[3] = smem_d[m * 128 + n + 3] + smem_d[(m + 3) * 128 + n] + smem_d[(m + 2) * 128 + n + 1] + smem_d[(m + 1) * 128 + n + 2];
    m_val_2[4] = smem_d[(m + 1) * 128 + n + 3] + smem_d[(m + 2) * 128 + n + 2] + smem_d[(m + 3) * 128 + n + 1];
    m_val_2[5] = smem_d[(m + 2) * 128 + n + 3] + smem_d[(m + 3) * 128 + n + 2];
    m_val_2[6] = smem_d[(m + 3) * 128 + n + 3];

    uint64_t val_2 = (uint64_t)m_val_2[0] * 1 + (uint64_t)m_val_2[1] * 0x100 + (uint64_t)m_val_2[2] * 0x10000 + (uint64_t)m_val_2[3] * 0x1000000
                  + (uint64_t)m_val_2[4] * 0xFFFFFFE + (uint64_t)m_val_2[5] * 0xFFFFDDE + (uint64_t)m_val_2[6] * 0xFFDDDDE;
    uint32_t r_2 = Utils::mod(val_2);
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    m = threadIdx.x / 16;
    n = threadIdx.x % 16;
    size_t idx;
    if((m >> 3) == 0 && (n >> 3) == 0) idx = 0;
    if((m >> 3) == 0 && (n >> 3) == 1) idx = 1;
    if((m >> 3) == 1 && (n >> 3) == 0) idx = 2;
    if((m >> 3) == 1 && (n >> 3) == 1) idx = 3;
    uint32_t h_idx[8] = {0, 4, 2, 6, 1, 5, 3, 7};

    if(h_idx[m % 8] + h_idx[n % 8] >= 8) atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[idx * 8 + h_idx[m % 8] + h_idx[n % 8]]), static_cast<unsigned long long>(r_1) * 11);
    else atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[idx * 8 + h_idx[m % 8] + h_idx[n % 8]]), static_cast<unsigned long long>(r_1));

    if((m >> 3) == 0 && (n >> 3) == 0) idx = 4;
    if((m >> 3) == 0 && (n >> 3) == 1) idx = 5;
    if((m >> 3) == 1 && (n >> 3) == 0) idx = 6;
    if((m >> 3) == 1 && (n >> 3) == 1) idx = 7;

    if(h_idx[m % 8] + h_idx[n % 8] >= 8) atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[idx * 8 + h_idx[m % 8] + h_idx[n % 8]]), static_cast<unsigned long long>(r_1) * 11);
    else atomicAdd(reinterpret_cast<unsigned long long*>(&smem_dh[idx * 8 + h_idx[m % 8] + h_idx[n % 8]]), static_cast<unsigned long long>(r_1));
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    if(threadIdx.x < 8){
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64]), static_cast<unsigned long long>(smem_dh[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64 + 8]), static_cast<unsigned long long>(smem_dh[8 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64 + 16]), static_cast<unsigned long long>(smem_dh[16 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64 + 26]), static_cast<unsigned long long>(smem_dh[24 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64 + 32]), static_cast<unsigned long long>(smem_dh[32 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64 + 40]), static_cast<unsigned long long>(smem_dh[40 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64 + 48]), static_cast<unsigned long long>(smem_dh[48 + threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 64 + 56]), static_cast<unsigned long long>(smem_dh[56 + threadIdx.x]));
    }
  }
}



template<uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d3_tensor(BabyBear8* f_data_gpu, BabyBear8* g_data_gpu, BabyBear8* m_data_gpu, BabyBear8* df_data_gpu, BabyBear8* dg_data_gpu, BabyBear8* dm_data_gpu, BabyBear8 h[][4], BabyBear8 h_pre[][4]) {
    if (LOG_Scale <= 8) return;

    constexpr uint32_t Fsize = sizeof(BabyBear8);
    constexpr uint32_t Scale = 1 << LOG_Scale;
    constexpr uint32_t QuarScale = Scale / 4;
    constexpr uint32_t Blocks = 2048;

    using Config = SumCheck_D3_Config<Fsize, QuarScale, Blocks / Batches, Batches, 2>;

    BabyBear8 r[Batches];
    BabyBear8 ir[Batches];
    // for(size_t i = 0; i < Batches; i++){
    //     r[i] = secure_hash_ptr(h_pre[i], 3);
    //     ir[i] = Utils::from_poly_coeffs(1) - r[i];
    // }

    // extend r data
    uint8_t r_data[Batches][2 * Fsize * Fsize];
    uint8_t ir_data[Batches][2 * Fsize * Fsize];
    // for(size_t i=0; i < Batches; i++) {
    //     Utils::extend(r[i], r_data[i]);
    //     Utils::extend(ir[i], ir_data[i]);
    // }

    // copy r to gpu
    uint8_t* r_data_gpu;
    uint8_t* ir_data_gpu;
    CUDA_CALL(cudaMalloc(&r_data_gpu, 2 * Fsize * Fsize * Batches));
    CUDA_CALL(cudaMalloc(&ir_data_gpu, 2 * Fsize * Fsize * Batches));
    CUDA_CALL(cudaMemcpy(r_data_gpu, r_data, 2 * Fsize * Fsize * Batches , cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(ir_data_gpu, ir_data, 2 * Fsize * Fsize * Batches, cudaMemcpyHostToDevice));

    // tensor map
    auto tma_r_desc = make_2d_tma_desc( (uint8_t*) r_data_gpu, Layout::RowMajor, 
          Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);   
    auto tma_ir_desc = make_2d_tma_desc( (uint8_t*) ir_data_gpu, Layout::RowMajor, 
          Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
          CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

    auto tma_f_desc = make_2d_tma_desc( (uint8_t*) f_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 4 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    
    auto tma_g_desc = make_2d_tma_desc( (uint8_t*) g_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 4 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    
    auto tma_m_desc = make_2d_tma_desc( (uint8_t*) m_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 4 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B); 

    auto tma_df_desc = make_2d_tma_desc( (uint8_t*) df_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 2 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    
    auto tma_dg_desc = make_2d_tma_desc( (uint8_t*) dg_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 2 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K, 
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);    
    auto tma_dm_desc = make_2d_tma_desc( (uint8_t*) dm_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 2 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K, 
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

    dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
    dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);
    auto kernel = sumcheck_d3_tensor_kernel<Config>;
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
    
    uint64_t* h_data_gpu;
    CUDA_CALL(cudaMalloc((void**)&h_data_gpu, sizeof(uint64_t) * 64 * Batches));
    CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_r_desc, tma_ir_desc, tma_f_desc, tma_g_desc, tma_m_desc, tma_df_desc, tma_dg_desc, tma_dm_desc, h_data_gpu));
    CUDA_CALL(cudaDeviceSynchronize());

    uint64_t h_data_host[Batches][64];
    CUDA_CALL(cudaMemcpy(h_data_host, h_data_gpu, sizeof(uint64_t) * 64 * Batches, cudaMemcpyDeviceToHost));
    uint32_t h_data[Batches][64];
    for(size_t b=0; b < Batches; b++)
      for(size_t i=0; i<64; i++) h_data[b][i] = Utils::mod(h_data_host[b][i]);

    for(size_t b=0; b < Batches; b++) {
      h[b][0] = ((BabyBear8*) h_data[b])[0];
      h[b][1] = ((BabyBear8*) h_data[b])[7];
      h[b][2] = ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0] + ((BabyBear8*) h_data[b])[0]
              - ((BabyBear8*) h_data[b])[1] -  ((BabyBear8*) h_data[b])[1] - ((BabyBear8*) h_data[b])[1] - ((BabyBear8*) h_data[b])[1]
              - ((BabyBear8*) h_data[b])[4] -  ((BabyBear8*) h_data[b])[4] - ((BabyBear8*) h_data[b])[4] - ((BabyBear8*) h_data[b])[4]
              + ((BabyBear8*) h_data[b])[5] + ((BabyBear8*) h_data[b])[5]
              - ((BabyBear8*) h_data[b])[2] - ((BabyBear8*) h_data[b])[2] - ((BabyBear8*) h_data[b])[2] - ((BabyBear8*) h_data[b])[2]
              + ((BabyBear8*) h_data[b])[3] + ((BabyBear8*) h_data[b])[3] 
              + ((BabyBear8*) h_data[b])[6] + ((BabyBear8*) h_data[b])[6]
              - ((BabyBear8*) h_data[b])[7];

      h[b][3] = ((BabyBear8*) h_data[b])[7] + ((BabyBear8*) h_data[b])[7] + ((BabyBear8*) h_data[b])[7] + ((BabyBear8*) h_data[b])[7] + ((BabyBear8*) h_data[b])[7] + ((BabyBear8*) h_data[b])[7] + ((BabyBear8*) h_data[b])[7] + ((BabyBear8*) h_data[b])[7]
              - ((BabyBear8*) h_data[b])[6] -  ((BabyBear8*) h_data[b])[6] - ((BabyBear8*) h_data[b])[6] - ((BabyBear8*) h_data[b])[6]
              - ((BabyBear8*) h_data[b])[3] -  ((BabyBear8*) h_data[b])[3] - ((BabyBear8*) h_data[b])[3] - ((BabyBear8*) h_data[b])[3]
              + ((BabyBear8*) h_data[b])[2] + ((BabyBear8*) h_data[b])[2]
              - ((BabyBear8*) h_data[b])[5] - ((BabyBear8*) h_data[b])[5] - ((BabyBear8*) h_data[b])[5] - ((BabyBear8*) h_data[b])[5]
              + ((BabyBear8*) h_data[b])[4] + ((BabyBear8*) h_data[b])[4] 
              + ((BabyBear8*) h_data[b])[1] + ((BabyBear8*) h_data[b])[1]
              - ((BabyBear8*) h_data[b])[0];
    }
}



__global__ void sumcheck_d3_gpu_kernel(BabyBear8* f_data, BabyBear8* g_data, BabyBear8* m_data, BabyBear8* df_data, BabyBear8* dg_data, BabyBear8* dm_data,  uint64_t* h_data, BabyBear8* r_data, uint32_t QuarScale) {

    uint32_t batch_idx = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear8* f_data_batch = f_data + batch_idx * QuarScale * 4;
    BabyBear8* g_data_batch = g_data + batch_idx * QuarScale * 4;
    BabyBear8* m_data_batch = m_data + batch_idx * QuarScale * 4;
    BabyBear8* df_data_batch = df_data + batch_idx * QuarScale * 2;
    BabyBear8* dg_data_batch = dg_data + batch_idx * QuarScale * 2;
    BabyBear8* dm_data_batch = dm_data + batch_idx * QuarScale * 2;
    BabyBear8 r = r_data[batch_idx];

    extern __shared__ BabyBear8 local_sum[];
    BabyBear8 h[4] = {Utils::from_poly_coeffs((uint32_t)0), Utils::from_poly_coeffs((uint32_t)0), Utils::from_poly_coeffs((uint32_t)0), Utils::from_poly_coeffs((uint32_t)0)};


    for(size_t i = tid_in_batch; i < QuarScale; i += tnum_in_batch){
        BabyBear8 hf0 = f_data_batch[i];
        BabyBear8 hf1 = f_data_batch[i + QuarScale * 2];
        BabyBear8 f0 = r * (hf1 - hf0) + hf0;
        df_data_batch[i] = f0;

        BabyBear8 hf2 = f_data_batch[i + QuarScale];
        BabyBear8 hf3 = f_data_batch[i + QuarScale * 3];
        BabyBear8 f1 = r * (hf3 - hf2) + hf2;
        df_data_batch[i + QuarScale] = f1;

        BabyBear8 hg0 = g_data_batch[i];
        BabyBear8 hg1 = g_data_batch[i + QuarScale * 2];
        BabyBear8 g0 = r * (hg1 - hg0) + hg0;
        dg_data_batch[i] = g0;

        BabyBear8 hg2 = g_data_batch[i + QuarScale];
        BabyBear8 hg3 = g_data_batch[i + QuarScale * 3];
        BabyBear8 g1 = r * (hg3 - hg2) + hg2;
        dg_data_batch[i + QuarScale] = g1;

        BabyBear8 hm0 = m_data_batch[i];
        BabyBear8 hm1 = m_data_batch[i + QuarScale * 2];
        BabyBear8 m0 = r * (hm1 - hm0) + hm0;
        dm_data_batch[i] = m0;

        BabyBear8 hm2 = m_data_batch[i + QuarScale];
        BabyBear8 hm3 = m_data_batch[i + QuarScale * 3];
        BabyBear8 m1 = r * (hm3 - hm2) + hm2;
        dm_data_batch[i + QuarScale] = m1;

        BabyBear8 f2 = f0 + f0 - f1;
        BabyBear8 g2 = g0 + g0 - g1;
        BabyBear8 m2 = m0 + m0 - m1;

        BabyBear8 f3 = f1 + f1 - f0;
        BabyBear8 g3 = g1 + g1 - g0;
        BabyBear8 m3 = m1 + m1 - m0;
        
        h[0] = h[0] + f0 * g0 * m0;
        h[1] = h[1] + f1 * g1 * m1;
        h[2] = h[2] + f2 * g2 * m2;
        h[3] = h[3] + f3 * g3 * m3;
    }
    local_sum[threadIdx.x] = h[0];
    local_sum[threadIdx.x + blockDim.x] = h[1];   
    local_sum[threadIdx.x + 2 * blockDim.x] = h[2];
    local_sum[threadIdx.x + 3 * blockDim.x] = h[3];
    __syncthreads();

    for(size_t stride = blockDim.x / 2; stride > 0; stride /= 2){
        if(threadIdx.x < stride){
            local_sum[threadIdx.x] = local_sum[threadIdx.x] + local_sum[threadIdx.x + stride];
            local_sum[threadIdx.x + blockDim.x] = local_sum[threadIdx.x + blockDim.x] + local_sum[threadIdx.x + blockDim.x + stride];
            local_sum[threadIdx.x + 2 * blockDim.x] = local_sum[threadIdx.x + 2 * blockDim.x] + local_sum[threadIdx.x + 2 * blockDim.x + stride];
            local_sum[threadIdx.x + 3 * blockDim.x] = local_sum[threadIdx.x + 3 * blockDim.x] + local_sum[threadIdx.x + 3 * blockDim.x + stride];
        }
        __syncthreads();
    }

    uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(local_sum);
    uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(local_sum + blockDim.x);
    uint32_t* smem_d3 = reinterpret_cast<uint32_t*>(local_sum + 2 * blockDim.x);
    uint32_t* smem_d4 = reinterpret_cast<uint32_t*>(local_sum + 3 * blockDim.x);
    if(threadIdx.x < 8){
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32]), static_cast<unsigned long long>(smem_d1[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32 + 8]), static_cast<unsigned long long>(smem_d2[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32 + 16]), static_cast<unsigned long long>(smem_d3[threadIdx.x]));
      atomicAdd(reinterpret_cast<unsigned long long*>(&h_data[threadIdx.x + batch_idx * 32 + 24]), static_cast<unsigned long long>(smem_d4[threadIdx.x]));
    }
}

template<uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d3_gpu(BabyBear8* f_data_gpu, BabyBear8* g_data_gpu, BabyBear8* m_data_gpu, BabyBear8* df_data_gpu, BabyBear8* dg_data_gpu, BabyBear8* dm_data_gpu, BabyBear8 h[][4], BabyBear8 h_pre[][4]) {
    if (LOG_Scale <= 1) return;

    uint32_t Scale = 1 << LOG_Scale;
    uint32_t QuarScale = Scale / 4;
    uint32_t Threads = QuarScale > 128 ? 128 : QuarScale;
    uint32_t Blocks= 1024;
    uint32_t Blocks_pre_Batch = Blocks / Batches; 

    dim3 grid_dim(Blocks_pre_Batch, Batches);
    dim3 block_dim(Threads);

    uint64_t* h_data_gpu;
    CUDA_CALL(cudaMalloc((void**)&h_data_gpu, sizeof(uint64_t) * 32 * Batches));  
    BabyBear8* r = new BabyBear8[Batches];
    // for(size_t i = 0; i < Batches; i++){
    //     r[i] = secure_hash_ptr(h_pre[i], 3);
    // }  

    BabyBear8* r_gpu;
    CUDA_CALL(cudaMalloc((void**)&r_gpu, sizeof(BabyBear8) * Batches));
    CUDA_CALL(cudaMemcpy(r_gpu, r, sizeof(BabyBear8) * Batches, cudaMemcpyHostToDevice));

    sumcheck_d3_gpu_kernel<<<grid_dim, block_dim, sizeof(BabyBear8) * Threads * 4>>>(f_data_gpu, g_data_gpu, m_data_gpu, df_data_gpu, dg_data_gpu, dm_data_gpu, h_data_gpu, r_gpu, QuarScale);
    CUDA_CALL(cudaDeviceSynchronize());

    uint64_t h_data_host[Batches][32];
    CUDA_CALL(cudaMemcpy(h_data_host, h_data_gpu, sizeof(uint64_t) * 32 * Batches, cudaMemcpyDeviceToHost));
    uint32_t h_data[Batches][32];
    for(size_t b=0; b < Batches; b++)
      for(size_t i=0; i<32; i++) h_data[b][i] = Utils::mod(h_data_host[b][i]);  

    for(size_t b=0; b < Batches; b++) {
      h[b][0] = ((BabyBear8*) h_data[b])[0];
      h[b][1] = ((BabyBear8*) h_data[b])[1];
      h[b][2] = ((BabyBear8*) h_data[b])[2];  
      h[b][3] = ((BabyBear8*) h_data[b])[3];
    }
}

template<uint32_t LOG_Scale, uint32_t Batches>
void sumcheck_d3_full_l2(BabyBear8* f_1, BabyBear8* g_1, BabyBear8* m_1, BabyBear8* f_2, BabyBear8* g_2, BabyBear8* m_2, BabyBear8 h[LOG_Scale][Batches][4]) {
  const uint32_t Scale = 1 << LOG_Scale;
  const uint32_t LOG_Scale_GPU = LOG_Scale > 10 ? 10 : LOG_Scale;
  const uint32_t Scale_GPU = 1 << LOG_Scale_GPU;

  // Tensor execution
  if(LOG_Scale > LOG_Scale_GPU){
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    (
        [&] {
            constexpr uint32_t C_LOG_Scale = LOG_Scale - Is;
            constexpr uint32_t S_Is = Is;
            BabyBear8* f_tensor_1 = (S_Is % 2 == 0) ? f_1 : f_2;
            BabyBear8* f_tensor_2 = (S_Is % 2 == 1) ? f_2 : f_1;
            BabyBear8* g_tensor_1 = (S_Is % 2 == 0) ? g_1 : g_2;
            BabyBear8* g_tensor_2 = (S_Is % 2 == 1) ? g_2 : g_1;
            BabyBear8* m_tensor_1 = (S_Is % 2 == 0) ? m_1 : m_2;
            BabyBear8* m_tensor_2 = (S_Is % 2 == 1) ? m_2 : m_1;
            sumcheck_d3_tensor<C_LOG_Scale, Batches>(f_tensor_1, g_tensor_1, m_tensor_1, f_tensor_2, g_tensor_2, m_tensor_2, h[C_LOG_Scale - 2], h[C_LOG_Scale - 1]);
        }(), ... 
    );
    }(std::make_index_sequence<LOG_Scale - LOG_Scale_GPU>{});
  }

  // gpu execution 
  [&]<std::size_t... Is>(std::index_sequence<Is...>) {
  (
      [&] {
          constexpr uint32_t C_LOG_Scale = LOG_Scale_GPU - Is;
          constexpr uint32_t S_Is = Is + LOG_Scale - LOG_Scale_GPU;
          BabyBear8* f_tensor_1 = (S_Is % 2 == 0) ? f_1 : f_2;
          BabyBear8* f_tensor_2 = (S_Is % 2 == 1) ? f_2 : f_1;
          BabyBear8* g_tensor_1 = (S_Is % 2 == 0) ? g_1 : g_2;
          BabyBear8* g_tensor_2 = (S_Is % 2 == 1) ? g_2 : g_1;
          BabyBear8* m_tensor_1 = (S_Is % 2 == 0) ? m_1 : m_2;
          BabyBear8* m_tensor_2 = (S_Is % 2 == 1) ? m_2 : m_1;
          sumcheck_d3_gpu<C_LOG_Scale, Batches>(f_tensor_1, g_tensor_1, m_tensor_1, f_tensor_2, g_tensor_2, m_tensor_2, h[C_LOG_Scale - 2], h[C_LOG_Scale - 1]);
      }(), ... 
  );
  }(std::make_index_sequence<LOG_Scale_GPU - 1>{});
}



template<uint32_t LOG_Scale, uint32_t Pre_LOG_Scale, uint32_t Batches>
void sumcheck_d3_full_l1(BabyBear8* f_1, BabyBear8* g_1, BabyBear8* m_1, BabyBear8* f_2, BabyBear8* g_2, BabyBear8* m_2, BabyBear8 h[LOG_Scale - Pre_LOG_Scale + 1][Batches][4]) {
  const uint32_t Scale = 1 << LOG_Scale;

  // Tensor execution
  [&]<std::size_t... Is>(std::index_sequence<Is...>) {
  (
      [&] {
          constexpr uint32_t C_LOG_Scale = LOG_Scale - Is;
          constexpr uint32_t S_Is = Is;
          BabyBear8* f_tensor_1 = (S_Is % 2 == 0) ? f_1 : f_2;
          BabyBear8* f_tensor_2 = (S_Is % 2 == 1) ? f_2 : f_1;
          BabyBear8* g_tensor_1 = (S_Is % 2 == 0) ? g_1 : g_2;
          BabyBear8* g_tensor_2 = (S_Is % 2 == 1) ? g_2 : g_1;
          BabyBear8* m_tensor_1 = (S_Is % 2 == 0) ? m_1 : m_2;
          BabyBear8* m_tensor_2 = (S_Is % 2 == 1) ? m_2 : m_1;
          sumcheck_d3_tensor<C_LOG_Scale, Batches>(f_tensor_1, g_tensor_1, m_tensor_1, f_tensor_2, g_tensor_2, m_tensor_2, h[C_LOG_Scale - Pre_LOG_Scale - 1], h[C_LOG_Scale - Pre_LOG_Scale]);
      }(), ... 
  );
  }(std::make_index_sequence<LOG_Scale - Pre_LOG_Scale>{});
}


#endif