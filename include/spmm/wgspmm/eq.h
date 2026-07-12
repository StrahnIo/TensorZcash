#ifndef __EQ_H__
#define __EQ_H__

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
#include "field/primitives/babybear.cuh"
#include "field/primitives/projective.cuh"
#include "field/curves/curve_config.cuh"
#include "field/utils/ptx.cuh"

using namespace libff;


__device__ __forceinline__ void exchange(uint32_t& a00, uint32_t& a01, uint32_t& a10, uint32_t& a11)
{
  const uint32_t lane_idx = get_lane_id();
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
  __syncwarp();

  a00 = __shfl_sync(0xffffffff, readA, (threadID_in_group + 3) % 4 + groupID * 4);
  a01 = __shfl_sync(0xffffffff, readB, (threadID_in_group + 2) % 4 + groupID * 4);
  a10 = __shfl_sync(0xffffffff, readC, (threadID_in_group + 1) % 4 + groupID * 4);
  a11 = __shfl_sync(0xffffffff, readD, (threadID_in_group + 0) % 4 + groupID * 4);
  __syncwarp();
}

template <uint32_t Fsize, uint32_t Scale, uint32_t Blocks_pre_Batch, uint32_t Batches,  uint32_t stages>
struct EQConfig {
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


  static constexpr uint32_t SMEM_EQ_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(uint8_t);

  static constexpr uint32_t SMEM_R_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_IR_SIZE = BLOCK_N * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);


  static constexpr uint32_t SMEM_D1_SIZE = BLOCK_M * (BLOCK_K / 4) * sizeof(uint32_t);
  static constexpr uint32_t SMEM_D2_SIZE = BLOCK_M * (BLOCK_K / 4) * sizeof(uint32_t);

  static constexpr uint32_t SMEM_EQ_SIZE = kNumStages * SMEM_EQ_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_BARRIER_SIZE = kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE = SMEM_EQ_SIZE + SMEM_R_SIZE + SMEM_IR_SIZE + SMEM_BARRIER_SIZE + SMEM_D1_SIZE + SMEM_D2_SIZE;

  static constexpr uint32_t GRID_DIM_X = Blocks_pre_Batch;
  static constexpr uint32_t GRID_DIM_Y = Batches;

  static constexpr uint32_t kNumTMAThreads = 32;
  static constexpr uint32_t kNumComputeThreads = 256;
  static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;
};



template <typename Config>
__global__ void eq_tensor_kernel(const __grid_constant__ CUtensorMap tensor_map_r,
                      const __grid_constant__ CUtensorMap tensor_map_ir,
                       const __grid_constant__ CUtensorMap tensor_map_eq,
                       const __grid_constant__ CUtensorMap tensor_map_d) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();
  const uint32_t batch_idx = blockDim.y;

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_r));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_ir));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_eq));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  extern __shared__ __align__(1024) uint8_t smem_buffer[];

  // auto smem_d = ;
  uint8_t* smem_r = reinterpret_cast<uint8_t*>(smem_buffer);
  uint8_t* smem_ir = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE);
  uint32_t* smem_d1 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE +  Config::SMEM_IR_SIZE);
  uint32_t* smem_d2 = reinterpret_cast<uint32_t*>(smem_buffer + Config::SMEM_R_SIZE +  Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE);
  uint8_t* smem_eq[Config::kNumStages];

  Barrier* full_barriers[Config::kNumStages];
  Barrier* empty_barriers[Config::kNumStages];

// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_eq[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + i * Config::SMEM_EQ_SIZE_PER_STAGE);
  }

  // Fill barriers
  auto barrier = reinterpret_cast<Barrier*>(
      smem_buffer + Config::SMEM_R_SIZE + Config::SMEM_IR_SIZE + Config::SMEM_D1_SIZE + Config::SMEM_D2_SIZE + Config::SMEM_EQ_SIZE);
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

          tma_copy(&tensor_map_eq, reinterpret_cast<uint64_t*>(&full_barrier), smem_eq[s], 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X +  batch_idx * Config::SHAPE_M);
          tx_size += Config::SMEM_EQ_SIZE_PER_STAGE;

          full_barrier.arrive_and_expect_tx(tx_size);
        }
      });
    }
  }
  else {

    uint32_t accum1[Config::kNumAccum] = {};
    uint32_t accum2[Config::kNumAccum] = {};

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

        auto load_eq = [&](auto m, auto k) {
            auto eq_u32_ptr = reinterpret_cast<const uint32_t*>(smem_eq[s]);
            auto offset = m * Config::BLOCK_K + k;
            return load_smem_swizzle<uint32_t, CU_TENSOR_MAP_SWIZZLE_32B>(
                eq_u32_ptr, offset / 4);
          };

          uint32_t a00, a01, a10, a11;
          {
            int m = (warp_idx * 16) + (lane_idx >> 2);
            int k = (lane_idx % 4) * 4;

            a00 = load_eq(m + 0, k + 0);
            a01 = load_eq(m + 8, k + 0);
            a10 = load_eq(m + 0, k + 16);
            a11 = load_eq(m + 8, k + 16);
          }

#pragma unroll
        for(size_t i=0; i < 4; i++){

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum1[j]);
            warpgroup_fence_operand(accum2[j]);
          }
          warpgroup_arrive();

          auto desc_r = make_smem_desc(smem_r + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_r,
            accum1[0], accum1[1], accum1[2], accum1[3], accum1[4], accum1[5], accum1[6], accum1[7]
          );

          auto desc_ir = make_smem_desc(smem_ir + i * Config::MMA_N * Config::BLOCK_K, 3, 0, 256);
          MMA_64x16x32_S32U8U8_RS_TN::fma(
            a00, a01, a10, a11,
            desc_ir,
            accum2[0], accum2[1], accum2[2], accum2[3], accum2[4], accum2[5], accum2[6], accum2[7]
          );
          warpgroup_commit_batch();

#pragma unroll
          for (int j = 0; j < 8; j++) {
            warpgroup_fence_operand(accum1[j]);
            warpgroup_fence_operand(accum2[j]);
          }
          warpgroup_wait<0>();

#pragma unroll
          for(int j=0; j < 4; j++) accum1[j*2] += (accum1[j*2 + 1] << 8);
          exchange(accum1[0], accum1[2], accum1[4], accum1[6]);

          uint64_t m0, m1, m2, m3;
          m0 = accum1[0];
          m1 = accum1[2];
          m2 = accum1[4];
          m3 = accum1[6];
          uint64_t val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          uint32_t r = Utils::mod(val);
          
          int m = warp_idx * 16 + (lane_idx >> 2) + (lane_idx % 2) * 8;
          // int k = i * 2 + ((lane_idx % 4) >> 1);
          int k = (((lane_idx % 4) >> 1) * 4) + ((i & 1) << 1) | ((i & 2) >> 1);
          smem_d1[m * 8 + k] = r;

#pragma unroll
          for(int j=0; j < 4; j++) accum2[j*2] += (accum2[j*2 + 1] << 8);
          exchange(accum2[0], accum2[2], accum2[4], accum2[6]);

          m0 = accum2[0];
          m1 = accum2[2];
          m2 = accum2[4];
          m3 = accum2[6];
          val = m0 * b0 + m1 * b1 + m2 * b2 + m3 * b3;
          r = Utils::mod(val);
          smem_d2[m * 8 + k] = r;

#pragma unroll
          for (int j = 0; j < 8; j++) {
            accum1[j] = 0;
            accum2[j] = 0;
          }
        }

        cute::tma_store_fence();
        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        if (threadIdx.x == 0){
            int global_stage = k_iter * Config::kNumStages + s;
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d1, 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X);
            cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d2, 0, global_stage * Config::BLOCK_M + k_grid_idx * Config::SHAPE_M / Config::GRID_DIM_X + Config::SHAPE_M);
            cute::tma_store_arrive();
            cute::tma_store_wait<0>();
        }

        cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

        empty_barrier_arrive(s);
      }
    });
  }
}

template<uint32_t LOG_Scale, uint32_t Batches>
void eq_tensor(BabyBear8* eq_data_gpu, BabyBear8* d_data_gpu, uint8_t* r_data_gpu, uint8_t* ir_data_gpu) {
    if (LOG_Scale <= 8) return;

    constexpr uint32_t Fsize = sizeof(BabyBear8);
    constexpr uint32_t Scale = 1 << LOG_Scale;
    constexpr uint32_t HalfScale = Scale / 2;
    constexpr uint32_t Blocks = 1024;

    using Config = EQConfig<Fsize, HalfScale, Blocks / Batches, Batches, 2>;

  // tensor map
  auto tma_r_desc = make_2d_tma_desc( (uint8_t*) r_data_gpu, Layout::RowMajor, 
        Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_ir_desc = make_2d_tma_desc( (uint8_t*) ir_data_gpu, Layout::RowMajor, 
        Config::SHAPE_N * Batches, Config::SHAPE_K, Config::BLOCK_N, Config::BLOCK_K, 
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

  auto tma_eq_desc = make_2d_tma_desc( (uint8_t*) eq_data_gpu, Layout::RowMajor,
       Config::SHAPE_M * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_32B);

    auto tma_d_desc = make_2d_tma_desc( (uint8_t*) d_data_gpu, Layout::RowMajor,
        Config::SHAPE_M * 2 * Batches, Config::SHAPE_K, Config::BLOCK_M, Config::BLOCK_K,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  dim3 grid_dim(Config::GRID_DIM_X, Config::GRID_DIM_Y);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = eq_tensor_kernel<Config>;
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

  // Launch
  CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_r_desc, tma_ir_desc, tma_eq_desc, tma_d_desc));
  CUDA_CALL(cudaDeviceSynchronize());
}


__global__ void eq_gpu_kernel(BabyBear8* eq_data, BabyBear8* d_data, BabyBear8* r_data, uint32_t HalfScale) {
    uint32_t batch_idx = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear8* eq_data_batch = eq_data + batch_idx * HalfScale;
    BabyBear8* d_data_batch = d_data + batch_idx * HalfScale * 2;
    BabyBear8 r = r_data[batch_idx];

    for(size_t i = tid_in_batch; i < HalfScale; i += tnum_in_batch){
        if(HalfScale == 1){
          d_data_batch[i] = r;
          d_data_batch[i + HalfScale] = Utils::from_poly_coeffs(1) - r;
        }
        else{
          BabyBear8 eq_r = eq_data_batch[i] * r;
          d_data_batch[i] = eq_r;
          d_data_batch[i + HalfScale] = eq_data_batch[i] - eq_r;
        }
    }
}


template<uint32_t LOG_Scale, uint32_t Batches>
void eq_gpu(BabyBear8* eq_data_gpu,  BabyBear8* d_data_gpu, BabyBear8* r_data_gpu) {
    uint32_t Scale = 1 << LOG_Scale;
    uint32_t HalfScale = Scale / 2;
    uint32_t Threads = HalfScale > 128 ? 128 : HalfScale;
    uint32_t Blocks= 1024;
    uint32_t Blocks_pre_Batch = Blocks / Batches;

    dim3 grid_dim(Blocks_pre_Batch, Batches);
    dim3 block_dim(Threads);

    eq_gpu_kernel<<<grid_dim, block_dim>>>(eq_data_gpu, d_data_gpu, r_data_gpu, HalfScale);
    CUDA_CALL(cudaDeviceSynchronize());
}


template<uint32_t LOG_Scale, uint32_t Batches>
void eq_full_l2(const BabyBear8 r_cpu[LOG_Scale][Batches], BabyBear8* eq_data_1, BabyBear8* eq_data_2) {
  const uint32_t Scale = 1 << LOG_Scale;
  const uint32_t LOG_Scale_GPU = LOG_Scale > 12 ? 12 : LOG_Scale;
  const uint32_t Scale_GPU = 1 << LOG_Scale_GPU;
  const uint32_t Fsize = sizeof(BabyBear8);

  // extend r data
  uint8_t r_data_ex[LOG_Scale][Batches][2 * Fsize * Fsize];
  uint8_t ir_data_ex[LOG_Scale][Batches][2 * Fsize * Fsize];
  // for(size_t i=0; i<LOG_Scale; i++){  
  //   for(size_t j=0; j < Batches; j++){
  //     Utils::extend(r_cpu[i][j], r_data_ex[i][j]);
  //     Utils::extend(Utils::from_poly_coeffs(1) - r_cpu[i][j], ir_data_ex[i][j]);
  //   }
  // }

  BabyBear8* r_data_gpu;
  CUDA_CALL(cudaMalloc(&r_data_gpu, LOG_Scale * sizeof(BabyBear8) * Batches));
  CUDA_CALL(cudaMemcpy(r_data_gpu, r_cpu, LOG_Scale * sizeof(BabyBear8) * Batches, cudaMemcpyHostToDevice));

  uint8_t* r_data_ex_gpu;
  uint8_t* ir_data_ex_gpu;
  CUDA_CALL(cudaMalloc(&r_data_ex_gpu,  sizeof(uint8_t) * Fsize * Fsize * 2 * Batches * LOG_Scale));
  CUDA_CALL(cudaMalloc(&ir_data_ex_gpu,  sizeof(uint8_t) * Fsize * Fsize * 2 * Batches * LOG_Scale));
  CUDA_CALL(cudaMemcpy(r_data_ex_gpu, r_data_ex, sizeof(uint8_t) * 2 * Fsize * Fsize * Batches * LOG_Scale, cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(ir_data_ex_gpu, ir_data_ex, sizeof(uint8_t) * 2 * Fsize * Fsize * Batches * LOG_Scale, cudaMemcpyHostToDevice));

  // gpu execution 
  [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    (
        [&] {
            constexpr uint32_t C_LOG_Scale = Is + 1; 
            constexpr uint32_t S_Is = Is;
            BabyBear8* eq_1 = (S_Is % 2 == 0) ? eq_data_1 : eq_data_2;
            BabyBear8* eq_2 = (S_Is % 2 == 1) ? eq_data_2 : eq_data_1;
            eq_gpu<C_LOG_Scale, Batches>(eq_1, eq_2, r_data_gpu + Batches * (C_LOG_Scale - 1));

        }(), ... 
    );
  }(std::make_index_sequence<LOG_Scale_GPU>{});

  if(LOG_Scale > LOG_Scale_GPU){
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    (
        [&] {
            constexpr uint32_t C_LOG_Scale = LOG_Scale_GPU + Is + 1; 
            constexpr uint32_t S_Is = Is + LOG_Scale_GPU;
            BabyBear8* eq_1 = (S_Is % 2 == 0) ? eq_data_1 : eq_data_2;
            BabyBear8* eq_2 = (S_Is % 2 == 1) ? eq_data_2 : eq_data_1;
            uint64_t r_offset = ((C_LOG_Scale - 1) * Batches) * 2 * Fsize * Fsize;
            eq_tensor<C_LOG_Scale, Batches>(eq_1, eq_2, r_data_ex_gpu + r_offset, ir_data_ex_gpu + r_offset);
        }(), ... 
    );
    }(std::make_index_sequence<LOG_Scale - LOG_Scale_GPU>{});
  }

}



template<uint32_t LOG_Scale, uint32_t Pre_LOG_Scale, uint32_t Batches>
void eq_full_l1(const BabyBear8 r_cpu[LOG_Scale - Pre_LOG_Scale][Batches], BabyBear8* eq_data_1, BabyBear8* eq_data_2, BabyBear8* pre_eq_data) {
  const uint32_t Scale = 1 << LOG_Scale;
  const uint32_t Fsize = sizeof(BabyBear8);

  // extend r data
  uint8_t r_data_ex[LOG_Scale - Pre_LOG_Scale][Batches][2 * Fsize * Fsize];
  uint8_t ir_data_ex[LOG_Scale - Pre_LOG_Scale][Batches][2 * Fsize * Fsize];
  // for(size_t i=0; i<LOG_Scale - Pre_LOG_Scale; i++){  
  //   for(size_t j=0; j < Batches; j++){
  //     Utils::extend(r_cpu[i][j], r_data_ex[i][j]);
  //     Utils::extend(Utils::from_poly_coeffs(1) - r_cpu[i][j], ir_data_ex[i][j]);
  //   }
  // }

  BabyBear8* r_data_gpu;
  CUDA_CALL(cudaMalloc(&r_data_gpu, (LOG_Scale - Pre_LOG_Scale) * sizeof(BabyBear8) * Batches));
  CUDA_CALL(cudaMemcpy(r_data_gpu, r_cpu, (LOG_Scale - Pre_LOG_Scale) * sizeof(BabyBear8) * Batches, cudaMemcpyHostToDevice));

  uint8_t* r_data_ex_gpu;
  uint8_t* ir_data_ex_gpu;
  CUDA_CALL(cudaMalloc(&r_data_ex_gpu,  sizeof(uint8_t) * Fsize * Fsize * 2 * Batches * (LOG_Scale - Pre_LOG_Scale)));
  CUDA_CALL(cudaMalloc(&ir_data_ex_gpu,  sizeof(uint8_t) * Fsize * Fsize * 2 * Batches * (LOG_Scale - Pre_LOG_Scale)));
  CUDA_CALL(cudaMemcpy(r_data_ex_gpu, r_data_ex, sizeof(uint8_t) * 2 * Fsize * Fsize * Batches * (LOG_Scale - Pre_LOG_Scale), cudaMemcpyHostToDevice));
  CUDA_CALL(cudaMemcpy(ir_data_ex_gpu, ir_data_ex, sizeof(uint8_t) * 2 * Fsize * Fsize * Batches * (LOG_Scale - Pre_LOG_Scale), cudaMemcpyHostToDevice));

  [&]<std::size_t... Is>(std::index_sequence<Is...>) {
  (
      [&] {
          constexpr uint32_t C_LOG_Scale = Pre_LOG_Scale + Is + 1;
          constexpr uint32_t S_Is = Is;
          BabyBear8* eq_1 = (S_Is % 2 == 0) ? eq_data_1 : eq_data_2;
          BabyBear8* eq_2 = (S_Is % 2 == 1) ? eq_data_2 : eq_data_1;
          uint64_t r_offset = ((C_LOG_Scale - Pre_LOG_Scale - 1) * Batches) * 2 * Fsize * Fsize;
          if (S_Is == 0){
            eq_tensor<C_LOG_Scale, Batches>(pre_eq_data, eq_2, r_data_ex_gpu + r_offset, ir_data_ex_gpu + r_offset);
          }
          else {
            eq_tensor<C_LOG_Scale, Batches>(eq_1, eq_2, r_data_ex_gpu + r_offset, ir_data_ex_gpu + r_offset);
          }
      }(), ... 
  );
  }(std::make_index_sequence<LOG_Scale - Pre_LOG_Scale>{});

}

#endif