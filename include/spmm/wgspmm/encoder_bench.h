#pragma once

#include <cuda.h>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/fast_math.h>
#include <driver_types.h>
#include <cstdint>
#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/numeric/arithmetic_tuple.hpp>
#include <cute/numeric/numeric_types.hpp>
#include "expander.h"
#include "spmm/wgspmm/mma_utils.h"
#include "spmm/wgspmm/scheduler.h"
#include "spmm/wgspmm/tma_utils.h"
#include "spmm/wgspmm/wgmma_utils.h"
#include "utils/basic_utils.h"

template <typename F, uint32_t N, uint32_t stages, uint32_t multicast,
          bool use_mma>
struct ExpanderShrinkConfig {
  // static constexpr uint32_t SHAPE_M = m;
  // static constexpr uint32_t SHAPE_N = n;
  // static constexpr uint32_t SHAPE_K = k;

  static constexpr uint32_t FSIZE =
      F::TLC * sizeof(uint32_t);  // Adjust to F::TLC * 4
  static constexpr uint32_t B =
      128;  // Batch size, too much will drain smem, need to ensure FSIZE * B >= BLOCK_N (in bench)
  static constexpr uint32_t R_IN_DEG = 64;  // Expander graph rhs in-degreee

  static constexpr uint32_t BLOCK_M = FSIZE;
  static constexpr uint32_t BLOCK_N =
      N;  // must be 128 due to 128B Swizzle + smem alignment
  static constexpr uint32_t BLOCK_K = R_IN_DEG;
  static constexpr uint32_t GRID_N = (FSIZE * B);
  // static constexpr uint32_t TMA_STORE_STRIDE = 256;  // requirement: <=256

  static constexpr CUtensorMapSwizzle SWIZZLE_A = CUtensorMapSwizzle::
      CU_TENSOR_MAP_SWIZZLE_64B;  // should match BLOCK_M (FSIZE)
  static constexpr CUtensorMapSwizzle SWIZZLE_B =
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B;  // should match BLOCK_N

  static constexpr uint32_t MMA_M =
      use_mma
          ? 16
          : BLOCK_M;  // mma within a block, need to fit mma instruction requirement
  static constexpr uint32_t MMA_N = use_mma ? 8 : BLOCK_N;
  static constexpr uint32_t MMA_K = use_mma ? 32 : 32;
  static constexpr bool kUseMMA = use_mma;

  static constexpr uint32_t kNumStages =
      stages;  // number of stages to process a grid
  static constexpr uint32_t kNumTMAMulticast = multicast;

  static constexpr uint32_t kFullKOfAllStages =
      kNumStages * BLOCK_N;  // how many N can be processed through all stages
  static constexpr uint32_t kNumIterations = ceil_div(
      GRID_N,
      kFullKOfAllStages);  // how many iterations per grid. An iteration is a full pipeline through all stages.

  // Divided by 64 because there are 64 computing threads
  // This just needs to be enough for each thread to hold total / 64 elements.
  static constexpr uint32_t kNumAccum = BLOCK_M * BLOCK_N / 64;

  static constexpr uint32_t SMEM_A_SIZE_DATA =
      BLOCK_M * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_A_SIZE_INDICES = BLOCK_K * sizeof(int);
  static constexpr uint32_t SMEM_B_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

  // Pad to at least 1024 to ensure 128B swizzle is correct
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#swizzle-pattern-pointer-offset-computation
  //
  // One can otherwise utilize the index relation formula to calculate the swizzle column index
  static constexpr uint32_t SMEM_A_SIZE =
      SMEM_A_SIZE_DATA + std::max(1024u, SMEM_A_SIZE_INDICES);
  static constexpr uint32_t SMEM_B_SIZE = kNumStages * SMEM_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_D_SIZE =
      GRID_N *
      sizeof(
          uint8_t);  // bench: only store GRID_N uint8 elements per thread block
  static constexpr uint32_t SMEM_BARRIER_SIZE =
      kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE =
      SMEM_A_SIZE + SMEM_B_SIZE + SMEM_D_SIZE + SMEM_BARRIER_SIZE;

  static_assert(SMEM_SIZE <= 232448);  // for H100

  // static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_M, BLOCK_M);
  // static constexpr uint32_t GRID_DIM_Y = ceil_div(SHAPE_N, GRID_N);
  // static constexpr uint32_t GRID_DIM_X = 1;
  // static constexpr uint32_t GRID_DIM_Y =
  // ceil_div(SHAPE_N, GRID_N);  // only split through K

  static constexpr uint32_t kNumTMAThreads =
      32;  // only 1 thread needed to drive the TMA
  static constexpr uint32_t kNumComputeThreads = 64;
  static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;

  static_assert(BLOCK_N % 128 == 0);
  static_assert(GRID_N >= kFullKOfAllStages && GRID_N % kFullKOfAllStages == 0);
  static_assert(GRID_N / BLOCK_N <= 256);
  // static_assert(GRID_N % TMA_STORE_STRIDE == 0);
  // static_assert(SHAPE_N % 8 == 0);
  // static_assert(SHAPE_M >= BLOCK_M && SHAPE_M % BLOCK_M == 0);
  // static_assert(SHAPE_N >= BLOCK_N && SHAPE_N % BLOCK_N == 0);
  // static_assert(SHAPE_K >= BLOCK_K && SHAPE_K % BLOCK_K == 0);
  // static_assert(SHAPE_M % (BLOCK_M * kNumTMAMulticast) == 0 &&
  //               GRID_DIM_X * GRID_DIM_Y % kNumTMAMulticast == 0);
};

template <typename F, uint32_t N, uint32_t stages, uint32_t multicast,
          bool use_mma>
struct ExpanderExpandConfig {
  // static constexpr uint32_t SHAPE_M = m;
  // static constexpr uint32_t SHAPE_N = n;
  // static constexpr uint32_t SHAPE_K = k;

  static constexpr uint32_t FSIZE =
      F::TLC * sizeof(uint32_t);  // Adjust to F::TLC * 4
  static constexpr uint32_t B =
      128;  // Batch size, too much will drain smem, need to ensure FSIZE * B >= BLOCK_N (in bench)
  static constexpr uint32_t R_IN_DEG = 64;  // Expander graph rhs in-degreee

  static constexpr uint32_t BLOCK_M = FSIZE;
  static constexpr uint32_t BLOCK_N =
      N;  // must be 128 due to 128B Swizzle + smem alignment
  static constexpr uint32_t BLOCK_K = R_IN_DEG;
  static constexpr uint32_t GRID_N = (FSIZE * B);
  // static constexpr uint32_t TMA_STORE_STRIDE = 256;  // requirement: <=256

  static constexpr CUtensorMapSwizzle SWIZZLE_A = CUtensorMapSwizzle::
      CU_TENSOR_MAP_SWIZZLE_64B;  // should match BLOCK_M (FSIZE)
  static constexpr CUtensorMapSwizzle SWIZZLE_B =
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B;  // should match BLOCK_N

  static constexpr uint32_t MMA_M =
      use_mma
          ? 16
          : BLOCK_M;  // mma within a block, need to fit mma instruction requirement
  static constexpr uint32_t MMA_N = use_mma ? 8 : BLOCK_N;
  static constexpr uint32_t MMA_K = use_mma ? 32 : 32;
  static constexpr bool kUseMMA = use_mma;

  static constexpr uint32_t kNumStages =
      stages;  // number of stages to process a grid
  static constexpr uint32_t kNumTMAMulticast = multicast;

  static constexpr uint32_t kFullKOfAllStages =
      kNumStages * BLOCK_N;  // how many N can be processed through all stages
  static constexpr uint32_t kNumIterations = ceil_div(
      GRID_N,
      kFullKOfAllStages);  // how many iterations per grid. An iteration is a full pipeline through all stages.

  // Divided by 64 because there are 64 computing threads
  // This just needs to be enough for each thread to hold total / 64 elements.
  static constexpr uint32_t kNumAccum = BLOCK_M * BLOCK_N / 64;

  static constexpr uint32_t SMEM_A_SIZE_DATA =
      BLOCK_M * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_A_SIZE_INDICES = BLOCK_K * sizeof(int);
  static constexpr uint32_t SMEM_B_SIZE_PER_STAGE =
      BLOCK_N * BLOCK_K * sizeof(uint8_t);
  static constexpr uint32_t SMEM_BARRIER_SIZE_PER_STAGE = 2 * sizeof(uint64_t);

  // Pad to at least 1024 to ensure 128B swizzle is correct
  // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#swizzle-pattern-pointer-offset-computation
  //
  // One can otherwise utilize the index relation formula to calculate the swizzle column index
  static constexpr uint32_t SMEM_A_SIZE =
      SMEM_A_SIZE_DATA + std::max(1024u, SMEM_A_SIZE_INDICES);
  static constexpr uint32_t SMEM_B_SIZE = kNumStages * SMEM_B_SIZE_PER_STAGE;
  static constexpr uint32_t SMEM_D_SIZE =
      GRID_N *
      sizeof(
          uint8_t);  // bench: only store GRID_N uint8 elements per thread block
  static constexpr uint32_t SMEM_BARRIER_SIZE =
      kNumStages * SMEM_BARRIER_SIZE_PER_STAGE;

  static constexpr uint32_t SMEM_SIZE =
      SMEM_A_SIZE + SMEM_B_SIZE + SMEM_D_SIZE + SMEM_BARRIER_SIZE;

  static_assert(SMEM_SIZE <= 232448);  // for H100

  // static constexpr uint32_t GRID_DIM_X = ceil_div(SHAPE_M, BLOCK_M);
  // static constexpr uint32_t GRID_DIM_Y = ceil_div(SHAPE_N, GRID_N);
  // static constexpr uint32_t GRID_DIM_X = 1;
  // static constexpr uint32_t GRID_DIM_Y =
  // ceil_div(SHAPE_N, GRID_N);  // only split through K

  static constexpr uint32_t kNumTMAThreads =
      32;  // only 1 thread needed to drive the TMA
  static constexpr uint32_t kNumComputeThreads = 64;
  static constexpr uint32_t kNumComputeWarps = kNumComputeThreads / 32;

  static_assert(BLOCK_N % 128 == 0);
  static_assert(GRID_N >= kFullKOfAllStages && GRID_N % kFullKOfAllStages == 0);
  static_assert(GRID_N / BLOCK_N <= 256);
  // static_assert(GRID_N % TMA_STORE_STRIDE == 0);
  // static_assert(SHAPE_N % 8 == 0);
  // static_assert(SHAPE_M >= BLOCK_M && SHAPE_M % BLOCK_M == 0);
  // static_assert(SHAPE_N >= BLOCK_N && SHAPE_N % BLOCK_N == 0);
  // static_assert(SHAPE_K >= BLOCK_K && SHAPE_K % BLOCK_K == 0);
  // static_assert(SHAPE_M % (BLOCK_M * kNumTMAMulticast) == 0 &&
  //               GRID_DIM_X * GRID_DIM_Y % kNumTMAMulticast == 0);
};

template <typename Config>
__global__ void wgspmm_kernel(
    const __grid_constant__ CUtensorMap tensor_map_a,
    const __grid_constant__ CUtensorMap tensor_map_a_indices,
    const __grid_constant__ CUtensorMap tensor_map_b,
    const __grid_constant__ CUtensorMap tensor_map_d) {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;

  const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
  const uint32_t lane_idx = get_lane_id();

  const uint32_t x_grid_idx = blockIdx.x;  // rows
  const uint32_t y_grid_idx = blockIdx.y;  // columns

  // Prefetch TMA descriptors at very beginning
  if (threadIdx.x == Config::kNumComputeThreads) {
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_a_indices));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_b));
    cute::prefetch_tma_descriptor(
        reinterpret_cast<cute::TmaDescriptor const*>(&tensor_map_d));
  }
  __syncwarp();

  // smem buffer [__A__ (block M x block K), __A_indices__ (4 * block K), __B (block K x block N x stages)__, __D (GRID_N)__, full barrier (#stage), empty barrier (#stage)]
  extern __shared__ __align__(1024) uint8_t smem_buffer[];
  static_assert(Config::SMEM_D_SIZE % 1024 == 0);

  uint8_t* smem_a = smem_buffer;
  int* smem_a_indices =
      reinterpret_cast<int*>(smem_buffer + Config::SMEM_A_SIZE_DATA);
  uint8_t* smem_b[Config::kNumStages];
  uint8_t* smem_d = (smem_buffer + Config::SMEM_A_SIZE + Config::SMEM_B_SIZE);
  Barrier*
      full_barriers[Config::kNumStages];  // used to signal TMA load is done
  Barrier* empty_barriers
      [Config::
           kNumStages];  // used to signal computation is done, so TMA can reuse it

// Fill shared memory pointers
#pragma unroll
  for (int i = 0; i < Config::kNumStages; i++) {
    smem_b[i] = reinterpret_cast<uint8_t*>(smem_buffer + Config::SMEM_A_SIZE +
                                           i * Config::SMEM_B_SIZE_PER_STAGE);
  }

  // Fill barriers
  auto barrier =
      reinterpret_cast<Barrier*>(smem_buffer + Config::SMEM_A_SIZE +
                                 Config::SMEM_B_SIZE + Config::SMEM_D_SIZE);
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
      full_barriers[i]->init(
          1);  // only 1 thread (from 1 warp) needs to nofify full_barrier
      empty_barriers[i]->init(
          Config::kNumTMAMulticast * Config::kNumComputeThreads /
          32);  // all warps (kNumComputeThreads / 32) need to notify waiter to wake it
    }
    // after init, the barriers are in stage 0 and only when they receive the # of notifies
    // they want, the stage will flip.
    cutlass::arch::fence_view_async_shared();
    (Config::kNumTMAMulticast > 1) ? cutlass::arch::fence_barrier_init()
                                   : void();
  }
  (Config::kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

  // For pipeline unrolling
  struct DivisibleK {};
  struct NotDivisibleK {};
  auto launch_n_iterations = [](const auto& func) {
    if constexpr (Config::GRID_N % Config::kFullKOfAllStages == 0) {
      // #pragma unroll
      for (int n_iter = 0; n_iter < Config::kNumIterations; ++n_iter)
        func(n_iter, DivisibleK{});
    } else {
      // #pragma unroll
      for (int n_iter = 0; n_iter < Config::kNumIterations - 1; ++n_iter)
        func(n_iter, DivisibleK{});
      func(Config::kNumIterations - 1, NotDivisibleK{});
    }
  };

  if (threadIdx.x >= Config::kNumComputeThreads) {
    // TMA warp, only one thread needs to issue the TMA instruction
    if (threadIdx.x ==
        Config::kNumComputeThreads) {  // this selects the first TMA thread
      __shared__ uint64_t full_barrier_a;
      Barrier* full_barrier_ap = reinterpret_cast<Barrier*>(&full_barrier_a);
      full_barrier_ap->init(1);
      // TMA fetch from weights (D x (BLOCK_M x BLOCK_K))
      //
      // row major to read from (BLOCK_M x BLOCK_K)
      tma_copy(&tensor_map_a, reinterpret_cast<uint64_t*>(full_barrier_ap),
               smem_a,
               0,                              // x coord start
               x_grid_idx * (Config::BLOCK_M)  // y coord start
      );
      tma_copy(
          &tensor_map_a_indices, reinterpret_cast<uint64_t*>(full_barrier_ap),
          smem_a_indices,  // Or smem_buffer directly if smem_a == smem_buffer
          0,               // x coord start
          x_grid_idx       // y coord start
      );
      full_barrier_ap->arrive_and_expect_tx(Config::SMEM_A_SIZE_DATA +
                                            Config::SMEM_A_SIZE_INDICES);
      // wait for TMA load to finish and ensure SMEM_A_SIZE bytes are read
      full_barrier_ap->wait(0);

      // launch a pipeline
      launch_n_iterations([&](int n_iter, auto type) {
        constexpr bool kHasDivisibleStages =
            std::is_same_v<decltype(type), DivisibleK>;
        constexpr int kNumInnerStages =
            kHasDivisibleStages ? Config::kNumStages
                                : (Config::GRID_N % Config::kFullKOfAllStages) /
                                      Config::BLOCK_N;
        static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
        for (uint32_t s = 0; s < kNumInnerStages; s++) {
          // At the 1st iteration, wait 1 -> wait for 1 to finish == wait till stage to be 0
          // since the stage is already 0, it does not wait.
          // Then, at iteration 2, the wait is actually triggered, wait til the stage is 1.
          // This is needed as computation is going on.
          empty_barriers[s]->wait((n_iter + 1) & 1);

          auto& full_barrier = *full_barriers[s];
          int n_block_idx = n_iter * Config::kNumStages + s;

          // load corresponding rows from tensor_map_b (row major)
          uint32_t tx_bytes = 0;
          for (int r = 0; r < Config::BLOCK_K; ++r) {
            int index = smem_a_indices[r];
            if (index == -1) {  // padded indices
              break;
            }

            // tensor_map_b: Row Major, Q * (FSIZE x B)
            //
            // smem should be set to 1 x BLOCK_N for this tensor map
            tma_copy<Config::kNumTMAMulticast>(
                &tensor_map_b, reinterpret_cast<uint64_t*>(&full_barrier),
                smem_b[s] + (r * Config::BLOCK_N),
                (n_block_idx +
                 y_grid_idx * (Config::GRID_N / Config::BLOCK_N)) *
                    Config::BLOCK_N,
                index);

            tx_bytes += Config::BLOCK_N;
          }

          // Notify the full barrier the load is finished and ensure tx_bytes are read
          // tma_copy tells the barrier how much bytes of the data is read.
          full_barrier.arrive_and_expect_tx(tx_bytes);
        }

// Wait unaligned cases
#pragma unroll
        // simply clear the wait and announce arrive as there are no data to be read due to unalignment
        for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
          empty_barriers[s]->wait((n_iter + 1) & 1);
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
  } else {
    // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
    const auto math_wg_idx =
        __shfl_sync(0xffffffff, threadIdx.x / Config::kNumComputeThreads, 0);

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

    launch_n_iterations([&](int n_iter, auto type) {
      constexpr bool kHasDivisibleStages =
          std::is_same_v<decltype(type), DivisibleK>;
      constexpr int kNumInnerStages =
          kHasDivisibleStages
              ? Config::kNumStages
              : (Config::GRID_N % Config::kFullKOfAllStages) / Config::BLOCK_N;
      static_assert(kNumInnerStages != 0, "Invalid number of inner stages");

#pragma unroll
      for (int s = 0; s < kNumInnerStages; s++) {
        // wait for full barrier stage: 0 -> 1
        full_barriers[s]->wait(n_iter & 1);

        if constexpr (Config::kUseMMA) {
          // as each stage tiles along the N dimension, we need to reset accum in every stage
          uint32_t accum[Config::kNumAccum] = {};

          auto load_a = [&](auto m, auto k) -> uint32_t {
            auto a_u32_base = reinterpret_cast<const uint32_t*>(smem_a);
            // Physical row-major byte base for (m, k)
            auto offset = m * Config::BLOCK_K + k;

            return load_smem_swizzle<uint32_t, Config::SWIZZLE_A>(a_u32_base,
                                                                  offset / 4);
          };

          auto load_b = [&](auto k, auto n) -> uint32_t {
            auto b_u32_base = reinterpret_cast<const uint32_t*>(smem_b[s]);
            // Physical row-major byte base for (k, n)
            auto offset = k * Config::BLOCK_N + n;

            return load_smem_swizzle<uint32_t, Config::SWIZZLE_B>(b_u32_base,
                                                                  offset / 4);
          };

// no iteration for BLOCK_M because BLOCK_M is fully tiled by MMA_M (16) with compute thread = 64 (2 warps)
#pragma unroll
          for (int iter_k = 0; iter_k < Config::BLOCK_K / Config::MMA_K;
               iter_k++) {
            // why like this: see
            // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html?highlight=mma#warp-level-matrix-fragment-mma-16832
            //
            // The doc explains how one should load data into the register.
            //
            // Note: all threads in one warp perform this 16x8x32 matmul.
            // So, for example, T0 is responsible to load 4 elements in A matrix.
            uint32_t a00, a01, a10, a11;
            {
              int warp_m = warp_idx;
              int groupID = lane_idx >> 2;
              int threadID_in_group = lane_idx % 4;
              int m_base = warp_m * 16;
              int k_base = iter_k * 32;
              int lane_m = groupID;
              int lane_k = threadID_in_group * 4;

              int m = m_base + lane_m;
              int k = k_base + lane_k;

              a00 = load_a(m + 0, k + 0);
              a10 = load_a(m + 8, k + 0);
              a01 = load_a(m + 0, k + 16);
              a11 = load_a(m + 8, k + 16);
            }

            for (int iter_n = 0; iter_n < Config::BLOCK_N / Config::MMA_N;
                 iter_n++) {

              uint32_t b0, b1;
              {
                int n_base = iter_n * 8;
                int k_base = iter_k * 32;

                int lane_id = lane_idx;
                int half = lane_id / 16;                     // 0-1
                int group_id = lane_id & 0x3;                // 0-7 for n_local
                int thread_in_group = (lane_id >> 2) & 0x3;  // 0-3

                /*
                Thread Grouping

                K0: T0        T16
                K1: T4        T20
                K2: T8        T24
                K3: T12       T28
                K4: T1        T17
                K5: T5        T21
                K6: T9        T25
                K7: T13       T29
                ...
                K16: T0        T16
                K17: T4        T20
                K18: T8        T24
                K19: T12       T28

                The grouping is a flattened version of how threads should keep fragments. As T0 reads four elements,
                ideally, it should group with the owner of these four elements and exchange data with them to reconstruct
                b0, b1.
                */
                int n = n_base + half * 4;
                int k = k_base + group_id * 4 + thread_in_group;
                uint32_t brow0 = load_b(k, n);
                uint32_t brow1 = load_b(k + 16, n);

                b0 = brow0;
                b1 = brow1;

                // uint32_t read0 = __byte_perm(
                //     brow0, brow1, 0x0040);  // A = 0-8 bits of brow0 and brow1
                // uint32_t read1 = __byte_perm(
                //     brow0, brow1, 0x0051);  // B = 8-16 bits of brow0 and brow1
                // uint32_t read2 = __byte_perm(
                //     brow0, brow1, 0x0062);  // C = 16-24 bits of brow0 and brow1
                // uint32_t read3 = __byte_perm(
                //     brow0, brow1, 0x0073);  // D = 24-32 bits of brow0 and brow1

                // /*
                // Order of sending:
                // T0: 0 1 2 3
                // T1: 3 0 1 2
                // T2: 2 3 0 1
                // T3: 1 2 3 0

                // In this order, to get the required element. The source lane of each thread shall be the following:
                // T0: 0 1 2 3
                // T1: 3 0 1 2
                // T2: 2 3 0 1
                // T3: 1 2 3 0

                // We also need to restore the correct order of elements after receival:
                // T0: 0 1 2 3
                // T1: 1 2 3 0
                // T2: 2 3 0 1
                // T3: 3 0 1 2
                // */
                // uint32_t send0, send1, send2, send3;
                // if (thread_in_group == 0) {
                //   send0 = read0;
                //   send1 = read1;
                //   send2 = read2;
                //   send3 = read3;
                // } else if (thread_in_group == 1) {
                //   send0 = read3;
                //   send1 = read0;
                //   send2 = read1;
                //   send3 = read2;
                // } else if (thread_in_group == 2) {
                //   send0 = read2;
                //   send1 = read3;
                //   send2 = read0;
                //   send3 = read1;
                // } else if (thread_in_group == 3) {
                //   send0 = read1;
                //   send1 = read2;
                //   send2 = read3;
                //   send3 = read0;
                // }

                // int src_lane_base = half * 16 + group_id;
                // int start = 4 - thread_in_group;

                // uint32_t v0 = __shfl_sync(0xffffffff, send0,
                //                           src_lane_base + (start % 4) * 4);
                // uint32_t v1 = __shfl_sync(
                //     0xffffffff, send1, src_lane_base + ((start + 1) % 4) * 4);
                // uint32_t v2 = __shfl_sync(
                //     0xffffffff, send2, src_lane_base + ((start + 2) % 4) * 4);
                // uint32_t v3 = __shfl_sync(
                //     0xffffffff, send3, src_lane_base + ((start + 3) % 4) * 4);

                // uint32_t recv0, recv1, recv2, recv3;
                // if (thread_in_group == 0) {
                //   recv0 = v0;
                //   recv1 = v1;
                //   recv2 = v2;
                //   recv3 = v3;
                // } else if (thread_in_group == 1) {
                //   recv0 = v1;
                //   recv1 = v2;
                //   recv2 = v3;
                //   recv3 = v0;
                // } else if (thread_in_group == 2) {
                //   recv0 = v2;
                //   recv1 = v3;
                //   recv2 = v0;
                //   recv3 = v1;
                // } else if (thread_in_group == 3) {
                //   recv0 = v3;
                //   recv1 = v0;
                //   recv2 = v1;
                //   recv3 = v2;
                // }

                // uint32_t t00, t01, t10,
                //     t11;  // 00 lower half of b0, 01 higher half of b0, ...
                // t00 = __byte_perm(recv0, recv1, 0x0040) & 0xffff;
                // t01 = __byte_perm(recv2, recv3, 0x0040) & 0xffff;
                // t10 = __byte_perm(recv0, recv1, 0x0051) & 0xffff;
                // t11 = __byte_perm(recv2, recv3, 0x0051) & 0xffff;

                // b0 = (t01 << 16) | t00;
                // b1 = (t11 << 16) | t10;
              }

              // mma
              uint32_t& accum0 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 0]);
              uint32_t& accum1 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 1]);
              uint32_t& accum2 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 2]);
              uint32_t& accum3 =
                  reinterpret_cast<uint32_t&>(accum[iter_n * 4 + 3]);

              SM80_16x8x32_S32U8U8S32_ROWCOL::fma(
                  accum0, accum1, accum2, accum3, a00, a10, a01, a11, b0, b1,
                  accum0, accum1, accum2, accum3);
            }
          }

          // write from accum to smem_d using STSM
          static_assert(Config::kNumAccum % 4 == 0,
                        "Invalid STSM x2 vectorization");

          int n_block_idx = n_iter * Config::kNumStages + s;
          uint8_t* smem_d_offset = smem_d + n_block_idx * Config::BLOCK_N;

#pragma unroll
          for (auto i = 0; i < Config::kNumAccum / 4; ++i) {
            // smem_d
            int m_base = warp_idx * 16;
            int n_base = i * 8;
            int groupID = lane_idx >> 2;
            int threadID_in_group = lane_idx % 4;

            // bench: only write one line (BLOCK_N elements)
            if (m_base == 0 && groupID == 0) {
              smem_d_offset[(m_base + groupID) * Config::BLOCK_N + n_base +
                            (threadID_in_group * 2) + 0] = accum[i * 4 + 0];
              smem_d_offset[(m_base + groupID) * Config::BLOCK_N + n_base +
                            (threadID_in_group * 2) + 1] = accum[i * 4 + 1];
              // This part is different from the previous 2 because this layout
              // https://docs.nvidia.com/cuda/parallel-thread-execution/index.html?highlight=mma#mma-16832-c
              //
              // accum[3] and accum[4] corresponds to the result of the mat separated by 8 rows apart
              // smem_d_offset[(m_base + groupID + 8) * Config::BLOCK_N + n_base +
              //               (threadID_in_group * 2) + 0] = accum[i * 4 + 2];
              // smem_d_offset[(m_base + groupID + 8) * Config::BLOCK_N + n_base +
              //               (threadID_in_group * 2) + 1] = accum[i * 4 + 3];
            }
          }
        }

        // one thread in each warp will notify the empty barrier that the computation is done
        empty_barrier_arrive(s);
      }

// Wait unaligned cases
#pragma unroll
      for (uint32_t s = kNumInnerStages; s < Config::kNumStages; ++s) {
        full_barriers[s]->wait(n_iter & 1);
        empty_barrier_arrive(s);
      }
    });

    cute::tma_store_fence();
    cutlass::arch::NamedBarrier(Config::kNumComputeThreads).sync();

    // Use TMA store to write back to global memory
    //
    // smem_d is the final result for the grid as the result matrix is tiled by BLOCK_M x BLOCK_N
    //
    // TODO:
    // 1. Without reduction, smem_d actually stores extra amount of results: it is of dim
    // FSIZE x (FSIZE x GRID_N), but what we want is (FSIZE x GRID_N). This is achieved after
    // reduction.
    if (threadIdx.x == 0) {
      constexpr int rows_per_block =
          (Config::GRID_N /
           Config::BLOCK_N);  // bench: only store GRID_N elements
      cute::SM90_TMA_STORE_2D::copy(
          &tensor_map_d, smem_d, 0,
          (x_grid_idx * gridDim.y + y_grid_idx) * rows_per_block);
      cute::tma_store_arrive();
      cute::tma_store_wait<0>();
    }
    __syncwarp();
  }
}

template <typename Config, typename F>
void wgspmm(const BipartiteExpander<F>& G_dev, uint8_t* dense2_gpu,
            uint8_t* output_gpu, uint32_t batch_size) {
  // m should be # RHS nodes, k1 should be FSIZE x 64 (RHS in-degree), k2 shoule be # LHS nodes, n should be (FSIZE x Batch Size)
  uint32_t m = G_dev.num_right();
  uint32_t k = G_dev.max_rhs_degree();
  uint32_t m1 = m * Config::FSIZE;
  uint32_t k1 = k;
  uint32_t k2 = G_dev.num_left();
  uint32_t n = Config::FSIZE * batch_size;

  // tensor map
  auto tma_a_desc = make_2d_tma_desc(
      reinterpret_cast<uint8_t*>(G_dev.d_weights), Layout::RowMajor, m1, k1,
      Config::BLOCK_M, Config::BLOCK_K,
      Config::SWIZZLE_A);  // m x k row major
  auto tma_a_indices_desc = make_2d_tma_desc(
      G_dev.d_indices, Layout::RowMajor, m, k, 1, Config::BLOCK_K,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);
  auto tma_b_desc = make_2d_tma_desc(
      dense2_gpu, Layout::RowMajor, k2, n, 1, Config::BLOCK_N,
      // because of the use of 128B swizzle, box dim (smem row/col) must <=128,
      // https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#table-swizzle-pattern-properties-and-requirements
      Config::
          SWIZZLE_B);  // as we do sparse read, smem dim must be set to 1 x BLOCK_N

  // bench: only store GRID_N elements per thread block
  auto tma_d_desc = make_2d_tma_desc(
      output_gpu, Layout::RowMajor, m * n / Config::BLOCK_N, Config::BLOCK_N,
      Config::GRID_N /
          Config::
              BLOCK_N,  // ensure <=256,  BLOCK_M * GRID_N for now, but GRID_N only after reduction
      Config::BLOCK_N,
      // Even without swizzle, cuda driver does not permit setting up a box dim > 256
      // https://docs.nvidia.com/cuda/archive/12.6.3/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE);

  assert(G_dev.nnz() == m * k);
  assert(k == Config::BLOCK_K);
  assert(n >= Config::GRID_N && n % GRID_N == 0);

  // each row in different block, split in N dim as well
  dim3 grid_dim(m, n / Config::GRID_N);
  dim3 block_dim(Config::kNumTMAThreads + Config::kNumComputeThreads);

  auto kernel = wgspmm_kernel<Config>;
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
  attr.val.clusterDim = {Config::kNumTMAMulticast, 1, 1};
  config.attrs = &attr;
  config.numAttrs = 1;

  // Launch
  CUDA_CALL(cudaLaunchKernelEx(&config, kernel, tma_a_desc, tma_a_indices_desc,
                               tma_b_desc, tma_d_desc));
  CUDA_CALL(cudaDeviceSynchronize());
}