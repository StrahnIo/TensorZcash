#ifndef __FMUL_H__
#define __FMUL_H__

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


__global__ void v_mul_gpu_kernel(BabyBear8* f_data, BabyBear8* d_data, uint32_t Scale) {
    uint32_t batch_idx = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear8* f_data_batch = f_data + batch_idx * Scale * 2;
    BabyBear8* d_data_batch = d_data + batch_idx * Scale;

    for(size_t i = tid_in_batch; i < Scale; i += tnum_in_batch){
      d_data_batch[i] = f_data_batch[i] * f_data_batch[i + Scale];
    }
}

template<uint32_t LOG_Scale, uint32_t Batches>
void v_mul_gpu(BabyBear8* f_data_gpu,  BabyBear8* d_data_gpu) {
    uint32_t Scale = 1 << LOG_Scale;
    uint32_t Threads = Scale > 128 ? 128 : Scale;
    uint32_t Blocks= 1024;
    uint32_t Blocks_pre_Batch = Blocks / Batches;

    dim3 grid_dim(Blocks_pre_Batch, Batches);
    dim3 block_dim(Threads);

    v_mul_gpu_kernel<<<grid_dim, block_dim>>>(f_data_gpu, d_data_gpu, Scale);
    CUDA_CALL(cudaDeviceSynchronize());
}


__global__ void fgr_mul_gpu_kernel(BabyBear* f1_data, BabyBear* f2_data, BabyBear* g1_data, BabyBear* g2_data, BabyBear8* v0_data, BabyBear8* v1_data, BabyBear8* r_data, uint32_t Scale) {
    uint32_t batch_idx = blockIdx.y;
    uint32_t tid_in_batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tnum_in_batch = gridDim.x * blockDim.x;

    BabyBear* f1_data_batch = f1_data + batch_idx * Scale;
    BabyBear* f2_data_batch = f2_data + batch_idx * Scale;
    BabyBear* g1_data_batch = g1_data + batch_idx * Scale;
    BabyBear* g2_data_batch = g2_data + batch_idx * Scale;
    
    BabyBear8* v0_data_batch = v0_data + batch_idx * Scale;
    BabyBear8* v1_data_batch = v1_data + batch_idx * Scale;

    for(size_t i = tid_in_batch; i < Scale / 2; i += tnum_in_batch){
      v0_data_batch[i] = Utils::add(Utils::mul(r_data[batch_idx], f2_data_batch[i]), f1_data_batch[i]);
      v1_data_batch[i] = Utils::add(Utils::mul(r_data[batch_idx], g2_data_batch[i]), g1_data_batch[i]);
    }

    for(size_t i = tid_in_batch; i < Scale / 2; i += tnum_in_batch){
      v0_data_batch[i + Scale / 2] = Utils::add(Utils::mul(r_data[batch_idx], f2_data_batch[i + Scale / 2]), f1_data_batch[i + Scale / 2]);
      v1_data_batch[i + Scale / 2] = Utils::add(Utils::mul(r_data[batch_idx], g2_data_batch[i + Scale / 2]), g1_data_batch[i + Scale / 2]);
    }
}

template<uint32_t LOG_Scale, uint32_t Batches>
void fgr_mul_gpu(BabyBear* f1_data_gpu, BabyBear* f2_data_gpu, BabyBear* g1_data_gpu, BabyBear* g2_data_gpu, BabyBear8* v0_data_gpu, BabyBear8* v1_data_gpu, BabyBear8* r_data_gpu) {
    uint32_t Scale = 1 << LOG_Scale;
    uint32_t Threads = Scale > 128 ? 128 : Scale;
    uint32_t Blocks= 1024;
    uint32_t Blocks_pre_Batch = Blocks / Batches;

    dim3 grid_dim(Blocks_pre_Batch, Batches);
    dim3 block_dim(Threads);

    fgr_mul_gpu_kernel<<<grid_dim, block_dim>>>(f1_data_gpu, f2_data_gpu, g1_data_gpu, g2_data_gpu, v0_data_gpu, v1_data_gpu, r_data_gpu, Scale);
    CUDA_CALL(cudaDeviceSynchronize());
}

#endif