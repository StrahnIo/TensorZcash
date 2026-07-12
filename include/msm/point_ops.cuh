#pragma once

#include "msm/config.h"

namespace msm {

__global__ void batch_add_kernel(const point_t* __restrict__ a,
                                  const point_t* __restrict__ b,
                                  point_t* __restrict__ c,
                                  int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

__global__ void batch_to_affine_kernel(const point_t* __restrict__ a,
                                        affine_t* __restrict__ c,
                                        int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = point_t::to_affine(a[i]);
    }
}

} // namespace msm
