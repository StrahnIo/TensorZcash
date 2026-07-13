#pragma once

#include "msm/config.h"

#include <vector>
#include <random>

namespace msm {

// ========================================================================
// Host-side random data generation
// ========================================================================

static void generate_random_scalars(scalar_t* out, int n) {
    for (int i = 0; i < n; ++i)
        out[i] = scalar_t::rand_host();
}

static void generate_random_affine_points(affine_t* out, int n) {
    for (int i = 0; i < n; ++i) {
        point_t proj = point_t::rand_host();
        out[i] = point_t::to_affine(proj);
    }
}

// ========================================================================
// Naive CPU MSM for correctness validation
// ========================================================================

static point_t naive_msm_cpu(const scalar_t* scalars,
                              const affine_t* points,
                              int n) {
    point_t result = point_t::zero();
    for (int i = 0; i < n; ++i) {
        point_t term = scalars[i] * point_t::from_affine(points[i]);
        result = result + term;
    }
    return result;
}

// ========================================================================
// GPU memory management
// ========================================================================

struct GpuResources {
    scalar_t* d_scalars = nullptr;
    affine_t* d_points  = nullptr;
    point_t*  d_result  = nullptr;
    int capacity = 0;

    void allocate(int n) {
        if (capacity >= n) return;
        free();
        CUDA_CALL(cudaMalloc(&d_scalars, n * sizeof(scalar_t)));
        CUDA_CALL(cudaMalloc(&d_points,  n * sizeof(affine_t)));
        CUDA_CALL(cudaMalloc(&d_result,  sizeof(point_t)));
        capacity = n;
    }

    void upload(const scalar_t* scalars, const affine_t* points, int n) {
        allocate(n);
        CUDA_CALL(cudaMemcpy(d_scalars, scalars, n * sizeof(scalar_t),
                             cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(d_points,  points,  n * sizeof(affine_t),
                             cudaMemcpyHostToDevice));
    }

    point_t download_result() {
        point_t h_result;
        CUDA_CALL(cudaMemcpy(&h_result, d_result, sizeof(point_t),
                             cudaMemcpyDeviceToHost));
        return h_result;
    }

    void free() {
        if (d_scalars) { cudaFree(d_scalars); d_scalars = nullptr; }
        if (d_points)  { cudaFree(d_points);  d_points  = nullptr; }
        if (d_result)  { cudaFree(d_result);  d_result  = nullptr; }
        capacity = 0;
    }

    ~GpuResources() { free(); }
};

} // namespace msm
