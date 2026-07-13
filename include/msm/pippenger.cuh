#pragma once

#include "msm/config.h"
#include "msm/point_ops.cuh"

#include <cub/cub.cuh>

namespace msm {

static constexpr int NUM_BUCKETS = 1 << WINDOW_SIZE;

// ========================================================================
// Kernel 1: extract window digits from scalars
// ========================================================================

__global__ void extract_window_kernel(
    const scalar_t* __restrict__ scalars,
    uint32_t* __restrict__ bucket_ids,
    int* __restrict__ point_ids,
    int window_k,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t w = scalars[i].get_scalar_digit(window_k * WINDOW_SIZE, WINDOW_SIZE);
    bucket_ids[i] = w;
    point_ids[i]  = i;
}

// ========================================================================
// Kernel 2: segmented bucket accumulation (after CUB radix sort)
//
// After sorting by bucket_id, entries with the same bucket_id are
// contiguous. The first thread in each segment sums all points in
// that segment and writes to buckets[bid] exactly once — no atomics.
// ========================================================================

__global__ void segmented_bucket_accumulate_kernel(
    const uint32_t* __restrict__ sorted_bucket_ids,
    const int* __restrict__ sorted_point_ids,
    const affine_t* __restrict__ points,
    point_t* __restrict__ buckets,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    uint32_t bid = sorted_bucket_ids[i];
    if (bid == 0) return;

    bool is_start = (i == 0) || (sorted_bucket_ids[i - 1] != bid);

    if (is_start) {
        point_t sum = point_t::from_affine(points[sorted_point_ids[i]]);
        int j = i + 1;
        while (j < n && sorted_bucket_ids[j] == bid) {
            sum = sum + point_t::from_affine(points[sorted_point_ids[j]]);
            ++j;
        }
        buckets[bid] = sum;
    }
}

// ========================================================================
// Kernel 3: bucket reduction — R_k = Σ_{j=1}^{2^c-1} j·bucket[j]
// ========================================================================

__global__ void bucket_reduce_kernel(
    const point_t* __restrict__ buckets,
    point_t* __restrict__ result)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        point_t acc = point_t::zero();
        point_t sum = point_t::zero();
        for (int j = NUM_BUCKETS - 1; j >= 1; --j) {
            if (!point_t::is_zero(buckets[j])) {
                acc = acc + buckets[j];
            }
            sum = sum + acc;
        }
        *result = sum;
    }
}

// ========================================================================
// Kernel 4: window combination
// ========================================================================

__global__ void window_combine_kernel(
    const point_t* __restrict__ window_results,
    point_t* __restrict__ final_result,
    int num_windows)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        point_t result = window_results[num_windows - 1];
        for (int k = num_windows - 2; k >= 0; --k) {
            for (int b = 0; b < WINDOW_SIZE; ++b) {
                result = result + result;
            }
            result = result + window_results[k];
        }
        *final_result = result;
    }
}

// ========================================================================
// Host-side launcher
// ========================================================================

struct PippengerResources {
    uint32_t* d_bucket_ids     = nullptr;
    int*       d_point_ids      = nullptr;
    uint32_t* d_sorted_bids    = nullptr;
    int*       d_sorted_ids    = nullptr;
    point_t*  d_buckets        = nullptr;
    point_t*  d_window_results = nullptr;
    point_t*  d_final          = nullptr;
    void*      d_cub_temp      = nullptr;
    size_t     cub_temp_bytes  = 0;
    int capacity = 0;

    void allocate(int n) {
        if (capacity >= n) return;
        free();
        CUDA_CALL(cudaMalloc(&d_bucket_ids,     n * sizeof(uint32_t)));
        CUDA_CALL(cudaMalloc(&d_point_ids,      n * sizeof(int)));
        CUDA_CALL(cudaMalloc(&d_sorted_bids,    n * sizeof(uint32_t)));
        CUDA_CALL(cudaMalloc(&d_sorted_ids,     n * sizeof(int)));
        CUDA_CALL(cudaMalloc(&d_buckets,        NUM_BUCKETS * sizeof(point_t)));
        CUDA_CALL(cudaMalloc(&d_window_results, NUM_WINDOWS * sizeof(point_t)));
        CUDA_CALL(cudaMalloc(&d_final,          sizeof(point_t)));

        cub::DeviceRadixSort::SortPairs(
            nullptr, cub_temp_bytes,
            d_bucket_ids, d_sorted_bids,
            d_point_ids, d_sorted_ids,
            n);
        CUDA_CALL(cudaMalloc(&d_cub_temp, cub_temp_bytes));
        capacity = n;
    }

    void free() {
        #define FREE(ptr) do { if (ptr) { cudaFree(ptr); ptr = nullptr; } } while(0)
        FREE(d_bucket_ids); FREE(d_point_ids);
        FREE(d_sorted_bids); FREE(d_sorted_ids);
        FREE(d_buckets); FREE(d_window_results); FREE(d_final);
        FREE(d_cub_temp);
        #undef FREE
        capacity = 0;
    }

    ~PippengerResources() { free(); }

    point_t run(const scalar_t* d_scalars,
                const affine_t* d_points,
                int n)
    {
        allocate(n);
        int block = 256;
        int grid  = (n + block - 1) / block;

        for (int k = 0; k < NUM_WINDOWS; ++k) {
            CUDA_CALL(cudaMemset(d_buckets, 0, NUM_BUCKETS * sizeof(point_t)));

            extract_window_kernel<<<grid, block>>>(
                d_scalars, d_bucket_ids, d_point_ids, k, n);
            CUDA_CALL(cudaGetLastError());

            cub::DeviceRadixSort::SortPairs(
                d_cub_temp, cub_temp_bytes,
                d_bucket_ids, d_sorted_bids,
                d_point_ids, d_sorted_ids,
                n);
            CUDA_CALL(cudaGetLastError());

            segmented_bucket_accumulate_kernel<<<grid, block>>>(
                d_sorted_bids, d_sorted_ids, d_points, d_buckets, n);
            CUDA_CALL(cudaGetLastError());

            bucket_reduce_kernel<<<1, 32>>>(
                d_buckets, &d_window_results[k]);
            CUDA_CALL(cudaGetLastError());
        }

        window_combine_kernel<<<1, 32>>>(
            d_window_results, d_final, NUM_WINDOWS);
        CUDA_CALL(cudaGetLastError());

        point_t h_result;
        CUDA_CALL(cudaMemcpy(&h_result, d_final, sizeof(point_t),
                             cudaMemcpyDeviceToHost));
        return h_result;
    }
};

} // namespace msm
