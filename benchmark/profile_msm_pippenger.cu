// Detailed per-stage MSM profiler.  Reports timing for each of the
// NUM_WINDOWS Pippenger stages individually — useful for identifying where
// the baseline spends its time before we start optimizing with WGMMA.

#include "msm/runner.cuh"
#include "timer.h"

#include <cstdio>
#include <numeric>

using namespace msm;

struct StageTiming {
    float extract_ms;
    float sort_ms;
    float accumulate_ms;
    float reduce_ms;
    float total_ms;
};

static StageTiming profile_stages(const scalar_t* d_scalars,
                                   const affine_t* d_points,
                                   int n,
                                   PippengerResources& pip) {
    int block = 256;
    int grid  = (n + block - 1) / block;

    // Pre-clear buckets and locks
    CUDA_CALL(cudaMemset(pip.d_buckets, 0, NUM_BUCKETS * sizeof(point_t)));

    float total_extract = 0, total_sort = 0, total_accum = 0, total_reduce = 0;

    for (int k = 0; k < NUM_WINDOWS; ++k) {
        GpuTimer t;

        // Step 1: extract window
        t.start();
        extract_window_kernel<<<grid, block>>>(
            d_scalars, pip.d_bucket_ids, pip.d_point_ids, k, n);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaDeviceSynchronize());
        t.stop();
        total_extract += t.elapsed_ms();

        // Step 2: CUB radix sort
        t.start();
        cub::DeviceRadixSort::SortPairs(
            pip.d_cub_temp, pip.cub_temp_bytes,
            pip.d_bucket_ids, pip.d_sorted_bids,
            pip.d_point_ids, pip.d_sorted_ids, n);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaDeviceSynchronize());
        t.stop();
        total_sort += t.elapsed_ms();

        // Step 3: segmented bucket accumulation
        t.start();
        segmented_bucket_accumulate_kernel<<<grid, block>>>(
            pip.d_sorted_bids, pip.d_sorted_ids, d_points, pip.d_buckets, n);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaDeviceSynchronize());
        t.stop();
        total_accum += t.elapsed_ms();

        // Step 4: bucket reduction
        t.start();
        bucket_reduce_kernel<<<1, 32>>>(pip.d_buckets, &pip.d_window_results[k]);
        CUDA_CALL(cudaGetError());
        CUDA_CALL(cudaDeviceSynchronize());
        t.stop();
        total_reduce += t.elapsed_ms();

        // Clear buckets for next window
        if (k + 1 < NUM_WINDOWS) {
            CUDA_CALL(cudaMemset(pip.d_buckets, 0, NUM_BUCKETS * sizeof(point_t)));
        }
    }

    // Window combination (negligible)
    GpuTimer t;
    t.start();
    window_combine_kernel<<<1, 32>>>(pip.d_window_results, pip.d_final, NUM_WINDOWS);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());
    t.stop();
    float combine_ms = t.elapsed_ms();

    float total = total_extract + total_sort + total_accum + total_reduce + combine_ms;

    return {total_extract, total_sort, total_accum, total_reduce, total};
}

int main(int argc, char** argv) {
    int log_n = 18;
    if (argc > 1) log_n = atoi(argv[1]);
    int n = 1 << log_n;

    printf("=== Pippenger MSM Profile ===\n");
    printf("n = 2^%d = %d points\n", log_n, n);
    printf("Window size = %d, NUM_WINDOWS = %d\n\n", WINDOW_SIZE, NUM_WINDOWS);

    // Generate data
    scalar_t* h_scalars = new scalar_t[n];
    affine_t* h_points  = new affine_t[n];
    generate_random_scalars(h_scalars, n);
    generate_random_affine_points(h_points, n);

    GpuResources data;
    data.upload(h_scalars, h_points, n);
    delete[] h_scalars;
    delete[] h_points;

    PippengerResources pip;
    pip.allocate(n);

    // Warmup
    {
        point_t _ = pip.run(data.d_scalars, data.d_points, n);
        (void)_;
    }

    // Profile
    const int TRIALS = 5;
    float extract_avg = 0, sort_avg = 0, accum_avg = 0, reduce_avg = 0, total_avg = 0;

    for (int t = 0; t < TRIALS; ++t) {
        auto s = profile_stages(data.d_scalars, data.d_points, n, pip);
        extract_avg += s.extract_ms;
        sort_avg    += s.sort_ms;
        accum_avg   += s.accumulate_ms;
        reduce_avg  += s.reduce_ms;
        total_avg   += s.total_ms;
    }
    extract_avg /= TRIALS;
    sort_avg    /= TRIALS;
    accum_avg   /= TRIALS;
    reduce_avg  /= TRIALS;
    total_avg   /= TRIALS;

    printf("Stage breakdown (avg of %d runs):\n", TRIALS);
    printf("  Extract window digits:  %9.3f ms (%5.1f%%)\n", extract_avg, 100 * extract_avg / total_avg);
    printf("  CUB radix sort:         %9.3f ms (%5.1f%%)\n", sort_avg,    100 * sort_avg / total_avg);
    printf("  Bucket accumulation:    %9.3f ms (%5.1f%%)\n", accum_avg,   100 * accum_avg / total_avg);
    printf("  Bucket reduction:       %9.3f ms (%5.1f%%)\n", reduce_avg,  100 * reduce_avg / total_avg);
    printf("  (window combine):       %9.3f ms\n", total_avg - extract_avg - sort_avg - accum_avg - reduce_avg);
    printf("  -----------------------------------------\n");
    printf("  TOTAL:                  %9.3f ms\n", total_avg);
    printf("  Throughput:             %9.3f points/ms\n", (double)n / total_avg);

    return 0;
}
