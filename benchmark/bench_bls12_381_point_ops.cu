#include "msm/config.h"
#include "msm/point_ops.cuh"
#include "timer.h"

#include <benchmark/benchmark.h>

#include <cstdio>
#include <random>

#include "compact_reporter.h"

using namespace msm;

static void generate_random_points(point_t* h_points, int n) {
    for (int i = 0; i < n; ++i) {
        h_points[i] = point_t::rand_host();
    }
}

static int next_pow2(int n) {
    int v = 1;
    while (v < n) v <<= 1;
    return v;
}

template <int LogN>
static void BM_BatchAdd(benchmark::State& state) {
    constexpr int N = 1 << LogN;

    point_t *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CALL(cudaMalloc(&d_a, N * sizeof(point_t)));
    CUDA_CALL(cudaMalloc(&d_b, N * sizeof(point_t)));
    CUDA_CALL(cudaMalloc(&d_c, N * sizeof(point_t)));

    point_t* h_a = new point_t[N];
    point_t* h_b = new point_t[N];
    generate_random_points(h_a, N);
    generate_random_points(h_b, N);

    CUDA_CALL(cudaMemcpy(d_a, h_a, N * sizeof(point_t), cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(d_b, h_b, N * sizeof(point_t), cudaMemcpyHostToDevice));

    int block = 256;
    int grid  = (N + block - 1) / block;

    // warmup
    batch_add_kernel<<<grid, block>>>(d_a, d_b, d_c, N);
    CUDA_CALL(cudaDeviceSynchronize());

    for (auto _ : state) {
        GpuTimer timer;
        timer.start();
        batch_add_kernel<<<grid, block>>>(d_a, d_b, d_c, N);
        timer.stop();
        state.SetIterationTime(timer.elapsed_ms() / 1000.0);
    }

    CUDA_CALL(cudaFree(d_a));
    CUDA_CALL(cudaFree(d_b));
    CUDA_CALL(cudaFree(d_c));
    delete[] h_a;
    delete[] h_b;

    state.SetItemsProcessed(int64_t(state.iterations()) * N);
    state.counters["log_N"] = static_cast<double>(LogN);
}

template <int LogN>
static void BM_BatchToAffine(benchmark::State& state) {
    constexpr int N = 1 << LogN;

    point_t* d_a = nullptr;
    affine_t* d_c = nullptr;
    CUDA_CALL(cudaMalloc(&d_a, N * sizeof(point_t)));
    CUDA_CALL(cudaMalloc(&d_c, N * sizeof(affine_t)));

    point_t* h_a = new point_t[N];
    generate_random_points(h_a, N);

    CUDA_CALL(cudaMemcpy(d_a, h_a, N * sizeof(point_t), cudaMemcpyHostToDevice));

    int block = 256;
    int grid  = (N + block - 1) / block;

    // warmup
    batch_to_affine_kernel<<<grid, block>>>(d_a, d_c, N);
    CUDA_CALL(cudaDeviceSynchronize());

    for (auto _ : state) {
        GpuTimer timer;
        timer.start();
        batch_to_affine_kernel<<<grid, block>>>(d_a, d_c, N);
        timer.stop();
        state.SetIterationTime(timer.elapsed_ms() / 1000.0);
    }

    CUDA_CALL(cudaFree(d_a));
    CUDA_CALL(cudaFree(d_c));
    delete[] h_a;

    state.SetItemsProcessed(int64_t(state.iterations()) * N);
    state.counters["log_N"] = static_cast<double>(LogN);
}

#define REGISTER_BENCH(LogN)                                                                    \
    BENCHMARK_TEMPLATE(BM_BatchAdd, LogN)                                                       \
        ->UseManualTime()                                                                       \
        ->Iterations(5)                                                                         \
        ->Unit(benchmark::kMillisecond);                                                         \
    BENCHMARK_TEMPLATE(BM_BatchToAffine, LogN)                                                  \
        ->UseManualTime()                                                                       \
        ->Iterations(5)                                                                         \
        ->Unit(benchmark::kMillisecond)

REGISTER_BENCH(16);
REGISTER_BENCH(18);
REGISTER_BENCH(20);

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    CompactReporter reporter;
    benchmark::RunSpecifiedBenchmarks(&reporter);
    benchmark::Shutdown();
    return 0;
}
