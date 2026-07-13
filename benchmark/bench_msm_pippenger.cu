#include "msm/runner.cuh"
#include "timer.h"

#include <benchmark/benchmark.h>

#include <cstdio>

#include "compact_reporter.h"

using namespace msm;

template <int LogN>
static void BM_PippengerMSM(benchmark::State& state) {
    constexpr int N = 1 << LogN;

    // Generate test data
    scalar_t* h_scalars = new scalar_t[N];
    affine_t* h_points  = new affine_t[N];
    generate_random_scalars(h_scalars, N);
    generate_random_affine_points(h_points, N);

    // Upload to GPU
    GpuResources data;
    data.upload(h_scalars, h_points, N);
    delete[] h_scalars;
    delete[] h_points;

    PippengerResources pip;
    pip.allocate(N);

    // Warmup
    {
        point_t _ = pip.run(data.d_scalars, data.d_points, N);
        (void)_;
    }

    for (auto _ : state) {
        GpuTimer timer;
        timer.start();
        point_t result = pip.run(data.d_scalars, data.d_points, N);
        timer.stop();
        state.SetIterationTime(timer.elapsed_ms() / 1000.0);
        benchmark::DoNotOptimize(result);
    }

    state.SetItemsProcessed(int64_t(state.iterations()) * N);
    state.counters["log_N"] = static_cast<double>(LogN);
}

#define REGISTER_MSM(LogN)                                                                      \
    BENCHMARK_TEMPLATE(BM_PippengerMSM, LogN)                                                   \
        ->UseManualTime()                                                                       \
        ->Iterations(5)                                                                         \
        ->Unit(benchmark::kMillisecond)

REGISTER_MSM(12);
REGISTER_MSM(14);
REGISTER_MSM(16);
REGISTER_MSM(18);
REGISTER_MSM(20);

int main(int argc, char** argv) {
    benchmark::Initialize(&argc, argv);
    if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
    CompactReporter reporter;
    benchmark::RunSpecifiedBenchmarks(&reporter);
    benchmark::Shutdown();
    return 0;
}
