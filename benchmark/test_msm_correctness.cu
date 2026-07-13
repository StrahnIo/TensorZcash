#include "msm/runner.cuh"
#include "timer.h"

#include <cstdio>
#include <cstdlib>

using namespace msm;

int main() {
    PippengerRunner runner;

    // Test at increasing sizes
    int test_sizes[] = {4, 8, 16, 32, 64, 128, 256, 512, 1024};
    int num_tests = sizeof(test_sizes) / sizeof(test_sizes[0]);

    bool all_ok = true;
    for (int t = 0; t < num_tests; ++t) {
        int n = test_sizes[t];
        printf("Testing MSM at n=%d ... ", n);
        fflush(stdout);

        GpuTimer timer;
        timer.start();
        auto result = runner.run_test(n);
        timer.stop();

        if (result.ok) {
            printf("PASS (%.3f ms)\n", timer.elapsed_ms());
        } else {
            printf("FAIL (%.3f ms)\n", timer.elapsed_ms());
            all_ok = false;
            break;
        }
    }

    printf("\n%s\n", all_ok ? "All correctness tests PASSED." : "Some tests FAILED!");
    return all_ok ? 0 : 1;
}
