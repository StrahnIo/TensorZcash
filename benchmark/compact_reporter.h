#ifndef __BENCHMARK_COMPACT_REPORTER_H__
#define __BENCHMARK_COMPACT_REPORTER_H__

#include <benchmark/benchmark.h>

#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Drop-in replacement for benchmark::ConsoleReporter that omits the CPU
// column (and any counter literally named "batches").  Wire it up via:
//
//   int main(int argc, char** argv) {
//     benchmark::Initialize(&argc, argv);
//     if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
//     CompactReporter reporter;
//     benchmark::RunSpecifiedBenchmarks(&reporter);
//     benchmark::Shutdown();
//     return 0;
//   }
//
// instead of BENCHMARK_MAIN().
class CompactReporter : public benchmark::BenchmarkReporter {
 public:
  bool ReportContext(const Context& /*context*/) override { return true; }

  void ReportRuns(const std::vector<Run>& reports) override {
    std::ostream& out = GetOutputStream();

    for (const auto& run : reports) {
      // Filter the counter map once so the header (printed before the first
      // data row) and the rows agree on which columns we render.
      std::vector<std::pair<std::string, double>> visible_counters;
      visible_counters.reserve(run.counters.size());
      for (const auto& kv : run.counters) {
        if (kv.first == "batches") continue;
        visible_counters.emplace_back(kv.first, kv.second.value);
      }

      // Print header on first row, and again whenever the visible counter
      // set changes (e.g. correctness rows have no counters but the perf
      // sweep does — without this, perf-row counter columns would show up
      // unlabeled).
      std::string sig;
      for (const auto& kv : visible_counters) { sig += kv.first; sig += '|'; }
      if (!header_ever_printed_ || sig != last_header_sig_) {
        out << std::left  << std::setw(72) << "Benchmark"
            << std::right << std::setw(14) << "Time"
            << std::setw(13) << "Iterations";
        for (const auto& kv : visible_counters) {
          out << std::setw(20) << kv.first;
        }
        out << "\n";
        out << std::string(72 + 14 + 13 + 20 * visible_counters.size(), '-') << "\n";
        last_header_sig_      = sig;
        header_ever_printed_  = true;
      }

      out << std::left << std::setw(72) << run.benchmark_name();

      if (run.skipped != benchmark::internal::NotSkipped) {
        out << "  " << (run.skipped == benchmark::internal::SkippedWithError
                            ? "ERROR: "
                            : "SKIPPED: ")
            << run.skip_message << "\n";
        continue;
      }

      // Per-iteration real time, in the unit declared by the benchmark
      // (Unit(kMillisecond) → time_unit == kMillisecond → ms here).
      double time_value = run.GetAdjustedRealTime();
      const char* unit = "ns";
      switch (run.time_unit) {
        case benchmark::kNanosecond:  unit = "ns"; break;
        case benchmark::kMicrosecond: unit = "us"; break;
        case benchmark::kMillisecond: unit = "ms"; break;
        case benchmark::kSecond:      unit = "s";  break;
      }
      char tbuf[32];
      std::snprintf(tbuf, sizeof(tbuf), "%.3f %s", time_value, unit);
      out << std::right << std::setw(14) << tbuf
          << std::setw(13) << static_cast<long long>(run.iterations);

      for (const auto& kv : visible_counters) {
        char buf[32];
        if (kv.first == "bytes_per_second") {
          double rate = kv.second;
          if (rate >= (1ULL << 40)) {
            std::snprintf(buf, sizeof(buf), "%.3fTi/s", rate / double(1ULL << 40));
          } else if (rate >= (1ULL << 30)) {
            std::snprintf(buf, sizeof(buf), "%.3fGi/s", rate / double(1ULL << 30));
          } else if (rate >= (1ULL << 20)) {
            std::snprintf(buf, sizeof(buf), "%.3fMi/s", rate / double(1ULL << 20));
          } else {
            std::snprintf(buf, sizeof(buf), "%.0f", rate);
          }
        } else {
          // Round whole numbers; fall back to %g for non-integer counters.
          if (kv.second == static_cast<double>(static_cast<long long>(kv.second))) {
            std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(kv.second));
          } else {
            std::snprintf(buf, sizeof(buf), "%g", kv.second);
          }
        }
        out << std::setw(20) << buf;
      }
      if (!run.report_label.empty()) out << "  " << run.report_label;
      out << "\n";
    }
  }

 private:
  std::string last_header_sig_;
  bool        header_ever_printed_ = false;
};

#endif  // __BENCHMARK_COMPACT_REPORTER_H__
