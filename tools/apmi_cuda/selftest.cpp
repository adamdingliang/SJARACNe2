#include "apmi_cuda.h"
#include "apmi_trace.h"
#include "apmi.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using apmi_cuda::Mapping;
using apmi_cuda::Pair;
using apmi_cuda::Precision;
using apmi_cuda::Result;
using apmi_cuda::Scratch;
using apmi_cuda::Status;

struct TestConfig
{
   const char* name;
   Mapping mapping;
   Precision precision;
   Scratch scratch;
   int threads;
   std::size_t tilePairs;
};

struct TestStats
{
   std::size_t compared = 0;
   std::size_t overflows = 0;
   std::size_t cutoffChecks = 0;
   std::size_t fixedCutoffDifferences = 0;
   std::size_t nearCutoffDifferences = 0;
   double maxAbsError = 0.0;
};

bool retained(double score, double cutoff)
{
   return score >= cutoff && score != 0.0;
}

void requirePair(bool condition, const char* problem, const TestConfig& config,
                 int n, int limit, std::size_t index)
{
   if (!condition)
      throw std::runtime_error(std::string(config.name) + ": " + problem +
                               " (n=" + std::to_string(n) +
                               ", Npar=" + std::to_string(limit) +
                               ", pair " + std::to_string(index) + ")");
}

Result cpuScore(const std::vector<int>& ranks, int n, int limit, const Pair& pair,
                AdaptivePartitionWorkspace& workspace)
{
   Result result{};
   try
   {
      result.score = computeAdaptivePartitionMI(
         ranks.data() + static_cast<std::size_t>(pair.x) * n,
         ranks.data() + static_cast<std::size_t>(pair.y) * n,
         n, limit, workspace, &result.peak);
      result.status = std::isfinite(result.score) ? Status::ok : Status::nonfinite;
   }
   catch (const std::string& error)
   {
      if (error != "Exceeded npar limit!")
         throw std::runtime_error(error);
      result.status = Status::overflow;
   }
   result.trace = apmi_cuda::cpu_trace;
   return result;
}

void checkPairs(const std::vector<int>& ranks, int n, int limit,
                const std::vector<Pair>& pairs, const TestConfig& config, TestStats& stats)
{
   std::vector<Result> gpu;
   // The odd tile length and tiny grid force both within-launch and cross-tile
   // workspace reuse, including a short final tile.
   apmi_cuda::scoreGpu(ranks, n, limit, pairs, 1, config.threads, config.tilePairs,
                      true, gpu, config.mapping, config.precision, config.scratch);
   if (gpu.size() != pairs.size())
      throw std::runtime_error("GPU result count differs from the pair count");

   AdaptivePartitionWorkspace workspace;
   workspace.initialize(n, limit);
   for (std::size_t i = 0; i < pairs.size(); ++i)
   {
      const Result cpu = cpuScore(ranks, n, limit, pairs[i], workspace);
      const auto require = [&](bool condition, const char* what) {
         requirePair(condition, what, config, n, limit, i);
      };
      require(cpu.status == gpu[i].status, "Status mismatch");
      require(cpu.peak == gpu[i].peak, "Peak Npar mismatch");
      require(cpu.trace == gpu[i].trace, "Partition trace mismatch");

      ++stats.compared;
      if (cpu.status == Status::overflow)
      {
         ++stats.overflows;
         continue;
      }
      require(cpu.status == Status::ok && std::isfinite(gpu[i].score), "Unexpected invalid score");
      const bool fp32 = config.precision == Precision::fp32;
      const double absError = std::abs(cpu.score - gpu[i].score);
      // This looser guard detects implementation errors in the FP32 fixture;
      // individual edge decisions still require comparison to the FP64 reference.
      const double tolerance = fp32 ? 2e-4 : 1e-12;
      require(absError <= tolerance * (1.0 + std::abs(cpu.score)), "Score outside fixture error bound");
      stats.maxAbsError = std::max(stats.maxAbsError, absError);

      for (double cutoff : {0.01, 0.05, 0.1, 0.2, 0.5})
      {
         const bool changed = retained(cpu.score, cutoff) != retained(gpu[i].score, cutoff);
         require(fp32 || !changed, "FP64 fixed cutoff decision mismatch");
         stats.fixedCutoffDifferences += changed;
         ++stats.cutoffChecks;
      }

      // Log and accumulation rounding can change decisions at deliberately
      // exact or adjacent cutoffs even when the score passes tolerance.
      for (double cutoff : {std::nextafter(cpu.score, -std::numeric_limits<double>::infinity()),
                            cpu.score,
                            std::nextafter(cpu.score, std::numeric_limits<double>::infinity())})
         if (retained(cpu.score, cutoff) != retained(gpu[i].score, cutoff))
            ++stats.nearCutoffDifferences;
   }
}

std::vector<int> rankFixtures(int n)
{
   std::vector<int> identity(n);
   std::iota(identity.begin(), identity.end(), 1);
   std::vector<int> inverted(identity.rbegin(), identity.rend());
   std::vector<int> independent = identity;
   std::mt19937 engine(34);
   std::shuffle(independent.begin(), independent.end(), engine);
   std::vector<int> mixed = identity;
   if (n >= 8)
   {
      std::swap(mixed[0], mixed[n - 1]);
      std::swap(mixed[1], mixed[n - 2]);
   }
   std::vector<int> nonlinear = identity;
   // Sort observations by distance from the center, breaking ties by ordinal.
   std::vector<int> order = identity;
   std::stable_sort(order.begin(), order.end(), [n](int left, int right) {
      return std::abs(2 * left - n - 1) < std::abs(2 * right - n - 1);
   });
   for (int rank = 0; rank < n; ++rank)
      nonlinear[order[rank] - 1] = rank + 1;

   std::vector<int> ranks = identity;
   for (const auto* row : {&inverted, &independent, &mixed, &nonlinear})
      ranks.insert(ranks.end(), row->begin(), row->end());
   return ranks;
}

std::vector<int> exactSplitBoundaryRanks()
{
   // In the first root child, 40 observations have child counts (3,10,12,15).
   // Its split statistic is exactly 7.8 and the strict test must stop there.
   const int n = 120;
   std::vector<int> ranks(2 * n);
   std::iota(ranks.begin(), ranks.begin() + n, 1);
   int xPosition[] = {0, 30};
   int nextY[] = {1, 31};
   const int count[] = {3, 10, 12, 15};
   for (int q = 0; q < 4; ++q)
      for (int i = 0; i < count[q]; ++i)
         ranks[n + xPosition[q / 2]++] = nextY[q % 2]++;

   int crossedY = 61;
   for (int i = 0; i < 60; ++i)
      if (ranks[n + i] == 0)
         ranks[n + i] = crossedY++;
   int upperX = 60;
   for (int y = 1; y <= n; ++y)
      if (std::find(ranks.begin() + n, ranks.begin() + n + 60, y) == ranks.begin() + n + 60)
         ranks[n + upperX++] = y;
   return ranks;
}
}

int main()
{
   try
   {
      const std::vector<Pair> reusePairs{
         {0, 0}, {0, 1}, {0, 2}, {0, 2}, {0, 3}, {0, 4}, {0, 0}, {3, 2},
         {1, 3}, {0, 2}, {0, 4}, {0, 0}, {0, 3}, {0, 0}, {3, 1}, {0, 2},
         {1, 4}, {0, 0}, {2, 1}, {0, 2}, {0, 4}, {0, 1}, {0, 0}
      };
      // n=6/Npar=1: identity pushes two children and overflows, while the
      // mixed pair has only immediate leaves. Positions 0 and 3 share a worker.
      const std::vector<int> overflowRanks{1, 2, 3, 4, 5, 6, 1, 4, 5, 2, 3, 6};
      const std::vector<Pair> overflowPairs{{0, 0}, {0, 1}, {0, 1}, {0, 1},
                                            {0, 0}, {0, 1}, {0, 1}, {0, 1}};
      auto subwarp4OverflowPairs = overflowPairs;
      // The group that overflows on pair zero must successfully reuse its
      // scratch on pair eight, then reuse it again in the next tile.
      subwarp4OverflowPairs.insert(subwarp4OverflowPairs.end(), 4, Pair{0, 1});
      const TestConfig configs[]{
         {"thread fp64 global", Mapping::thread, Precision::fp64, Scratch::global, 3, 7},
         {"thread fp32 global", Mapping::thread, Precision::fp32, Scratch::global, 3, 7},
         // A tile of 11 pairs lets three of the eight teams take a second
         // stride. The other teams finish before those collectives execute.
         {"subwarp4 fp32 global", Mapping::subwarp4, Precision::fp32, Scratch::global, 32, 11},
         {"subwarp4 fp32 shared", Mapping::subwarp4, Precision::fp32, Scratch::shared, 32, 11},
         // Four teams in one physical warp see different partition trees,
         // and a seven-pair tile leaves one team idle on its second stride.
         {"subwarp8 fp64 global", Mapping::subwarp8, Precision::fp64, Scratch::global, 32, 7},
         {"subwarp8 fp64 shared", Mapping::subwarp8, Precision::fp64, Scratch::shared, 32, 7},
         {"subwarp8 fp32 global", Mapping::subwarp8, Precision::fp32, Scratch::global, 32, 7},
         {"subwarp8 fp32 shared", Mapping::subwarp8, Precision::fp32, Scratch::shared, 32, 7},
         // Five pairs in a tile let the first half warp reuse its workspace
         // twice while the other half warp finishes after its second pair.
         {"subwarp16 fp32 global", Mapping::subwarp16, Precision::fp32, Scratch::global, 32, 5},
         {"subwarp16 fp32 shared", Mapping::subwarp16, Precision::fp32, Scratch::shared, 32, 5},
         {"warp fp64 global", Mapping::warp, Precision::fp64, Scratch::global, 96, 7},
         {"warp fp32 global", Mapping::warp, Precision::fp32, Scratch::global, 96, 7},
         {"warp fp64 shared", Mapping::warp, Precision::fp64, Scratch::shared, 96, 7},
         {"warp fp32 shared", Mapping::warp, Precision::fp32, Scratch::shared, 96, 7},
      };
      for (const auto& config : configs)
      {
         TestStats stats;
         for (int n : {1, 2, 3, 31, 32, 33, 80, 127, 1000})
         {
            // Eight 1,000-observation workspaces exceed the 48 KiB shared cap.
            if (n == 1000 && config.mapping == Mapping::subwarp4 && config.scratch == Scratch::shared)
               continue;
            checkPairs(rankFixtures(n), n, 40, reusePairs, config, stats);
         }
         if (config.mapping == Mapping::subwarp4)
            for (int n : {4, 5})
               checkPairs(rankFixtures(n), n, 40, reusePairs, config, stats);
         if (config.mapping == Mapping::subwarp8)
            for (int n : {7, 8, 9})
               checkPairs(rankFixtures(n), n, 40, reusePairs, config, stats);
         if (config.mapping == Mapping::subwarp16)
            for (int n : {15, 16, 17})
               checkPairs(rankFixtures(n), n, 40, reusePairs, config, stats);
         checkPairs(exactSplitBoundaryRanks(), 120, 40, {{0, 1}, {1, 0}}, config, stats);
         checkPairs(overflowRanks, 6, 1,
                    config.mapping == Mapping::subwarp4 ? subwarp4OverflowPairs : overflowPairs,
                    config, stats);
         if (stats.overflows != 2)
            throw std::runtime_error(std::string(config.name) + ": expected two overflows");
         std::cout << config.name << ": " << stats.compared
                   << " matching partition fingerprints, statuses, and peaks; "
                   << stats.overflows << " expected overflows; "
                   << stats.fixedCutoffDifferences << '/' << stats.cutoffChecks
                   << " fixed cutoff differences; " << stats.nearCutoffDifferences
                   << " differences at CPU score or adjacent cutoffs; max absolute MI error "
                   << std::scientific << std::setprecision(3) << stats.maxAbsError << '\n';
      }

      const TestConfig geometryConfigs[]{
         {"warp fp64 shared geometry", Mapping::warp, Precision::fp64, Scratch::shared, 128, 17},
         {"warp fp64 shared geometry", Mapping::warp, Precision::fp64, Scratch::shared, 256, 17},
         {"subwarp8 fp64 shared geometry", Mapping::subwarp8, Precision::fp64, Scratch::shared, 128, 17},
         {"subwarp8 fp64 global geometry", Mapping::subwarp8, Precision::fp64, Scratch::global, 256, 17},
         {"subwarp8 fp32 global geometry", Mapping::subwarp8, Precision::fp32, Scratch::global, 128, 17},
         {"subwarp8 fp32 shared geometry", Mapping::subwarp8, Precision::fp32, Scratch::shared, 128, 17},
         {"subwarp4 fp32 shared geometry", Mapping::subwarp4, Precision::fp32, Scratch::shared, 64, 17},
         {"subwarp4 fp32 global geometry", Mapping::subwarp4, Precision::fp32, Scratch::global, 128, 17},
         {"subwarp4 fp32 global geometry", Mapping::subwarp4, Precision::fp32, Scratch::global, 256, 17},
         {"subwarp16 fp32 global geometry", Mapping::subwarp16, Precision::fp32, Scratch::global, 128, 17},
         {"subwarp16 fp32 global geometry", Mapping::subwarp16, Precision::fp32, Scratch::global, 256, 17},
         {"subwarp16 fp32 shared geometry", Mapping::subwarp16, Precision::fp32, Scratch::shared, 128, 17},
         {"subwarp16 fp32 shared geometry", Mapping::subwarp16, Precision::fp32, Scratch::shared, 256, 17},
      };
      for (const auto& config : geometryConfigs)
      {
         TestStats stats;
         checkPairs(rankFixtures(80), 80, 40, reusePairs, config, stats);
         std::cout << config.name << " with " << config.threads << " threads: " << stats.compared
                   << " matching partition fingerprints, statuses, and peaks\n";
      }
      std::cout << "AP-MI CUDA self-test passed\n";
      return 0;
   }
   catch (const std::exception& error)
   {
      std::cerr << "AP-MI CUDA self-test failed: " << error.what() << "\n";
      return 1;
   }
}
