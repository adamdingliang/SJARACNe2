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
using apmi_cuda::Pair;
using apmi_cuda::Result;
using apmi_cuda::Status;

struct TestStats
{
   std::size_t compared = 0;
   std::size_t overflows = 0;
   std::size_t cutoffChecks = 0;
   std::size_t nearCutoffDifferences = 0;
   double maxAbsError = 0.0;
};

bool retained(double score, double cutoff)
{
   return score >= cutoff && score != 0.0;
}

void requirePair(bool condition, const char* problem, int n, int limit, std::size_t index)
{
   if (!condition)
      throw std::runtime_error(std::string(problem) + " (n=" + std::to_string(n) +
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
                const std::vector<Pair>& pairs, TestStats& stats)
{
   std::vector<Result> gpu;
   // The odd tile length and tiny grid force both within-launch and cross-tile
   // workspace reuse, including a short final tile.
   apmi_cuda::scoreGpu(ranks, n, limit, pairs, 1, 3, 7, true, gpu);
   if (gpu.size() != pairs.size())
      throw std::runtime_error("GPU result count differs from the pair count");

   AdaptivePartitionWorkspace workspace;
   workspace.initialize(n, limit);
   for (std::size_t i = 0; i < pairs.size(); ++i)
   {
      const Result cpu = cpuScore(ranks, n, limit, pairs[i], workspace);
      requirePair(cpu.status == gpu[i].status, "Status mismatch", n, limit, i);
      requirePair(cpu.peak == gpu[i].peak, "Peak Npar mismatch", n, limit, i);
      requirePair(cpu.trace == gpu[i].trace, "Partition trace mismatch", n, limit, i);

      ++stats.compared;
      if (cpu.status == Status::overflow)
      {
         ++stats.overflows;
         continue;
      }
      requirePair(cpu.status == Status::ok, "Unexpected invalid score", n, limit, i);
      const double absError = std::abs(cpu.score - gpu[i].score);
      requirePair(absError <= 1e-12 * (1.0 + std::abs(cpu.score)),
                  "FP64 score outside error bound", n, limit, i);
      stats.maxAbsError = std::max(stats.maxAbsError, absError);

      for (double cutoff : {0.01, 0.05, 0.1, 0.2, 0.5})
      {
         requirePair(retained(cpu.score, cutoff) == retained(gpu[i].score, cutoff),
                     "Fixed cutoff decision mismatch", n, limit, i);
         ++stats.cutoffChecks;
      }

      // CPU and CUDA log implementations can round differently. Keep an
      // explicit count of decisions that change at a deliberately exact or
      // adjacent cutoff even when the FP64 score itself passes tolerance.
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
      TestStats stats;
      const std::vector<Pair> reusePairs{
         {0, 0}, {0, 1}, {0, 2}, {0, 2}, {0, 3}, {0, 4}, {0, 0}, {3, 2},
         {1, 3}, {0, 2}, {0, 4}, {0, 0}, {0, 3}, {0, 0}, {3, 1}, {0, 2},
         {1, 4}, {0, 0}, {2, 1}, {0, 2}, {0, 4}, {0, 1}, {0, 0}
      };
      for (int n : {1, 2, 3, 31, 32, 33, 80, 127, 1000})
         checkPairs(rankFixtures(n), n, 40, reusePairs, stats);

      checkPairs(exactSplitBoundaryRanks(), 120, 40, {{0, 1}, {1, 0}}, stats);

      // n=6/Npar=1: identity pushes two children and overflows, while the
      // mixed pair has only immediate leaves. Positions 0 and 3 share a worker.
      const std::vector<int> overflowRanks{1, 2, 3, 4, 5, 6, 1, 4, 5, 2, 3, 6};
      const std::vector<Pair> overflowPairs{{0, 0}, {0, 1}, {0, 1}, {0, 1},
                                            {0, 0}, {0, 1}, {0, 1}, {0, 1}};
      checkPairs(overflowRanks, 6, 1, overflowPairs, stats);
      if (stats.overflows != 2)
         throw std::runtime_error("The overflow fixture did not produce two failures");

      std::cout << "AP-MI CUDA self-test passed: " << stats.compared
                << " matching partition fingerprints, statuses, and peaks; "
                << stats.overflows << " expected overflows; "
                << stats.cutoffChecks << " fixed cutoff decisions\n"
                << "Max absolute MI error: " << std::scientific << std::setprecision(3)
                << stats.maxAbsError << "\n"
                << "Numerical cutoff differences at CPU score or adjacent values: "
                << stats.nearCutoffDifferences << "\n";
      return 0;
   }
   catch (const std::exception& error)
   {
      std::cerr << "AP-MI CUDA self-test failed: " << error.what() << "\n";
      return 1;
   }
}
