#include "apmi.h"
#include "apmi_cuda.h"
#include "capture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using apmi_cuda::Mapping;
using apmi_cuda::Pair;
using apmi_cuda::Precision;
using apmi_cuda::Result;
using apmi_cuda::Scratch;
using apmi_cuda::Status;
using apmi_cuda::capture::Capture;
using apmi_cuda::capture::loadCapture;
using apmi_cuda::capture::positive;
using apmi_cuda::capture::retains;
using Clock = std::chrono::steady_clock;

double scoreCpu(const Capture& capture, AdaptivePartitionWorkspace& workspace,
                std::vector<Result>& output)
{
    const auto start = Clock::now();
    const auto n = static_cast<std::size_t>(capture.n);
    for (std::size_t i = 0; i < capture.pairs.size(); ++i) {
        const Pair pair = capture.pairs[i];
        Result result{};
        try {
            result.score = computeAdaptivePartitionMI(
                capture.ranks.data() + pair.x * n, capture.ranks.data() + pair.y * n,
                capture.n, capture.limit, workspace, &result.peak);
            result.status = std::isfinite(result.score) ? Status::ok : Status::nonfinite;
        } catch (const std::string& error) {
            if (error != "Exceeded npar limit!")
                throw;
            result.status = Status::overflow;
        }
        output[i] = result;
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename Real>
std::uint64_t orderedBits(Real score)
{
    using Bits = std::conditional_t<sizeof(Real) == 4, std::uint32_t, std::uint64_t>;
    Bits bits;
    std::memcpy(&bits, &score, sizeof bits);
    constexpr auto sign = Bits{1} << (std::numeric_limits<Bits>::digits - 1);
    return (bits & sign) ? ~bits : bits | sign;
}

struct CutoffCounts {
    std::size_t falseRetained = 0;
    std::size_t falseDropped = 0;
};

Mapping parseMapping(const std::string& value)
{
    if (value == "thread")
        return Mapping::thread;
    if (value == "subwarp4")
        return Mapping::subwarp4;
    if (value == "subwarp8")
        return Mapping::subwarp8;
    if (value == "subwarp16")
        return Mapping::subwarp16;
    if (value == "warp")
        return Mapping::warp;
    throw std::runtime_error("Expected thread|subwarp4|subwarp8|subwarp16|warp.");
}

const char* mappingName(Mapping mapping)
{
    switch (mapping) {
    case Mapping::thread: return "thread";
    case Mapping::subwarp4: return "subwarp4";
    case Mapping::subwarp8: return "subwarp8";
    case Mapping::subwarp16: return "subwarp16";
    case Mapping::warp: return "warp";
    }
    throw std::logic_error("Unrecognized CUDA mapping.");
}

CutoffCounts validate(const Capture& capture, const std::vector<Result>& cpu,
                      const std::vector<Result>& gpu, Precision precision, bool report)
{
    std::size_t retained = 0;
    std::size_t bitMismatches = 0;
    CutoffCounts differences;
    std::uint64_t maxUlps = 0;
    double maxAbs = 0;
    double maxRelative = 0;
    int maxPeak = 0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        const auto& a = cpu[i];
        const auto& b = gpu[i];
        const auto fail = [i](const std::string& reason) {
            throw std::runtime_error("Pair " + std::to_string(i) + ": " + reason);
        };
        if (a.status != b.status || a.peak != b.peak)
            fail("CPU/GPU error status or peak Npar differs");
        if (a.status != Status::ok || !std::isfinite(b.score))
            fail("capture includes a failed AP-MI calculation");
        const double absError = std::abs(a.score - b.score);
        if (precision == Precision::fp64 && absError > 1e-12 * (1.0 + std::abs(a.score)))
            fail("CPU/GPU score exceeds the benchmark tolerance");
        const bool cpuKeep = retains(a.score, capture.cutoff);
        const bool gpuKeep = retains(b.score, capture.cutoff);
        if (precision == Precision::fp64 && cpuKeep != gpuKeep)
            fail("CPU/GPU retained-edge decision differs");
        differences.falseRetained += gpuKeep && !cpuKeep;
        differences.falseDropped += cpuKeep && !gpuKeep;
        if (!report)
            continue;
        retained += cpuKeep;
        bitMismatches += orderedBits(a.score) != orderedBits(b.score);
        const auto aBits = precision == Precision::fp32
            ? orderedBits(static_cast<float>(a.score)) : orderedBits(a.score);
        const auto bBits = precision == Precision::fp32
            ? orderedBits(static_cast<float>(b.score)) : orderedBits(b.score);
        maxUlps = std::max(maxUlps, aBits >= bBits ? aBits - bBits : bBits - aBits);
        maxAbs = std::max(maxAbs, absError);
        if (std::abs(a.score) >= 1e-12)
            maxRelative = std::max(maxRelative, absError / std::abs(a.score));
        maxPeak = std::max(maxPeak, a.peak);
    }
    if (report)
        std::cout << "retained_cpu=" << retained
                  << " retained_gpu=" << retained - differences.falseDropped + differences.falseRetained
                  << " cutoff_changes=" << differences.falseRetained + differences.falseDropped
                  << " false_retained=" << differences.falseRetained
                  << " false_dropped=" << differences.falseDropped
                  << " peak_npar=" << maxPeak
                  << " unequal_score_bits=" << bitMismatches
                  << " max_abs_error=" << maxAbs
                  << " max_rel_error_abs_cpu_ge_1e-12=" << maxRelative
                  << " max_ulp_distance=" << maxUlps
                  << " ulp_precision=" << (precision == Precision::fp32 ? "fp32" : "fp64") << '\n';
    return differences;
}

double median(std::vector<double> samples)
{
    std::sort(samples.begin(), samples.end());
    const auto i = samples.size() / 2;
    return samples.size() % 2 ? samples[i] : (samples[i - 1] + samples[i]) / 2;
}

void run(const Capture& capture, int blocks, int threads, std::size_t tile, int repeats,
         Mapping mapping, Precision precision, Scratch scratch)
{
    const auto pairs = capture.pairs.size();
    std::cout << std::setprecision(17) << "observations=" << capture.n
              << " rank_rows=" << capture.rows << " pairs=" << pairs
              << " npar_limit=" << capture.limit << " cutoff=" << capture.cutoff
              << " blocks=" << blocks << " threads=" << threads
              << " tile_pairs=" << tile << " repeats=" << repeats
              << " mapping=" << mappingName(mapping)
              << " precision=" << (precision == Precision::fp32 ? "fp32" : "fp64")
              << " scratch=" << (scratch == Scratch::shared ? "shared" : "global") << '\n';

    AdaptivePartitionWorkspace workspace;
    workspace.initialize(capture.n, capture.limit);
    std::vector<Result> cpu(pairs), gpu;
    // One untimed warm-up on each backend. Validation runs outside timed regions.
    scoreCpu(capture, workspace, cpu);
    apmi_cuda::scoreGpu(capture.ranks, capture.n, capture.limit, capture.pairs,
                       blocks, threads, tile, false, gpu, mapping, precision, scratch);
    const auto warmCutoffCounts = validate(capture, cpu, gpu, precision, true);

    std::vector<double> cpuTimes, setups, uploads, kernels, downloads, walls;
    std::size_t deviceBytes = 0;
    for (int i = 0; i < repeats; ++i) {
        cpuTimes.push_back(scoreCpu(capture, workspace, cpu));
        const auto timing = apmi_cuda::scoreGpu(capture.ranks, capture.n, capture.limit,
                                               capture.pairs, blocks, threads, tile, false,
                                               gpu, mapping, precision, scratch);
        const auto counts = validate(capture, cpu, gpu, precision, false);
        if (counts.falseRetained != warmCutoffCounts.falseRetained ||
            counts.falseDropped != warmCutoffCounts.falseDropped)
            throw std::runtime_error("Cutoff mismatch counts changed between runs.");
        setups.push_back(timing.setup_ms);
        uploads.push_back(timing.h2d_ms);
        kernels.push_back(timing.kernel_ms);
        downloads.push_back(timing.d2h_ms);
        walls.push_back(timing.wall_ms);
        deviceBytes = timing.allocated_bytes;
        std::cout << std::fixed << std::setprecision(3)
                  << "run=" << i + 1 << " cpu_ms=" << cpuTimes.back()
                  << " gpu_setup_ms=" << setups.back() << " h2d_ms=" << uploads.back()
                  << " kernel_ms=" << kernels.back() << " d2h_ms=" << downloads.back()
                  << " gpu_wall_ms=" << walls.back() << '\n';
    }

    const double cpuMedian = median(cpuTimes);
    const double kernelMedian = median(kernels);
    const double wallMedian = median(walls);
    std::cout << "median_cpu_ms=" << cpuMedian
              << " median_gpu_setup_ms=" << median(setups)
              << " median_h2d_ms=" << median(uploads)
              << " median_kernel_ms=" << kernelMedian
              << " median_d2h_ms=" << median(downloads)
              << " median_gpu_wall_ms=" << wallMedian
              << " cpu_pairs_per_s=" << pairs * 1000.0 / cpuMedian
              << " gpu_kernel_pairs_per_s=" << pairs * 1000.0 / kernelMedian
              << " gpu_wall_pairs_per_s=" << pairs * 1000.0 / wallMedian
              << " kernel_speedup=" << cpuMedian / kernelMedian
              << " scoring_speedup=" << cpuMedian / wallMedian
              << " explicit_device_bytes=" << deviceBytes << '\n';
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc < 4 || argc > 9) {
        std::cerr << "usage: apmi_cuda_bench CAPTURE BLOCKS THREADS [TILE_PAIRS=262144] [REPEATS=3]"
                     " [thread|subwarp4|subwarp8|subwarp16|warp] [fp64|fp32] [global|shared]\n";
        return 2;
    }
    try {
        const auto maxInt = std::numeric_limits<int>::max();
        const auto blocks = static_cast<int>(positive(argv[2], maxInt));
        const auto threads = static_cast<int>(positive(argv[3], maxInt));
        const auto tile = argc >= 5 ? positive(argv[4], std::numeric_limits<std::size_t>::max())
                                    : 262144;
        const auto repeats = argc >= 6 ? static_cast<int>(positive(argv[5], 1000)) : 3;
        const Mapping mapping = parseMapping(argc >= 7 ? argv[6] : "thread");
        const std::string precision = argc >= 8 ? argv[7] : "fp64";
        const std::string scratch = argc >= 9 ? argv[8] : "global";
        if ((precision != "fp64" && precision != "fp32") ||
            (scratch != "global" && scratch != "shared"))
            throw std::runtime_error("Expected fp64|fp32 and global|shared.");
        if (mapping == Mapping::subwarp4 && precision != "fp32")
            throw std::runtime_error("subwarp4 requires FP32 scoring.");
        if (mapping == Mapping::subwarp16 && precision != "fp32")
            throw std::runtime_error("subwarp16 requires FP32 scoring.");
        const auto capture = loadCapture(argv[1]);
        run(capture, blocks, threads, static_cast<std::size_t>(tile), repeats,
            mapping,
            precision == "fp32" ? Precision::fp32 : Precision::fp64,
            scratch == "shared" ? Scratch::shared : Scratch::global);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "AP-MI benchmark: " << error.what() << '\n';
    } catch (const std::string& error) {
        std::cerr << "AP-MI benchmark: " << error << '\n';
    }
    return 1;
}
