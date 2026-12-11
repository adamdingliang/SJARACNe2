#include "apmi_cuda.h"
#include "capture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using apmi_cuda::Mapping;
using apmi_cuda::Precision;
using apmi_cuda::Result;
using apmi_cuda::Scratch;
using apmi_cuda::Status;
using apmi_cuda::capture::Capture;
using apmi_cuda::capture::loadCapture;
using apmi_cuda::capture::positive;
using apmi_cuda::capture::retains;

struct Comparison {
    std::size_t retained64 = 0;
    std::size_t retained32 = 0;
    std::size_t falseRetained = 0;
    std::size_t falseDropped = 0;
    std::size_t changedBits = 0;
    int peak = 0;
    double maxAbsError = 0;
    double maxRelativeError = 0;
    double maxRetainedAbsError = 0;
};

void checkDistinctPaths(const std::filesystem::path& a, const std::filesystem::path& b)
{
    namespace fs = std::filesystem;
    if (fs::weakly_canonical(a) == fs::weakly_canonical(b) ||
        (fs::exists(a) && fs::exists(b) && fs::equivalent(a, b)))
        throw std::runtime_error("Capture and output paths must be distinct.");
}

Comparison writeComparison(const Capture& capture, const std::vector<Result>& fp64,
                           const std::vector<Result>& fp32, const char* path64,
                           const char* path32)
{
    std::ofstream out64, out32;
    for (auto* output : {&out64, &out32})
        output->exceptions(std::ios::failbit | std::ios::badbit);
    out64.open(path64);
    out32.open(path32);
    for (auto* output : {&out64, &out32})
        *output << std::setprecision(std::numeric_limits<double>::max_digits10)
                << "source\ttarget\tmi\n";

    Comparison comparison;
    for (std::size_t i = 0; i < capture.pairs.size(); ++i) {
        const auto& a = fp64[i];
        const auto& b = fp32[i];
        if (a.status != b.status || a.peak != b.peak)
            throw std::runtime_error("FP64/FP32 status or peak Npar differs at pair " +
                                     std::to_string(i));
        if (a.status != Status::ok || !std::isfinite(a.score) || !std::isfinite(b.score))
            throw std::runtime_error("AP-MI scoring failed at pair " + std::to_string(i));

        const bool keep64 = retains(a.score, capture.cutoff);
        const bool keep32 = retains(b.score, capture.cutoff);
        const auto pair = capture.pairs[i];
        if (keep64)
            out64 << pair.x << '\t' << pair.y << '\t' << a.score << '\n';
        if (keep32)
            out32 << pair.x << '\t' << pair.y << '\t' << b.score << '\n';

        const auto absError = std::abs(a.score - b.score);
        comparison.retained64 += keep64;
        comparison.retained32 += keep32;
        comparison.falseRetained += keep32 && !keep64;
        comparison.falseDropped += keep64 && !keep32;
        comparison.changedBits += std::memcmp(&a.score, &b.score, sizeof(a.score)) != 0;
        comparison.peak = std::max(comparison.peak, a.peak);
        comparison.maxAbsError = std::max(comparison.maxAbsError, absError);
        if (std::abs(a.score) >= 1e-12)
            comparison.maxRelativeError = std::max(comparison.maxRelativeError,
                                                   absError / std::abs(a.score));
        if (keep64 && keep32)
            comparison.maxRetainedAbsError = std::max(comparison.maxRetainedAbsError, absError);
    }
    out64.close();
    out32.close();
    return comparison;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 4 || argc > 7) {
        std::cerr << "usage: apmi_precision_compare CAPTURE OUT_FP64 OUT_FP32"
                     " [BLOCKS=256] [THREADS=128] [TILE_PAIRS=262144]\n";
        return 2;
    }
    try {
        const auto maxInt = std::numeric_limits<int>::max();
        const int blocks = argc >= 5 ? static_cast<int>(positive(argv[4], maxInt)) : 256;
        const int threads = argc >= 6 ? static_cast<int>(positive(argv[5], maxInt)) : 128;
        const std::size_t tile = argc >= 7 ? positive(argv[6], std::numeric_limits<std::size_t>::max())
                                          : 262144;
        checkDistinctPaths(argv[1], argv[2]);
        checkDistinctPaths(argv[1], argv[3]);
        checkDistinctPaths(argv[2], argv[3]);
        const auto capture = loadCapture(argv[1]);

        std::vector<Result> fp64, fp32;
        const auto timing64 = apmi_cuda::scoreGpu(
            capture.ranks, capture.n, capture.limit, capture.pairs, blocks, threads, tile,
            false, fp64, Mapping::subwarp8, Precision::fp64, Scratch::global);
        const auto timing32 = apmi_cuda::scoreGpu(
            capture.ranks, capture.n, capture.limit, capture.pairs, blocks, threads, tile,
            false, fp32, Mapping::subwarp8, Precision::fp32, Scratch::global);
        const auto results = writeComparison(capture, fp64, fp32, argv[2], argv[3]);
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
                  << "pairs=" << capture.pairs.size() << " observations=" << capture.n
                  << " rank_rows=" << capture.rows << " cutoff=" << capture.cutoff
                  << " retained_fp64=" << results.retained64 << " retained_fp32=" << results.retained32
                  << " cutoff_changes=" << results.falseRetained + results.falseDropped
                  << " false_retained=" << results.falseRetained << " false_dropped=" << results.falseDropped
                  << " peak_npar=" << results.peak << " unequal_score_bits=" << results.changedBits
                  << " max_abs_error=" << results.maxAbsError
                  << " max_rel_error_abs_fp64_ge_1e-12=" << results.maxRelativeError
                  << " max_abs_error_jointly_retained=" << results.maxRetainedAbsError
                  << " fp64_wall_ms=" << timing64.wall_ms << " fp64_kernel_ms=" << timing64.kernel_ms
                  << " fp32_wall_ms=" << timing32.wall_ms << " fp32_kernel_ms=" << timing32.kernel_ms << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "AP-MI precision comparison: " << error.what() << '\n';
        return 1;
    }
}
