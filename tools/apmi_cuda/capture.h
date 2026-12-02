#ifndef SJARACNE_BENCH_APMI_CAPTURE_H
#define SJARACNE_BENCH_APMI_CAPTURE_H

#include "apmi_cuda.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace apmi_cuda::capture {

struct Capture {
    int n;
    int limit;
    std::uint32_t rows;
    double cutoff;
    std::vector<int> ranks;
    std::vector<Pair> pairs;
};

inline void readBytes(std::istream& input, void* data, std::size_t bytes)
{
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) ||
        !input.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("Could not read the complete capture.");
}

template <class T>
T readValue(std::istream& input)
{
    T result;
    readBytes(input, &result, sizeof result);
    return result;
}

inline Capture loadCapture(const std::string& path)
{
    static_assert(sizeof(int) == 4 && sizeof(Pair) == 8 && sizeof(double) == 8);
    constexpr std::uint64_t headerBytes = 44;
    const auto bytes = std::filesystem::file_size(path);
    std::ifstream input(path, std::ios::binary);
    std::array<char, 8> magic{};
    readBytes(input, magic.data(), magic.size());
    if (std::string(magic.data(), magic.size()) != "APMICAP1")
        throw std::runtime_error("Unrecognized capture format.");

    const auto n = readValue<std::uint32_t>(input);
    const auto rows = readValue<std::uint32_t>(input);
    const auto limit = readValue<std::uint32_t>(input);
    const auto pairCount = readValue<std::uint64_t>(input);
    const double cutoff = readValue<double>(input);
    const double noise = readValue<double>(input);
    const auto maxInt = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    if (n == 0 || n > maxInt / 2 || rows == 0 || limit == 0 || limit > maxInt / 4 ||
        pairCount == 0 || !std::isfinite(cutoff) || !std::isfinite(noise))
        throw std::runtime_error("Invalid capture dimensions or calibration.");
    if (noise > 0)
        throw std::runtime_error("Benchmark requires the native noise correction to be disabled.");

    const auto rankCount = static_cast<std::uint64_t>(n) * rows;
    if (bytes < headerBytes || rankCount > (bytes - headerBytes) / sizeof(int))
        throw std::runtime_error("Capture dimensions do not match its length.");
    const auto remaining = bytes - headerBytes - rankCount * sizeof(int);
    if (remaining % sizeof(Pair) != 0 || pairCount != remaining / sizeof(Pair) ||
        pairCount > std::numeric_limits<std::size_t>::max() / sizeof(Result) ||
        rankCount > std::numeric_limits<std::size_t>::max() / sizeof(int))
        throw std::runtime_error("Capture dimensions do not match its length.");

    Capture capture{static_cast<int>(n), static_cast<int>(limit), rows, cutoff, {}, {}};
    capture.ranks.resize(static_cast<std::size_t>(rankCount));
    capture.pairs.resize(static_cast<std::size_t>(pairCount));
    readBytes(input, capture.ranks.data(), capture.ranks.size() * sizeof(int));
    readBytes(input, capture.pairs.data(), capture.pairs.size() * sizeof(Pair));

    std::vector<std::uint32_t> lastRow(n, rows);
    for (std::uint32_t row = 0; row < rows; ++row) {
        const int* rankRow = capture.ranks.data() + static_cast<std::size_t>(row) * n;
        for (std::uint32_t j = 0; j < n; ++j) {
            const int rank = rankRow[j];
            if (rank < 1 || rank > capture.n || lastRow[rank - 1] == row)
                throw std::runtime_error("Capture rank rows must contain ordinal permutations.");
            lastRow[rank - 1] = row;
        }
    }
    for (const auto& pair : capture.pairs)
        if (pair.x >= rows || pair.y >= rows || pair.x == pair.y)
            throw std::runtime_error("Capture contains an invalid pair.");
    return capture;
}

inline std::uint64_t positive(const char* arg, std::uint64_t max)
{
    const std::string value(arg);
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected a positive integer: " + value);
    const auto result = std::stoull(value);
    if (result == 0 || result > max)
        throw std::runtime_error("Value outside supported range: " + value);
    return result;
}

inline bool retains(double score, double cutoff)
{
    return score >= cutoff && score != 0.0;
}

} // namespace apmi_cuda::capture

#endif
