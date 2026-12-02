#ifndef SJARACNE_BENCH_APMI_CUDA_H
#define SJARACNE_BENCH_APMI_CUDA_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace apmi_cuda {

struct Pair {
    std::uint32_t x;
    std::uint32_t y;
};

enum class Status : int { ok, overflow, nonfinite };
enum class Mapping { thread, warp, subwarp8, subwarp4, subwarp16 };
enum class Precision { fp64, fp32 };
enum class Scratch { global, shared };

struct Result {
    double score;
    int peak;
    Status status;
    std::uint64_t trace;
};

struct GpuTimings {
    double setup_ms;
    double h2d_ms;
    double kernel_ms;
    double d2h_ms;
    double wall_ms;
    std::size_t allocated_bytes;
};

// Ranks are flattened gene rows, each a permutation of 1..n. Pair IDs index
// rows. All tiles reuse the same device rank data, worker scratch and I/O.
// Timings include one rank upload plus the transfers for every tile.
GpuTimings scoreGpu(const std::vector<int>& ranks, int n, int limit,
                    const std::vector<Pair>& pairs, int blocks, int threads,
                    std::size_t tile_pairs, bool trace, std::vector<Result>& out,
                    Mapping mapping = Mapping::thread, Precision precision = Precision::fp64,
                    Scratch scratch = Scratch::global);

} // namespace apmi_cuda

#endif
