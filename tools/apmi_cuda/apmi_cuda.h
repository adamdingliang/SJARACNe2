#ifndef SJARACNE_BENCH_APMI_CUDA_H
#define SJARACNE_BENCH_APMI_CUDA_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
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

// Verifies that the active CUDA device can load the production scorer.
std::string cudaDeviceDescription();

// Rank rows and scratch stay on the device while the caller submits bounded
// tiles of pair IDs in adjacency order. Later resamples can upload rank rows of
// the original shape and reuse the same allocations.
class CudaResampleScorer {
public:
    static constexpr std::size_t tilePairs = 262144;

    CudaResampleScorer(const std::vector<int>& ranks, int n, int limit);
    ~CudaResampleScorer();

    void uploadRanks(const std::vector<int>& ranks);
    void score(const std::vector<Pair>& pairs, std::vector<Result>& out);

private:
    class State;
    std::unique_ptr<State> state;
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
