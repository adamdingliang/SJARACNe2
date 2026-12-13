#ifndef SJARACNE_BENCH_APMI_CUDA_H
#define SJARACNE_BENCH_APMI_CUDA_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace apmi_cuda {

// Pair endpoints are zero-based row indices into the gene rank cache.
struct Pair {
    std::uint32_t x;
    std::uint32_t y;
};

enum class Status : int { ok, overflow, nonfinite };
enum class Mapping { thread, warp, subwarp8, subwarp4, subwarp16 };
enum class Precision { fp64, fp32 };
enum class Scratch { global, shared };

// Store the final score as double after calculating it in the chosen precision.
// peak reports the largest pending-partition count, or the limit on overflow.
// trace contains the partition fingerprint when the comparison enables tracing.
struct Result {
    double score;
    int peak;
    Status status;
    std::uint64_t trace;
};

// Verifies that the active CUDA device can load the production scorer.
std::string cudaDeviceDescription();

// Production scorer for a CPU-generated rank cache. Flattened gene rows each
// hold a permutation of 1..n in observation order. The caller submits bounded
// tiles of pair IDs in adjacency order and receives results in that same order.
// Rank rows stay resident while pair, result, and global scratch buffers are
// reused. New resamples can replace rank rows with data of the original shape.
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

// Standalone comparison interface for the same rank and pair layout. Defaults
// to one independent thread per pair with FP64 scoring. Timings include one
// rank upload and the pair and result transfers for each tile.
GpuTimings scoreGpu(const std::vector<int>& ranks, int n, int limit,
                    const std::vector<Pair>& pairs, int blocks, int threads,
                    std::size_t tile_pairs, bool trace, std::vector<Result>& out,
                    Mapping mapping = Mapping::thread, Precision precision = Precision::fp64,
                    Scratch scratch = Scratch::global);

} // namespace apmi_cuda

#endif
