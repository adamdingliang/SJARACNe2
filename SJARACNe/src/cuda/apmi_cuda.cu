#include "apmi_cuda.h"
#include "apmi_score.cuh"
#include "apmi_trace.h"
#include "apmi_warp.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace apmi_cuda {
namespace {

// The production launch uses eight lanes per pair, with FP32 MI arithmetic
// and FP64 split decisions. See apmi_warp.cuh for cooperative scoring.
constexpr int resampleBlocks = 256;
constexpr int resampleThreads = 128;
constexpr int resampleLanes = 8;

// Standalone thread-per-pair reference port of the CPU partition loop.
// It preserves stable packing, LIFO traversal, and the order of leaf
// contributions using one private scratch slot.
template <bool Trace, typename Real>
__device__ Result scorePair(const int* x, const int* y, int n, int limit, int* scratch)
{
    int* poc = scratch;
    int* kon = poc + limit;
    int* marg = kon + limit;
    int* poradi = marg + 4 * static_cast<std::size_t>(limit);
    int* apor = poradi + n;
    int* counts = apor + n;
    int* children = counts + 4;
    auto* quadrant = reinterpret_cast<unsigned char*>(children + 16);

    // Only the root is live at entry. Each child initializes its stack slot
    // before it is pushed, so stale entries from the previous pair are inert.
    poc[0] = 1;
    kon[0] = n;
    marg[0] = marg[limit] = 1;
    marg[2 * limit] = marg[3 * limit] = n;
    for (int i = 0; i < n; ++i)
        poradi[i] = i + 1;

    int pending = 1;
    int peak = 1;
    bool root = true;
    Real total = 0;
    std::uint64_t digest = Trace ? kTraceSeed : 0;

    while (pending > 0) {
        const int current = pending - 1;
        int first = poc[current];
        int last = kon[current];
        const int size = last - first + 1;
        const int xmin = marg[current];
        const int ymin = marg[current + limit];
        const int xmax = marg[current + 2 * limit];
        const int ymax = marg[current + 3 * limit];
        const int xmid = (xmin + xmax) / 2;
        const int ymid = (ymin + ymax) / 2;

        for (int q = 0; q < 4; ++q)
            counts[q] = 0;
        for (int i = 0; i < size; ++i) {
            apor[i] = poradi[first + i - 1];
            const int k = apor[i] - 1;
            const int q = (x[k] <= xmid ? 0 : 2) + (y[k] <= ymid ? 0 : 1);
            quadrant[i] = static_cast<unsigned char>(q);
            ++counts[q];
        }

        const double expected = size / 4.0;
        double sum = 0.0;
        for (int q = 0; q < 4; ++q) {
            const double delta = counts[q] - expected;
            sum += delta * delta;
        }
        const bool split = 4 * sum / size > 7.8 || root;
        root = false;

        if constexpr (Trace) {
            traceValue(digest, first);
            traceValue(digest, last);
            traceValue(digest, xmin);
            traceValue(digest, ymin);
            traceValue(digest, xmax);
            traceValue(digest, ymax);
            for (int i = 0; i < size; ++i)
                traceValue(digest, apor[i]);
            for (int q = 0; q < 4; ++q)
                traceValue(digest, counts[q]);
            traceValue(digest, split);
        }

        if (split) {
            children[0] = children[1] = xmin;
            children[2] = children[3] = xmid + 1;
            children[4] = children[6] = ymin;
            children[5] = children[7] = ymid + 1;
            children[8] = children[9] = xmid;
            children[10] = children[11] = xmax;
            children[12] = children[14] = ymid;
            children[13] = children[15] = ymax;

            int write_position[4] = {-1, -1, -1, -1};
            int next_position = first - 1;
            for (int q = 0; q < 4; ++q) {
                if (counts[q] > 2) {
                    write_position[q] = next_position;
                    next_position += counts[q];
                }
            }
            for (int i = 0; i < size; ++i) {
                const int q = quadrant[i];
                if (write_position[q] >= 0)
                    poradi[write_position[q]++] = apor[i];
            }

            --pending;
            for (int q = 0; q < 4; ++q) {
                if (counts[q] > 2) {
                    if (++pending > limit)
                        return {0.0, peak, Status::overflow, digest};
                    if (pending > peak)
                        peak = pending;
                    last = first + counts[q] - 1;
                    const int slot = pending - 1;
                    poc[slot] = first;
                    kon[slot] = last;
                    for (int edge = 0; edge < 4; ++edge)
                        marg[slot + edge * limit] = children[q + 4 * edge];
                    first = last + 1;
                } else if (counts[q] > 0) {
                    const int nx = children[q + 8] - children[q] + 1;
                    const int ny = children[q + 12] - children[q + 4] + 1;
                    total += leafContribution<Real>(counts[q], nx, ny);
                }
            }
        } else {
            total += leafContribution<Real>(size, xmax - xmin + 1, ymax - ymin + 1);
            --pending;
        }
    }

    const double score = finishScore<Real>(total, n);
    return {score, peak, isfinite(score) ? Status::ok : Status::nonfinite, digest};
}

// Each launched thread reuses its global scratch slot for successive
// pairs at grid-size strides. Results are written by pair index.
template <bool Trace, typename Real>
__global__ void scoreTile(const int* ranks, int n, int limit, const Pair* pairs,
                          std::size_t pair_count, unsigned char* workspace,
                          std::size_t workspace_stride, Result* out)
{
    const std::size_t worker =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t worker_count = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    auto* scratch = reinterpret_cast<int*>(workspace + worker * workspace_stride);

    for (std::size_t i = worker; i < pair_count; i += worker_count) {
        const auto pair = pairs[i];
        const auto* x = ranks + static_cast<std::size_t>(pair.x) * n;
        const auto* y = ranks + static_cast<std::size_t>(pair.y) * n;
        out[i] = scorePair<Trace, Real>(x, y, n, limit, scratch);
    }
}

void checkCuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::size_t checkedAdd(std::size_t a, std::size_t b)
{
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("CUDA AP-MI size overflow");
    return a + b;
}

std::size_t checkedMultiply(std::size_t a, std::size_t b)
{
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("CUDA AP-MI size overflow");
    return a * b;
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes)
    {
        if (bytes)
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&pointer), bytes), "cudaMalloc");
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Exception-path cleanup cannot propagate a second error.
    ~DeviceBuffer() { if (pointer) cudaFree(pointer); }
    T* get() const { return pointer; }
    void close()
    {
        if (pointer)
            checkCuda(cudaFree(std::exchange(pointer, nullptr)), "cudaFree");
    }

private:
    T* pointer = nullptr;
};

class Event {
public:
    Event() { checkCuda(cudaEventCreate(&event), "cudaEventCreate"); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { if (event) cudaEventDestroy(event); }
    cudaEvent_t get() const { return event; }
    void close() { checkCuda(cudaEventDestroy(std::exchange(event, nullptr)), "cudaEventDestroy"); }

private:
    cudaEvent_t event = nullptr;
};

template <typename Operation>
double timeCuda(const Event& start, const Event& end, Operation operation)
{
    checkCuda(cudaEventRecord(start.get()), "cudaEventRecord(start)");
    operation();
    checkCuda(cudaEventRecord(end.get()), "cudaEventRecord(end)");
    checkCuda(cudaEventSynchronize(end.get()), "cudaEventSynchronize");
    float milliseconds = 0;
    checkCuda(cudaEventElapsedTime(&milliseconds, start.get(), end.get()), "cudaEventElapsedTime");
    return milliseconds;
}

std::size_t validateRanks(const std::vector<int>& ranks, int n, int limit)
{
    if (n <= 0 || n > std::numeric_limits<int>::max() / 2 ||
        limit <= 0 || limit > std::numeric_limits<int>::max() / 4 ||
        ranks.empty() || ranks.size() % n != 0)
        throw std::invalid_argument("invalid CUDA AP-MI rank or workspace dimensions");
    // The estimator assumes ordinal ranks. Repeated ranks may otherwise keep
    // producing a single unsplittable child without growing the live stack.
    std::vector<unsigned char> seen(n);
    for (std::size_t offset = 0; offset < ranks.size(); offset += n) {
        std::fill(seen.begin(), seen.end(), 0);
        for (int i = 0; i < n; ++i) {
            const int rank = ranks[offset + i];
            if (rank < 1 || rank > n || seen[rank - 1])
                throw std::invalid_argument("CUDA AP-MI rank rows must be permutations of 1..n");
            seen[rank - 1] = 1;
        }
    }
    return ranks.size() / n;
}

void validatePairs(const std::vector<Pair>& pairs, std::size_t rows)
{
    for (const auto pair : pairs) {
        if (pair.x >= rows || pair.y >= rows)
            throw std::invalid_argument("CUDA AP-MI pair index exceeds the rank row count");
    }
}

// One aligned slot holds the partition stack, observation lists, and one
// quadrant byte per observation. The 20 extra integers hold four counts and
// four sets of child bounds for the standalone thread-per-pair scorer.
std::size_t scratchStride(int n, int limit)
{
    const auto ints = checkedAdd(checkedAdd(checkedMultiply(6, limit), checkedMultiply(2, n)), 20);
    const auto bytes = checkedAdd(checkedMultiply(ints, sizeof(int)), n);
    return checkedAdd(bytes, alignof(int) - 1) / alignof(int) * alignof(int);
}

// Host dispatch for both entry points. Cooperative device kernels are
// defined in apmi_warp.cuh.
template <typename Real, bool Trace>
void launchTile(Mapping mapping, int blocks, int threads, std::size_t shared_bytes,
                const int* ranks, int n, int limit, const Pair* pairs, std::size_t count,
                unsigned char* workspace, std::size_t stride, Result* out)
{
    if (mapping == Mapping::subwarp4 || mapping == Mapping::subwarp16) {
        if constexpr (std::is_same_v<Real, float>) {
            if (mapping == Mapping::subwarp4)
                scoreWarpTile<Trace, float, 4><<<blocks, threads, shared_bytes>>>(
                    ranks, n, limit, pairs, count, workspace, stride, out);
            else
                scoreWarpTile<Trace, float, 16><<<blocks, threads, shared_bytes>>>(
                    ranks, n, limit, pairs, count, workspace, stride, out);
        } else {
            throw std::invalid_argument("four- and sixteen-lane subwarp mappings require FP32");
        }
    } else if (mapping == Mapping::subwarp8) {
        scoreWarpTile<Trace, Real, 8><<<blocks, threads, shared_bytes>>>(
            ranks, n, limit, pairs, count, workspace, stride, out);
    } else if (mapping == Mapping::warp) {
        scoreWarpTile<Trace, Real><<<blocks, threads, shared_bytes>>>(
            ranks, n, limit, pairs, count, workspace, stride, out);
    } else {
        scoreTile<Trace, Real><<<blocks, threads>>>(
            ranks, n, limit, pairs, count, workspace, stride, out);
    }
    checkCuda(cudaGetLastError(), "launch CUDA AP-MI kernel");
}

} // namespace

std::string cudaDeviceDescription()
{
    int device = 0;
    int driver = 0;
    cudaDeviceProp properties{};
    cudaFuncAttributes kernel{};
    checkCuda(cudaGetDevice(&device), "select CUDA device");
    checkCuda(cudaGetDeviceProperties(&properties, device), "read CUDA device properties");
    checkCuda(cudaFuncGetAttributes(&kernel, scoreWarpTile<false, float, resampleLanes>),
              "load CUDA AP-MI kernel for the selected device");
    checkCuda(cudaDriverGetVersion(&driver), "read CUDA driver API version");
    return std::string(properties.name) + " (device " + std::to_string(device) +
           ", compute capability " + std::to_string(properties.major) + "." +
           std::to_string(properties.minor) + ", CUDA driver API " +
           std::to_string(driver / 1000) + "." + std::to_string(driver % 1000 / 10) + ")";
}

// Owns the resident ranks, one reusable global scratch slot per launched
// group, and fixed-size device I/O buffers for the caller's pair tiles.
class CudaResampleScorer::State {
public:
    State(const std::vector<int>& ranks, int n, int limit)
        : n(n), limit(limit), rows(validateRanks(ranks, n, limit)), stride(scratchStride(n, limit)),
          rankBytes(checkedMultiply(ranks.size(), sizeof(int))), deviceRanks(rankBytes),
          workspace(checkedMultiply(resampleBlocks * (resampleThreads / resampleLanes), stride)),
          devicePairs(tilePairs * sizeof(Pair)), deviceResults(tilePairs * sizeof(Result))
    {
        copyRanksToDevice(ranks);
    }

    void uploadRanks(const std::vector<int>& ranks)
    {
        if (ranks.size() != rankBytes / sizeof(int))
            throw std::invalid_argument("CUDA AP-MI resample ranks must have the original shape");
        validateRanks(ranks, n, limit);
        copyRanksToDevice(ranks);
    }

    void score(const std::vector<Pair>& pairs, std::vector<Result>& out)
    {
        if (pairs.size() > tilePairs)
            throw std::invalid_argument("CUDA AP-MI pair tile exceeds the resample scorer capacity");
        validatePairs(pairs, rows);
        out.resize(pairs.size());
        if (pairs.empty())
            return;

        // Ranks are already resident. Upload this tile's pair IDs, score
        // them, and synchronously return the results in input order.
        checkCuda(cudaMemcpy(devicePairs.get(), pairs.data(), pairs.size() * sizeof(Pair),
                             cudaMemcpyHostToDevice), "upload CUDA AP-MI pair tile");
        launchTile<float, false>(Mapping::subwarp8, resampleBlocks, resampleThreads, 0,
                                 deviceRanks.get(), n, limit, devicePairs.get(), pairs.size(),
                                 workspace.get(), stride, deviceResults.get());
        checkCuda(cudaMemcpy(out.data(), deviceResults.get(), out.size() * sizeof(Result),
                             cudaMemcpyDeviceToHost), "download CUDA AP-MI results");
    }

private:
    void copyRanksToDevice(const std::vector<int>& ranks)
    {
        checkCuda(cudaMemcpy(deviceRanks.get(), ranks.data(), rankBytes, cudaMemcpyHostToDevice),
                  "upload CUDA AP-MI ranks");
    }

    const int n;
    const int limit;
    const std::size_t rows;
    const std::size_t stride;
    const std::size_t rankBytes;
    DeviceBuffer<int> deviceRanks;
    DeviceBuffer<unsigned char> workspace;
    DeviceBuffer<Pair> devicePairs;
    DeviceBuffer<Result> deviceResults;
};

CudaResampleScorer::CudaResampleScorer(const std::vector<int>& ranks, int n, int limit)
    : state(std::make_unique<State>(ranks, n, limit))
{
}

CudaResampleScorer::~CudaResampleScorer() = default;

void CudaResampleScorer::uploadRanks(const std::vector<int>& ranks)
{
    state->uploadRanks(ranks);
}

void CudaResampleScorer::score(const std::vector<Pair>& pairs, std::vector<Result>& out)
{
    state->score(pairs, out);
}

// The standalone path chooses a mapping, precision, and scratch placement
// and measures each phase using the same underlying tile launch.
GpuTimings scoreGpu(const std::vector<int>& ranks, int n, int limit,
                    const std::vector<Pair>& pairs, int blocks, int threads,
                    std::size_t tile_pairs, bool trace, std::vector<Result>& out,
                    Mapping mapping, Precision precision, Scratch scratch)
{
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    const auto start_wall = Clock::now();
    if (blocks <= 0 || threads <= 0 || tile_pairs == 0)
        throw std::invalid_argument("CUDA AP-MI launch and tile sizes must be positive");
    validatePairs(pairs, validateRanks(ranks, n, limit));
    const bool cooperative = mapping != Mapping::thread;
    int lanes_per_pair = 1;
    switch (mapping) {
    case Mapping::thread: break;
    case Mapping::subwarp4: lanes_per_pair = 4; break;
    case Mapping::subwarp8: lanes_per_pair = 8; break;
    case Mapping::subwarp16: lanes_per_pair = 16; break;
    case Mapping::warp: lanes_per_pair = 32; break;
    }
    const bool shared_scratch = scratch == Scratch::shared;
    if (cooperative && threads % 32 != 0)
        throw std::invalid_argument("warp and subwarp mappings require a block size divisible by 32");
    if ((mapping == Mapping::subwarp4 || mapping == Mapping::subwarp16) && precision != Precision::fp32)
        throw std::invalid_argument("four- and sixteen-lane subwarp mappings require FP32");
    if (shared_scratch && !cooperative)
        throw std::invalid_argument("shared scratch requires a warp or subwarp mapping");
    out.resize(pairs.size());
    if (pairs.empty())
        return {};

    int device = 0;
    cudaDeviceProp properties{};
    checkCuda(cudaGetDevice(&device), "cudaGetDevice");
    checkCuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    if (threads > properties.maxThreadsPerBlock || threads > properties.maxThreadsDim[0] ||
        blocks > properties.maxGridSize[0])
        throw std::invalid_argument("CUDA AP-MI launch exceeds device limits");

    const auto stride = scratchStride(n, limit);
    const int workers_per_block = threads / lanes_per_pair;
    const auto worker_count = checkedMultiply(blocks, workers_per_block);
    const auto shared_bytes = shared_scratch ? checkedMultiply(workers_per_block, stride) : 0;
    if (shared_bytes > properties.sharedMemPerBlock)
        throw std::invalid_argument("shared scratch exceeds the default per-block limit; use global scratch or fewer threads");
    const auto workspace_bytes = shared_scratch ? 0 : checkedMultiply(worker_count, stride);
    const auto rank_bytes = checkedMultiply(ranks.size(), sizeof(int));
    const auto capacity = std::min(tile_pairs, pairs.size());
    const auto pair_bytes = checkedMultiply(capacity, sizeof(Pair));
    const auto result_bytes = checkedMultiply(capacity, sizeof(Result));
    GpuTimings timing{};
    timing.allocated_bytes = checkedAdd(checkedAdd(rank_bytes, workspace_bytes),
                                        checkedAdd(pair_bytes, result_bytes));

    DeviceBuffer<int> device_ranks(rank_bytes);
    DeviceBuffer<unsigned char> workspace(workspace_bytes);
    DeviceBuffer<Pair> device_pairs(pair_bytes);
    DeviceBuffer<Result> device_results(result_bytes);
    Event start;
    Event end;
    timing.setup_ms = Milliseconds(Clock::now() - start_wall).count();

    timing.h2d_ms = timeCuda(start, end, [&] {
        checkCuda(cudaMemcpyAsync(device_ranks.get(), ranks.data(), rank_bytes,
                                  cudaMemcpyHostToDevice), "upload CUDA AP-MI ranks");
    });
    for (std::size_t offset = 0; offset < pairs.size();) {
        const auto count = std::min(capacity, pairs.size() - offset);
        timing.h2d_ms += timeCuda(start, end, [&] {
            checkCuda(cudaMemcpyAsync(device_pairs.get(), pairs.data() + offset, count * sizeof(Pair),
                                      cudaMemcpyHostToDevice), "upload CUDA AP-MI pair tile");
        });
        timing.kernel_ms += timeCuda(start, end, [&] {
            const auto launch = [&](auto real, auto tracing) {
                launchTile<decltype(real), decltype(tracing)::value>(
                    mapping, blocks, threads, shared_bytes, device_ranks.get(), n, limit,
                    device_pairs.get(), count, workspace.get(), stride, device_results.get());
            };
            if (precision == Precision::fp32) {
                if (trace)
                    launch(float{}, std::true_type{});
                else
                    launch(float{}, std::false_type{});
            } else if (trace) {
                launch(double{}, std::true_type{});
            } else {
                launch(double{}, std::false_type{});
            }
        });
        timing.d2h_ms += timeCuda(start, end, [&] {
            checkCuda(cudaMemcpyAsync(out.data() + offset, device_results.get(), count * sizeof(Result),
                                      cudaMemcpyDeviceToHost), "download CUDA AP-MI results");
        });
        offset += count;
    }
    end.close();
    start.close();
    device_results.close();
    device_pairs.close();
    workspace.close();
    device_ranks.close();
    timing.wall_ms = Milliseconds(Clock::now() - start_wall).count();
    return timing;
}

} // namespace apmi_cuda
