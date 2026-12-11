#ifndef SJARACNE_BENCH_APMI_WARP_CUH
#define SJARACNE_BENCH_APMI_WARP_CUH

#include "apmi_cuda.h"
#include "apmi_score.cuh"
#include "apmi_trace.h"

#include <cuda_runtime.h>

namespace apmi_cuda {
namespace warp_detail {

constexpr int warp_width = 32;
constexpr unsigned full_mask = 0xffffffffu;

template <int Width>
__device__ inline unsigned groupMask(int first_lane)
{
    if constexpr (Width == warp_width)
        return full_mask;
    else
        return ((1u << Width) - 1u) << first_lane;
}

struct Quadrants {
    unsigned masks[4];
};

// Return one mask of participating lanes for each quadrant. Tail lanes vote
// with quadrant == -1, so they contribute to none of the counts.
__device__ inline Quadrants voteQuadrants(int quadrant, unsigned group_mask)
{
    Quadrants votes{};
    #pragma unroll
    for (int q = 0; q < 4; ++q)
        votes.masks[q] = __ballot_sync(group_mask, quadrant == q) & group_mask;
    return votes;
}

// Reproduce the CPU's stable packing. Each quadrant's offset accounts for
// earlier tiles, and the count of matching lower lanes accounts for earlier
// observations in this tile. Every writer gets a distinct output position.
__device__ inline void scatterObservation(int* destination, int observation, int quadrant,
                                         unsigned lower_lanes, const Quadrants& votes,
                                         const int* counts, const int* offsets)
{
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (quadrant == q && counts[q] > 2)
            destination[offsets[q] + __popc(votes.masks[q] & lower_lanes)] = observation;
    }
}

// Score one pair of rank rows in observation order. This follows
// computeAdaptivePartitionMI in ../apmi.cpp. All Width lanes count and pack
// observations. Lane zero owns the split decision, stack writes, and MI sum.
// Real selects the score precision. Trace records the visits for CPU parity tests.
template <bool Trace, typename Real, int Width>
__device__ Result scoreWarp(const int* x, const int* y, int n, int limit, int* scratch, int lane,
                            unsigned group_mask, unsigned lower_lanes)
{
    // Map the CPU workspace arrays into the group's scratch slice. For each
    // pending partition, poc/kon bound its inclusive range in poradi and marg
    // stores inclusive rank bounds (xmin, ymin, xmax, ymax). poradi contains
    // 1-based observation IDs. apor and quadrant_scratch save a parent that
    // spans multiple tiles.
    int* poc = scratch;
    int* kon = poc + limit;
    int* marg = kon + limit;
    int* poradi = marg + 4 * static_cast<std::size_t>(limit);
    int* apor = poradi + n;
    auto* quadrant_scratch = reinterpret_cast<unsigned char*>(apor + n + 20);

    if (lane == 0) {
        poc[0] = 1;
        kon[0] = n;
        marg[0] = marg[limit] = 1;
        marg[2 * limit] = marg[3 * limit] = n;
    }
    for (int i = lane; i < n; i += Width)
        poradi[i] = i + 1;
    __syncwarp(group_mask);

    // pending is the CPU's npar, the number of entries in the LIFO stack.
    int pending = 1;
    int peak = 1;
    bool root = true;
    Real total = 0;
    std::uint64_t digest = Trace ? kTraceSeed : 0;
    while (pending > 0) {
        const int current = pending - 1;
        const int first = poc[current];
        const int last = kon[current];
        const int size = last - first + 1;
        const int xmin = marg[current];
        const int ymin = marg[current + limit];
        const int xmax = marg[current + 2 * limit];
        const int ymax = marg[current + 3 * limit];
        const int xmid = (xmin + xmax) / 2;
        const int ymid = (ymin + ymax) / 2;
        const bool single_tile = size <= Width;
        int counts[4] = {};
        Quadrants votes{};
        int observation = 0;
        int quadrant = -1;

        // Each lane classifies one observation per tile. The ballot masks
        // give every lane the same quadrant counts (NN on the CPU). A parent
        // that fits in one tile keeps its observations and votes in registers.
        for (int tile = 0; tile < size; tile += Width) {
            const int i = tile + lane;
            quadrant = -1;
            if (i < size) {
                observation = poradi[first + i - 1];
                const int k = observation - 1;
                quadrant = (x[k] <= xmid ? 0 : 2) + (y[k] <= ymid ? 0 : 1);
                if (!single_tile) {
                    apor[i] = observation;
                    quadrant_scratch[i] = static_cast<unsigned char>(quadrant);
                }
            }
            votes = voteQuadrants(quadrant, group_mask);
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                counts[q] += __popc(votes.masks[q]);
        }

        // The root always splits. Later partitions split when the chi-square
        // statistic exceeds 7.8 in FP64, as on CPU. Broadcast the decision.
        int split = root;
        if (!root) {
            if (lane == 0) {
                const double expected = size / 4.0;
                double sum = 0.0;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const double delta = counts[q] - expected;
                    sum += delta * delta;
                }
                split = 4 * sum / size > 7.8;
            }
            split = __shfl_sync(group_mask, split, 0, Width);
        }
        root = false;

        // Finish reading the parent before any lane overwrites poradi.
        // The optional trace has lane zero read the entire parent snapshot.
        __syncwarp(group_mask);
        if constexpr (Trace) {
            if (lane == 0) {
                traceValue(digest, first);
                traceValue(digest, last);
                traceValue(digest, xmin);
                traceValue(digest, ymin);
                traceValue(digest, xmax);
                traceValue(digest, ymax);
                const int* snapshot = single_tile ? poradi + first - 1 : apor;
                for (int i = 0; i < size; ++i)
                    traceValue(digest, snapshot[i]);
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    traceValue(digest, counts[q]);
                traceValue(digest, split);
            }
            __syncwarp(group_mask);
        }

        if (!split) {
            if (lane == 0)
                total += leafContribution<Real>(size, xmax - xmin + 1, ymax - ymin + 1);
            --pending;
            continue;
        }

        // Reserve ranges in quadrant order for children with more than two
        // observations. The other nonempty children are scored immediately below.
        int offsets[4];
        int next = first - 1;
        int child_count = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            offsets[q] = next;
            if (counts[q] > 2) {
                ++child_count;
                next += counts[q];
            }
        }
        // Replace the parent entry with its children. Check the resulting
        // stack size before writing any children into the workspace.
        const int next_pending = current + child_count;
        if (next_pending > limit)
            return {0.0, limit, Status::overflow, digest};
        if (next_pending > peak)
            peak = next_pending;

        if (single_tile) {
            scatterObservation(poradi, observation, quadrant, lower_lanes, votes, counts, offsets);
        } else {
            int tile_offsets[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                tile_offsets[q] = offsets[q];
            for (int tile = 0; tile < size; tile += Width) {
                const int i = tile + lane;
                const int q = i < size ? quadrant_scratch[i] : -1;
                const auto tile_votes = voteQuadrants(q, group_mask);
                const int sample = i < size ? apor[i] : 0;
                scatterObservation(poradi, sample, q, lower_lanes, tile_votes, counts, tile_offsets);
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    tile_offsets[j] += __popc(tile_votes.masks[j]);
            }
        }

        if (lane == 0) {
            int slot = current;
            // Push larger children and score small leaves in quadrant order,
            // as on the CPU. The LIFO stack visits the last child pushed first.
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int child_xmin = q < 2 ? xmin : xmid + 1;
                const int child_xmax = q < 2 ? xmid : xmax;
                const int child_ymin = (q & 1) == 0 ? ymin : ymid + 1;
                const int child_ymax = (q & 1) == 0 ? ymid : ymax;
                if (counts[q] > 2) {
                    poc[slot] = offsets[q] + 1;
                    kon[slot] = offsets[q] + counts[q];
                    marg[slot] = child_xmin;
                    marg[slot + limit] = child_ymin;
                    marg[slot + 2 * limit] = child_xmax;
                    marg[slot + 3 * limit] = child_ymax;
                    ++slot;
                } else if (counts[q] > 0) {
                    total += leafContribution<Real>(counts[q], child_xmax - child_xmin + 1,
                                                    child_ymax - child_ymin + 1);
                }
            }
        }
        pending = next_pending;
        // The next child can read each lane's scatter and lane zero's stack.
        __syncwarp(group_mask);
    }

    const double score = lane == 0 ? static_cast<double>(finishScore<Real>(total, n)) : 0.0;
    return {score, peak, isfinite(score) ? Status::ok : Status::nonfinite, digest};
}

} // namespace warp_detail

// Partition warps into Width-lane groups. Each group scores a sequence of pairs
// with a grid-stride loop, reusing its scratch slice. Lane zero writes the result.
template <bool Trace, typename Real, int Width = 32>
__global__ void scoreWarpTile(const int* ranks, int n, int limit, const Pair* pairs,
                              std::size_t pair_count, unsigned char* workspace,
                              std::size_t workspace_stride, Result* out)
{
    static_assert(Width == 4 || Width == 8 || Width == 16 || Width == warp_detail::warp_width);
    extern __shared__ __align__(16) unsigned char block_workspace[];
    const int warp_lane = threadIdx.x % warp_detail::warp_width;
    const int lane = warp_lane % Width;
    // Ballots use physical warp bits, even when a group has fewer than 32 lanes.
    const unsigned group_mask = warp_detail::groupMask<Width>(warp_lane - lane);
    const unsigned lower_lanes = (1u << warp_lane) - 1u;
    const auto block_group = threadIdx.x / Width;
    const auto groups_per_block = blockDim.x / Width;
    const auto worker = static_cast<std::size_t>(blockIdx.x) * groups_per_block + block_group;
    const auto worker_count = static_cast<std::size_t>(gridDim.x) * groups_per_block;
    auto* scratch = reinterpret_cast<int*>(workspace ? workspace + worker * workspace_stride
                                                    : block_workspace + block_group * workspace_stride);

    for (std::size_t i = worker; i < pair_count; i += worker_count) {
        const auto pair = pairs[i];
        const auto* x = ranks + static_cast<std::size_t>(pair.x) * n;
        const auto* y = ranks + static_cast<std::size_t>(pair.y) * n;
        const auto result = warp_detail::scoreWarp<Trace, Real, Width>(
            x, y, n, limit, scratch, lane, group_mask, lower_lanes);
        if (lane == 0)
            out[i] = result;
    }
}

} // namespace apmi_cuda

#endif
