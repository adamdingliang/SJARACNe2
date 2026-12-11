#ifndef SJARACNE_APMI_CUDA_TRACE_H
#define SJARACNE_APMI_CUDA_TRACE_H

#include <cstdint>

namespace apmi_cuda
{
// Non-cryptographic fingerprint of the integer state of visited partitions.
constexpr std::uint64_t kTraceSeed = 14695981039346656037ULL;

#ifdef __CUDACC__
__host__ __device__
#endif
inline void traceValue(std::uint64_t& trace, int value)
{
   trace = (trace ^ static_cast<std::uint32_t>(value)) * 1099511628211ULL;
}

extern thread_local std::uint64_t cpu_trace;
}

#endif
