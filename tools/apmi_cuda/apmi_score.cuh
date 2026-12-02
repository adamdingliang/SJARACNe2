#ifndef SJARACNE_APMI_SCORE_CUH
#define SJARACNE_APMI_SCORE_CUH

#include <cuda_runtime.h>

#include <cmath>
#include <type_traits>

namespace apmi_cuda {

template <typename Real>
__device__ inline Real scoreLog(Real value)
{
    static_assert(std::is_same_v<Real, double> || std::is_same_v<Real, float>);
    if constexpr (std::is_same_v<Real, float>)
        return ::logf(value);
    else
        return ::log(value);
}

// Preserve the CPU's multiply, divide, logarithm, and multiply order.
// Real changes the score arithmetic only; the split test remains in FP64.
template <typename Real>
__device__ inline Real leafContribution(int count, int nx, int ny)
{
    const Real population = static_cast<Real>(count);
    const Real area = static_cast<Real>(nx) * static_cast<Real>(ny);
    return population * scoreLog(population / area);
}

template <typename Real>
__device__ inline Real finishScore(Real sum, int n)
{
    const Real population = static_cast<Real>(n);
    return sum / population + scoreLog(population);
}

} // namespace apmi_cuda

#endif
