#pragma once

#include <mc/detail.cuh>
#include <mc/rng.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mc {

struct result {
    double mean;
    double error;
    std::uint64_t samples;
};

namespace detail {

inline constexpr unsigned block = 256;
inline constexpr unsigned max_grid = 1024;

template <class F>
__global__ void sample(F f, std::uint64_t n, std::uint64_t seed, double* out) {
    __shared__ double sum[block];
    __shared__ double sq[block];

    std::uint64_t id = std::uint64_t(blockIdx.x) * block + threadIdx.x;
    std::uint64_t stride = std::uint64_t(gridDim.x) * block;
    rng r(seed, id);

    double s = 0, q = 0;
    for (std::uint64_t i = id; i < n; i += stride) {
        double x = f(r);
        s += x;
        q += x * x;
    }
    sum[threadIdx.x] = s;
    sq[threadIdx.x] = q;
    __syncthreads();

    for (unsigned k = block / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) {
            sum[threadIdx.x] += sum[threadIdx.x + k];
            sq[threadIdx.x] += sq[threadIdx.x + k];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = sum[0];
        out[2 * blockIdx.x + 1] = sq[0];
    }
}

}

template <class F>
result estimate(F f, std::uint64_t n, std::uint64_t seed = 0) {
    if (n == 0) throw std::invalid_argument("mc::estimate: n must be positive");

    auto grid = static_cast<unsigned>(std::min<std::uint64_t>(detail::max_grid, (n + detail::block - 1) / detail::block));
    auto device = detail::allocate<double>(2 * grid);

    detail::sample<<<grid, detail::block>>>(f, n, seed, device.get());
    detail::check(cudaGetLastError());

    std::vector<double> host(2 * grid);
    detail::download(host.data(), device.get(), host.size());

    double s = 0, q = 0;
    for (unsigned i = 0; i < grid; ++i) {
        s += host[2 * i];
        q += host[2 * i + 1];
    }

    double mean = s / n;
    double var = n > 1 ? std::max(0.0, (q - s * mean) / (n - 1)) : 0.0;
    return {mean, std::sqrt(var / n), n};
}

}
