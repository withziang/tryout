#pragma once

#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace mc {

class rng {
public:
    __device__ rng(std::uint64_t seed, std::uint64_t stream) { curand_init(seed, stream, 0, &state_); }

    __device__ double uniform() { return curand_uniform_double(&state_); }
    __device__ double normal() { return curand_normal_double(&state_); }

private:
    curandStatePhilox4_32_10_t state_;
};

struct result {
    double mean;
    double error;
    std::uint64_t samples;
};

namespace detail {

inline constexpr unsigned block = 256;
inline constexpr unsigned max_grid = 1024;

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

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

    double* raw = nullptr;
    detail::check(cudaMalloc(&raw, 2 * grid * sizeof(double)));
    std::unique_ptr<double, decltype(&cudaFree)> device(raw, &cudaFree);

    detail::sample<<<grid, detail::block>>>(f, n, seed, device.get());
    detail::check(cudaGetLastError());

    std::vector<double> host(2 * grid);
    detail::check(cudaMemcpy(host.data(), device.get(), host.size() * sizeof(double), cudaMemcpyDeviceToHost));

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
