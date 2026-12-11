#pragma once

#include <mc/detail.cuh>
#include <mc/rng.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mc {

class path {
public:
    __host__ __device__ path(const double* data, int waypoints, int dims) : data_(data), waypoints_(waypoints), dims_(dims) {}

    __host__ __device__ double operator()(int i, int d) const { return data_[i * dims_ + d]; }
    __host__ __device__ int waypoints() const { return waypoints_; }
    __host__ __device__ int dims() const { return dims_; }

private:
    const double* data_;
    int waypoints_;
    int dims_;
};

struct plan_options {
    unsigned samples = 4096;
    unsigned iterations = 200;
    double noise = 1.0;
    double decay = 0.98;
    double sharpness = 10;
    std::uint64_t seed = 0;
};

struct plan_result {
    std::vector<double> path;
    double cost;
};

namespace detail {

inline constexpr int modes = 6;

__host__ __device__ inline double bend(const double* c, int i, int waypoints) {
    double t = pi * i / (waypoints - 1);
    double v = 0;
    for (int k = 0; k < modes; ++k) v += c[k] * sin((k + 1) * t);
    return v;
}

template <class Cost>
__global__ void rollout(Cost cost, const double* nominal, int waypoints, int dims, unsigned samples, double noise,
                        std::uint64_t seed, std::uint64_t stream, double* coeffs, double* paths, double* costs) {
    unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= samples) return;

    double* c = coeffs + std::size_t(s) * dims * modes;
    double* p = paths + std::size_t(s) * waypoints * dims;

    rng r(seed, stream + s);
    for (int k = 0; k < dims * modes; ++k) c[k] = s == 0 ? 0.0 : noise * r.normal() / (k % modes + 1);

    for (int i = 0; i < waypoints; ++i)
        for (int d = 0; d < dims; ++d) p[i * dims + d] = nominal[i * dims + d] + bend(c + d * modes, i, waypoints);

    costs[s] = cost(path(p, waypoints, dims));
}

}

template <class Cost>
plan_result plan(Cost cost, std::vector<double> nominal, int dims, plan_options o = {}) {
    if (dims <= 0 || nominal.size() % dims != 0) throw std::invalid_argument("mc::plan: path size must be a multiple of dims");
    int waypoints = static_cast<int>(nominal.size() / dims);
    if (waypoints < 3) throw std::invalid_argument("mc::plan: path needs at least 3 waypoints");
    if (o.samples < 2) throw std::invalid_argument("mc::plan: samples must be at least 2");

    std::size_t width = std::size_t(dims) * detail::modes;
    auto nominal_d = detail::allocate<double>(nominal.size());
    auto coeffs_d = detail::allocate<double>(o.samples * width);
    auto paths_d = detail::allocate<double>(o.samples * nominal.size());
    auto costs_d = detail::allocate<double>(o.samples);

    std::vector<double> coeffs(o.samples * width), costs(o.samples), mean(width);
    plan_result best{nominal, std::numeric_limits<double>::infinity()};
    double noise = o.noise;
    unsigned block = 128, grid = (o.samples + block - 1) / block;

    for (unsigned it = 0;; ++it) {
        detail::upload(nominal_d.get(), nominal.data(), nominal.size());
        detail::rollout<<<grid, block>>>(cost, nominal_d.get(), waypoints, dims, o.samples, noise, o.seed,
                                         std::uint64_t(it) * o.samples, coeffs_d.get(), paths_d.get(), costs_d.get());
        detail::check(cudaGetLastError());
        detail::download(costs.data(), costs_d.get(), costs.size());

        if (costs[0] < best.cost) best = {nominal, costs[0]};
        if (it == o.iterations) break;

        detail::download(coeffs.data(), coeffs_d.get(), coeffs.size());
        auto [lo, hi] = std::minmax_element(costs.begin(), costs.end());
        double range = *hi - *lo, low = *lo, total = 0;
        std::fill(mean.begin(), mean.end(), 0.0);
        for (unsigned s = 0; s < o.samples; ++s) {
            double w = range > 0 ? std::exp(-o.sharpness * (costs[s] - low) / range) : 1.0;
            total += w;
            for (std::size_t k = 0; k < width; ++k) mean[k] += w * coeffs[s * width + k];
        }
        for (auto& m : mean) m /= total;

        for (int i = 1; i + 1 < waypoints; ++i)
            for (int d = 0; d < dims; ++d) nominal[i * dims + d] += detail::bend(mean.data() + d * detail::modes, i, waypoints);
        noise *= o.decay;
    }

    return best;
}

}
