#pragma once

#include <curand_kernel.h>

#include <cstdint>

namespace mc {

class rng {
public:
    __device__ rng(std::uint64_t seed, std::uint64_t stream) { curand_init(seed, stream, 0, &state_); }

    __device__ double uniform() { return curand_uniform_double(&state_); }
    __device__ double normal() { return curand_normal_double(&state_); }

private:
    curandStatePhilox4_32_10_t state_;
};

}
