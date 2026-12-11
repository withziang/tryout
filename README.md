# mc

Header-only Monte Carlo on the GPU: estimation and trajectory planning.

## Estimate

```cpp
#include <mc/mc.cuh>

struct quarter_circle {
    __device__ double operator()(mc::rng& r) const {
        double x = r.uniform(), y = r.uniform();
        return x * x + y * y <= 1.0 ? 4.0 : 0.0;
    }
};

auto r = mc::estimate(quarter_circle{}, 1ull << 30);
```

`r.mean` is the estimate, `r.error` its standard error. Results are deterministic for a given sample count and seed.

## Plan

```cpp
struct cost {
    __device__ double operator()(mc::path p) const;
};

auto r = mc::plan(cost{}, straight_line, dims);
```

`mc::plan` bends the path with thousands of smooth random perturbations per iteration, scores them in parallel and moves toward the cheap ones. Endpoints stay fixed. See `examples/arm.cu` for a two-joint arm avoiding obstacles.

## Build

```sh
cmake -B build
cmake --build build
ctest --test-dir build
```

Requires CUDA 11+ and CMake 3.24+.
