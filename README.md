# mc

Header-only Monte Carlo estimation on the GPU.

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

## Build

```sh
cmake -B build
cmake --build build
ctest --test-dir build
```

Requires CUDA 11+ and CMake 3.24+.
