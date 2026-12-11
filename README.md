# mc

Header-only Monte Carlo trajectory planning on the GPU.

```cpp
#include <mc/mc.cuh>

struct cost {
    __device__ double operator()(mc::path p) const;
};

auto r = mc::plan(cost{}, straight_line, dims);
```

`mc::plan` bends the path with thousands of smooth random perturbations per iteration, scores them in parallel and moves toward the cheap ones. Endpoints stay fixed and results are deterministic for a given seed. See `examples/arm.cu` for a two-joint arm avoiding obstacles.

## Build

```sh
cmake -B build
cmake --build build
ctest --test-dir build
```

Requires CUDA 11+ and CMake 3.24+.
