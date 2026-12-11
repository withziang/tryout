#include <mc/mc.cuh>

#include <cstdio>

struct quarter_circle {
    __device__ double operator()(mc::rng& r) const {
        double x = r.uniform(), y = r.uniform();
        return x * x + y * y <= 1.0 ? 4.0 : 0.0;
    }
};

int main() {
    auto r = mc::estimate(quarter_circle{}, 1ull << 30);
    std::printf("pi ~ %.8f +/- %.8f\n", r.mean, r.error);
}
