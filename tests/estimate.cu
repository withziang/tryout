#include <mc/mc.cuh>

#include <cmath>
#include <cstdio>

struct uniform {
    __device__ double operator()(mc::rng& r) const { return r.uniform(); }
};

struct quarter_circle {
    __device__ double operator()(mc::rng& r) const {
        double x = r.uniform(), y = r.uniform();
        return x * x + y * y <= 1.0 ? 4.0 : 0.0;
    }
};

template <class F>
bool near(F f, double expected) {
    auto r = mc::estimate(f, 1ull << 24, 42);
    return std::abs(r.mean - expected) < 5 * r.error;
}

int main() {
    bool ok = near(uniform{}, 0.5) && near(quarter_circle{}, 3.14159265358979323846);
    auto a = mc::estimate(uniform{}, 1000, 7), b = mc::estimate(uniform{}, 1000, 7);
    ok = ok && a.mean == b.mean;
    std::puts(ok ? "ok" : "fail");
    return ok ? 0 : 1;
}
