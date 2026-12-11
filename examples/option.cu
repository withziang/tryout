#include <mc/mc.cuh>

#include <cmath>
#include <cstdio>

struct european_call {
    double spot, strike, rate, vol, time;

    __device__ double operator()(mc::rng& r) const {
        double st = spot * exp((rate - 0.5 * vol * vol) * time + vol * sqrt(time) * r.normal());
        return exp(-rate * time) * fmax(st - strike, 0.0);
    }
};

int main() {
    auto r = mc::estimate(european_call{100, 100, 0.05, 0.2, 1}, 1ull << 28);
    std::printf("call ~ %.6f +/- %.6f\n", r.mean, r.error);
}
