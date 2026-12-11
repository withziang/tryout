#include <mc/mc.cuh>

#include <cmath>
#include <cstdio>
#include <vector>

struct detour {
    double x = 0.5, y = 0.0, r = 0.2;

    __host__ __device__ double clearance(double px, double py) const { return hypot(px - x, py - y) - r; }

    __device__ double operator()(mc::path p) const {
        double length = 0, collision = 0;
        for (int i = 0; i < p.waypoints(); ++i) {
            if (i > 0) {
                double dx = p(i, 0) - p(i - 1, 0), dy = p(i, 1) - p(i - 1, 1);
                length += dx * dx + dy * dy;
            }
            double gap = fmax(0.0, 0.02 - clearance(p(i, 0), p(i, 1)));
            collision += gap * gap;
        }
        return length * (p.waypoints() - 1) + 1e4 * collision;
    }
};

int main() {
    constexpr int waypoints = 32;
    std::vector<double> straight(2 * waypoints);
    for (int i = 0; i < waypoints; ++i) straight[2 * i] = double(i) / (waypoints - 1);

    detour d;
    auto a = mc::plan(d, straight, 2), b = mc::plan(d, straight, 2);

    bool ok = a.path == b.path && a.path.front() == 0.0 && a.path[2 * waypoints - 2] == 1.0 && a.cost < 2.0;
    for (int i = 0; i < waypoints; ++i) ok = ok && d.clearance(a.path[2 * i], a.path[2 * i + 1]) > 0;

    std::printf("%s cost %.4f\n", ok ? "ok" : "fail", a.cost);
    return ok ? 0 : 1;
}
