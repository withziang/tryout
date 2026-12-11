#include <mc/mc.cuh>

#include <cmath>
#include <cstdio>
#include <vector>

struct circle {
    double x, y, r;
};

struct arm {
    static constexpr int count = 2;
    static constexpr int points = 16;

    double upper = 1.0, fore = 1.0, margin = 0.05;
    circle obstacles[count] = {{0.0, 1.6, 0.3}, {1.3, 0.9, 0.25}};

    __host__ __device__ double clearance(double a, double b) const {
        double ex = upper * cos(a), ey = upper * sin(a);
        double tx = ex + fore * cos(a + b), ty = ey + fore * sin(a + b);
        double c = 1e9;
        for (int k = 0; k <= points; ++k) {
            double t = double(k) / points;
            double px[2] = {t * ex, ex + t * (tx - ex)};
            double py[2] = {t * ey, ey + t * (ty - ey)};
            for (int j = 0; j < 2; ++j)
                for (const auto& o : obstacles) c = fmin(c, hypot(px[j] - o.x, py[j] - o.y) - o.r);
        }
        return c;
    }

    __device__ double operator()(mc::path p) const {
        double length = 0, collision = 0;
        for (int i = 0; i < p.waypoints(); ++i) {
            if (i > 0)
                for (int d = 0; d < p.dims(); ++d) length += (p(i, d) - p(i - 1, d)) * (p(i, d) - p(i - 1, d));
            double gap = fmax(0.0, margin - clearance(p(i, 0), p(i, 1)));
            collision += gap * gap;
        }
        return length * (p.waypoints() - 1) + 1e4 * collision;
    }
};

int main() {
    constexpr int waypoints = 64;
    constexpr double pi = 3.14159265358979323846;

    std::vector<double> straight(2 * waypoints);
    for (int i = 0; i < waypoints; ++i) straight[2 * i] = pi * i / (waypoints - 1);

    arm a;
    auto r = mc::plan(a, straight, 2);

    double worst = 1e9;
    for (int i = 0; i < waypoints; ++i) {
        worst = std::fmin(worst, a.clearance(r.path[2 * i], r.path[2 * i + 1]));
        std::printf("%.6f,%.6f\n", r.path[2 * i], r.path[2 * i + 1]);
    }
    std::fprintf(stderr, "cost %.4f, clearance %.4f\n", r.cost, worst);
}
