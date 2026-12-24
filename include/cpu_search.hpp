#pragma once
// CPU-only search structures and evaluators for the optimisation ablation:
//   G  adaptive two-level grid + conservative culling   (--grid adaptive)
//   S  points reordered to SoA + AVX2 kernel             (--kernel simd; --kernel soa = SoA scalar)
//   O  queries processed in Morton order                 (--order morton)
// the visitor templates live in an anonymous namespace so the AVX2 translation unit (compiled with
// -mavx2 -mfma) and the generic one never share an instantiation
#include "imls.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

namespace imls{

// structure of arrays: each coordinate and normal component is contiguous, so 8 points load with one AVX2 load
struct Soa{
    std::vector<float> x, y, z, nx, ny, nz;
};

// two-level grid. level 1 is the original cell grid (edge = radius). a level-1 cell with n points is
// split into s^3 sub-cells, s = clamp(floor(sqrt(n / target)), 1, smax): points lie on a 2-D surface,
// so the points per sub-cell scale with 1/s^2. coarse segments keep the original CSR boundaries;
// points are only permuted inside a segment, grouped by sub-cell
struct Adaptive{
    std::vector<int> off, ids;       // level-1 CSR (same boundaries as Grid::offsets), point order
    std::vector<int> sub_base;       // per level-1 cell: start in sub_off, -1 when s == 1
    std::vector<uint8_t> s;          // per level-1 cell subdivision
    std::vector<int> sub_off;        // concatenated absolute offsets, s^3+1 per subdivided cell
    int subdivided_cells = 0;
    long long subcells = 0, subdivided_points = 0;
};

// everything an evaluator needs for one query, shared by all threads (read-only except field/valid)
struct EvalCtx{
    const Params* g = nullptr;
    bool adaptive = false;
    const int* off = nullptr;        // level-1 CSR offsets into the point order below
    const int* ids = nullptr;        // point order -> original point index (AoS kernel)
    const int* sub_base = nullptr;
    const uint8_t* s = nullptr;
    const int* sub_off = nullptr;
    const Point* pts = nullptr;
    const Soa* soa = nullptr;        // points already in `ids` order
    const Query* qs = nullptr;       // queries in execution order
    const int* perm = nullptr;       // execution position -> original query index (nullptr = identity)
    float* field = nullptr;
    uint8_t* valid = nullptr;
};

Adaptive build_adaptive(const std::vector<Point>& pts, const Grid& grid, const Options& o);
Soa build_soa(const std::vector<Point>& pts, const std::vector<int>& ids);
bool cpu_has_avx2();
void eval_query_avx2(const EvalCtx& c, int k);   // defined in cpu_simd.cpp

namespace{

// squared distance from q to the box [l, h] (0 inside the box)
inline float mind2_box(Query q, float lx, float ly, float lz, float hx, float hy, float hz){
    const float dx = std::fmax(std::fmax(lx - q.x, q.x - hx), 0.f);
    const float dy = std::fmax(std::fmax(ly - q.y, q.y - hy), 0.f);
    const float dz = std::fmax(std::fmax(lz - q.z, q.z - hz), 0.f);
    return dx * dx + dy * dy + dz * dz;
}

inline int clampi(int v, int lo, int hi){
    return v < lo ? lo : (v > hi ? hi : v);
}

// original 27-cell search, no culling (identical candidate set to eval_one)
template<class Acc>
inline void visit_uniform(const EvalCtx& c, Query q, Acc& acc){
    const Params& g = *c.g;
    int gx, gy, gz;
    if(!query_cell(q, g, gx, gy, gz))
        return;
    for(int dz = -1; dz <= 1; dz++){
        const int z = gz + dz;
        if(z < 0 || z >= g.nz)
            continue;
        for(int dy = -1; dy <= 1; dy++){
            const int y = gy + dy;
            if(y < 0 || y >= g.ny)
                continue;
            for(int dx = -1; dx <= 1; dx++){
                const int x = gx + dx;
                if(x < 0 || x >= g.nx)
                    continue;
                const int cell = flat(x, y, z, g);
                if(c.off[cell] < c.off[cell + 1])
                    acc.range(c.off[cell], c.off[cell + 1]);
            }
        }
    }
}

// same 27 level-1 cells, but cells / sub-cells whose box cannot contain a point within the radius are
// skipped. boxes are widened by eps so float rounding of the cell assignment can never drop a point
template<class Acc>
inline void visit_adaptive(const EvalCtx& c, Query q, Acc& acc){
    const Params& g = *c.g;
    int gx, gy, gz;
    if(!query_cell(q, g, gx, gy, gz))
        return;
    const float eps = 1e-4f * g.h;
    const float r = std::sqrt(g.r2);
    for(int dz = -1; dz <= 1; dz++){
        const int z = gz + dz;
        if(z < 0 || z >= g.nz)
            continue;
        for(int dy = -1; dy <= 1; dy++){
            const int y = gy + dy;
            if(y < 0 || y >= g.ny)
                continue;
            for(int dx = -1; dx <= 1; dx++){
                const int x = gx + dx;
                if(x < 0 || x >= g.nx)
                    continue;
                const int cell = flat(x, y, z, g);
                const int b = c.off[cell];
                const int e = c.off[cell + 1];
                if(b == e)
                    continue;

                // cull the whole level-1 cell when its box is out of range
                const float lx = g.ox + x * g.h;
                const float ly = g.oy + y * g.h;
                const float lz = g.oz + z * g.h;
                if(mind2_box(q, lx - eps, ly - eps, lz - eps, lx + g.h + eps, ly + g.h + eps, lz + g.h + eps) > g.r2){
                    acc.culled();
                    continue;
                }
                const int s = c.s[cell];
                if(s == 1){
                    acc.range(b, e);
                    continue;
                }

                // only the sub-cells overlapping the query's bounding box, each culled by its own box
                const float hs = g.h / s;
                const int x0 = clampi(int(std::floor((q.x - r - eps - lx) / hs)), 0, s - 1);
                const int x1 = clampi(int(std::floor((q.x + r + eps - lx) / hs)), 0, s - 1);
                const int y0 = clampi(int(std::floor((q.y - r - eps - ly) / hs)), 0, s - 1);
                const int y1 = clampi(int(std::floor((q.y + r + eps - ly) / hs)), 0, s - 1);
                const int z0 = clampi(int(std::floor((q.z - r - eps - lz) / hs)), 0, s - 1);
                const int z1 = clampi(int(std::floor((q.z + r + eps - lz) / hs)), 0, s - 1);
                const int* so = c.sub_off + c.sub_base[cell];
                for(int k = z0; k <= z1; k++){
                    for(int j = y0; j <= y1; j++){
                        for(int i = x0; i <= x1; i++){
                            const int idx = (k * s + j) * s + i;
                            const int sb = so[idx];
                            const int se = so[idx + 1];
                            if(sb == se)
                                continue;
                            const float sx = lx + i * hs;
                            const float sy = ly + j * hs;
                            const float sz = lz + k * hs;
                            if(mind2_box(q, sx - eps, sy - eps, sz - eps, sx + hs + eps, sy + hs + eps, sz + hs + eps) > g.r2){
                                acc.culled();
                                continue;
                            }
                            acc.range(sb, se);
                        }
                    }
                }
            }
        }
    }
}

template<class Acc>
inline void visit(const EvalCtx& c, Query q, Acc& acc){
    if(c.adaptive)
        visit_adaptive(c, q, acc);
    else
        visit_uniform(c, q, acc);
}

} // namespace

} // namespace imls
