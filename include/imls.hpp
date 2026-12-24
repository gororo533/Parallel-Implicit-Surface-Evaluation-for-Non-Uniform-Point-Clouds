#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifndef IMLS_VERSION
#define IMLS_VERSION "2.0.0"
#endif

// functions shared by the CPU and the GPU are compiled for both sides under nvcc
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

namespace imls{

using Clock = std::chrono::steady_clock;

// milliseconds elapsed since t
inline double elapsed(Clock::time_point t){
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// binary records: a point is position + unit normal, a query is a position
struct Point{
    float x, y, z, nx, ny, nz;
};
struct Query{
    float x, y, z;
};
static_assert(sizeof(Point) == 24 && sizeof(Query) == 12, "Binary record layout");

// grid origin, cell edge h (= radius), squared radius, Gaussian factor 1/(2 sigma^2) and grid dimensions
struct Params{
    float ox, oy, oz, h, r2, inv2sigma2, eps;
    int nx, ny, nz, min_neighbors;
};

// uniform grid in CSR form: points of cell c are ids[offsets[c] .. offsets[c+1])
struct Grid{
    Params p{};
    std::vector<int> offsets, ids;
};

// command line options (defaults = the original code paths)
struct Options{
    std::string points, queries, mode = "serial", out = "results/run";
    float radius = .08f, sigma = .04f, eps = 1e-8f, atol = 2e-5f, rtol = 2e-4f;
    int threads = 8, chunk = 16, repeat = 15, warmup = 3, block = 256;
    int bin_low = 64, bin_high = 256, warp_threshold = 256, min_neighbors = 1;
    int max_cells = 20000000, device = 0;
    bool check = false, profile_stages = false, profile_threads = false;

    // CUDA point layout: "sorted" = points copied into CSR order (no ids[] gather); "indexed" = original points[ids[j]];
    // "soa" = six float arrays in CSR order; "soa4" = float4 positions + float4 normals in CSR order;
    // "indexed-soa" = six float arrays in input order, read at the original point IDs
    std::string gpu_layout = "sorted";
    // CUDA query order: "input" as given; "cell" = counting sort by grid cell on the GPU first (not for cuda-cell)
    std::string gpu_order = "input";
    // cuda-cell candidate sharing: "shuffle" (6 warp shuffles per point) or "shared" (per-warp shared-memory tile)
    std::string cell_stage = "shuffle";
    // cuda-cell: split a cell into work items of at most cell_chunk queries (0 = one item per cell)
    int cell_chunk = 0;
    // CUDA classes of cuda-binned / cuda-adaptive / cuda-multi: one stream per class ("multi") or all on one stream ("single")
    std::string gpu_streams = "multi";
    // cuda-multi: target candidates per lane, and the c(x) from which a whole block serves one query
    int lane_work = 32, block_threshold = 8192;

    // CPU optimisation ablation (defaults = original code path)
    std::string grid = "uniform", kernel = "scalar", order = "input";
    float subdiv_target = 32.f;
    int subdiv_max = 4, subdiv_fixed = 0;
    // CPU: "cell" writes queries with c(x) = 0 as invalid without a search (cpu_skip.hpp); "none" = original
    std::string skip_empty = "none";
    // omp-cost: per-query work that does not depend on c(x), in candidate-test units (--cost-overhead)
    long long cost_overhead = 16;
};

struct CpuDiag{
    long long candidates = 0, ranges = 0, culled = 0, subcells = 0;
    int subdivided_cells = 0;
    double subdivided_point_fraction = 0;
};

struct Output{
    std::vector<float> field;
    std::vector<uint8_t> valid;
    std::vector<int> costs;
    std::vector<double> estimate, group, evaluate, core, reorder;
    std::vector<double> histogram_ms, prefix_ms, compaction_ms, dispatch_host_ms;
    std::vector<int> bin_counts;
    double context_ms = 0, allocation_ms = 0, h2d_ms = 0, d2h_ms = 0, backend_wall_ms = 0, structure_ms = 0, order_ms = 0;
    std::vector<int> variant_costs, exec_order;
    CpuDiag diag;
    // --skip-empty cell: table build time (also in structure_ms), padded cells with support, queries skipped
    double skip_table_ms = 0;
    long long skip_supported_cells = 0, skip_skipped_queries = 0;
    // cuda-cell: number of grid cells that hold at least one query
    int active_cells = 0;
    // --profile-threads: per repetition, per thread (separate pass; see thread_profile.hpp)
    std::vector<std::vector<double>> thread_busy_ms;
    std::vector<std::vector<long long>> thread_queries, thread_candidates;
    std::string device = "CPU";
    int actual_threads = 1, runtime_version = 0, driver_version = 0, sm_count = 0, compute_major = 0, compute_minor = 0;
};

// flat index of cell (x, y, z)
HD inline int flat(int x, int y, int z, const Params& p){
    return (z * p.ny + y) * p.nx + x;
}

// cell of a query; it may lie one cell outside the grid (the padding ring), farther queries have no candidates.
// clipping before the float-to-int conversion also handles distant finite queries safely
HD inline bool query_cell(Query q, const Params& p, int& x, int& y, int& z){
    const float a = (q.x - p.ox) / p.h;
    const float b = (q.y - p.oy) / p.h;
    const float c = (q.z - p.oz) / p.h;
    if(!(a >= -1 && a < float(p.nx) + 1 && b >= -1 && b < float(p.ny) + 1 && c >= -1 && c < float(p.nz) + 1))
        return false;
    x = int(floorf(a));
    y = int(floorf(b));
    z = int(floorf(c));
    return true;
}

// add one candidate point: radius test, Gaussian weight and the point-to-tangent-plane distance
HD inline void contribution(Point p, Query q, const Params& g, float& num, float& den, int& count){
    const float x = q.x - p.x;
    const float y = q.y - p.y;
    const float z = q.z - p.z;
    const float d2 = x * x + y * y + z * z;
    if(d2 <= g.r2){
        const float w = expf(-d2 * g.inv2sigma2);
        num += w * (p.nx * x + p.ny * y + p.nz * z);
        den += w;
        ++count;
    }
}

// f(x) = num / den when the query has enough support, otherwise invalid with value 0
HD inline void finish(float num, float den, int count, const Params& g, float& value, uint8_t& valid){
    valid = (count >= g.min_neighbors && den > g.eps) ? 1 : 0;
    value = valid ? num / den : 0.f;
}

// c(x): candidate points in the 27 cells around the query (the cost estimate used for scheduling)
HD inline int cost_one(const int* offsets, Query q, const Params& g){
    int gx, gy, gz;
    int total = 0;
    if(!query_cell(q, g, gx, gy, gz))
        return 0;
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
                const int c = flat(x, y, z, g);
                total += offsets[c + 1] - offsets[c];
            }
        }
    }
    return total;
}

// reference evaluation of one query: visit the 27 cells in order and accumulate every candidate
HD inline void eval_one(const Point* points, const int* offsets, const int* ids, Query q, const Params& g,
                        float& value, uint8_t& valid){
    int gx, gy, gz;
    int count = 0;
    float num = 0, den = 0;
    if(!query_cell(q, g, gx, gy, gz)){
        value = 0;
        valid = 0;
        return;
    }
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
                const int c = flat(x, y, z, g);
                for(int j = offsets[c]; j < offsets[c + 1]; j++)
                    contribution(points[ids[j]], q, g, num, den, count);
            }
        }
    }
    finish(num, den, count, g, value, valid);
}

Grid build_grid(const std::vector<Point>&, const Options&);
Output run_cpu(const std::vector<Point>&, const std::vector<Query>&, const Grid&, const Options&);
Output run_cpu_opt(const std::vector<Point>&, const std::vector<Query>&, const Grid&, const Options&);

// true when any G/S/O ablation switch is on (the base path stays the unmodified original code)
inline bool cpu_variant(const Options& o){
    return o.grid != "uniform" || o.kernel != "scalar" || o.order != "input";
}

#ifdef IMLS_HAS_CUDA
Output run_cuda(const std::vector<Point>&, const std::vector<Query>&, const Grid&, const Options&);
std::string device_info();
#endif

} // namespace imls
