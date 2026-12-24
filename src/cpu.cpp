// CPU baseline: CSR grid construction, serial and OpenMP query-parallel evaluation
#include "cpu_schedule.hpp"
#include "cpu_skip.hpp"
#include "imls.hpp"
#include "thread_profile.hpp"
#include <omp.h>
#include <climits>
#include <stdexcept>

namespace imls{

// uniform grid with cell edge = radius, stored as CSR (counting sort of the points by cell)
Grid build_grid(const std::vector<Point>& points, const Options& o){
    // bounding box of the cloud
    float lo[3] = {points[0].x, points[0].y, points[0].z};
    float hi[3] = {lo[0], lo[1], lo[2]};
    for(auto p : points){
        const float a[3] = {p.x, p.y, p.z};
        for(int k = 0; k < 3; k++){
            lo[k] = std::min(lo[k], a[k]);
            hi[k] = std::max(hi[k], a[k]);
        }
    }

    // one cell of padding on each side, plus one for rounding of the upper bound
    auto dim = [&](int k){
        const double d = std::ceil((double(hi[k]) - lo[k]) / o.radius) + 3;
        if(!std::isfinite(d) || d > o.max_cells)
            throw std::runtime_error("grid dimension too large; normalize input or increase radius");
        return int(d);
    };
    Grid result;
    result.p = {lo[0] - o.radius, lo[1] - o.radius, lo[2] - o.radius, o.radius, o.radius * o.radius,
                1.f / (2 * o.sigma * o.sigma), o.eps, dim(0), dim(1), dim(2), o.min_neighbors};
    auto& g = result.p;
    const size_t cells = size_t(g.nx) * g.ny * g.nz;
    if(cells > size_t(o.max_cells) || cells > INT_MAX - 1)
        throw std::runtime_error("grid too large; increase radius / --max-cells carefully");

    auto cell = [&](Point p){
        int x, y, z;
        if(!query_cell({p.x, p.y, p.z}, g, x, y, z) || x < 0 || y < 0 || z < 0 || x >= g.nx || y >= g.ny || z >= g.nz)
            throw std::runtime_error("coordinate precision cannot represent radius at input scale; center/normalize data");
        return flat(x, y, z, g);
    };

    // count points per cell, prefix-sum the counts into offsets, then place every point id
    result.offsets.assign(cells + 1, 0);
    for(auto p : points)
        ++result.offsets[cell(p) + 1];
    for(size_t c = 1; c < result.offsets.size(); c++)
        result.offsets[c] += result.offsets[c - 1];
    result.ids.resize(points.size());
    auto cursor = result.offsets;
    for(size_t i = 0; i < points.size(); i++)
        result.ids[cursor[cell(points[i])]++] = int(i);
    return result;
}

Output run_cpu(const std::vector<Point>& pts, const std::vector<Query>& qs, const Grid& g, const Options& o){
    // ablation paths (G/S/O); the code below is the unmodified baseline
    if(cpu_variant(o))
        return run_cpu_opt(pts, qs, g, o);

    Output r;
    const auto allocation = Clock::now();
    r.field.resize(qs.size());
    r.valid.resize(qs.size());
    r.allocation_ms = elapsed(allocation);

    // fixed team size; record how many threads OpenMP actually gives
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    if(o.mode != "serial"){
#pragma omp parallel
        {
#pragma omp single
            r.actual_threads = omp_get_num_threads();
        }
    }

    // queries are independent: every iteration writes only field[i] and valid[i], so no locking is needed
    const int n = int(qs.size());
    auto one = [&](int i){
        eval_one(pts.data(), g.offsets.data(), g.ids.data(), qs[i], g.p, r.field[i], r.valid[i]);
    };
    auto cost = [&](int i){
        return cost_one(g.offsets.data(), qs[i], g.p);
    };
    CostSchedule schedule(o.mode == "omp-cost" ? n : 0, r.actual_threads);

    // --skip-empty cell: support table built once, outside core timing (counted in structure like G's index)
    const bool skip_empty = o.skip_empty == "cell";
    SkipTable skip;
    if(skip_empty){
        const auto ts = Clock::now();
        skip = build_skip_table(g);
        r.skip_table_ms = elapsed(ts);
        r.structure_ms += r.skip_table_ms;
        r.skip_supported_cells = skip.supported_cells;
    }
    // c(x) = 0: the same field = 0, valid = 0 that eval_one gives, without the 27-cell search
    auto one_skip = [&](int i){
        if(!has_support(skip, qs[i], g.p)){
            r.field[i] = 0;
            r.valid[i] = 0;
            return;
        }
        one(i);
    };

    // timed repetitions for one evaluator; the skip test is chosen once outside the loop, so timed(one, cost)
    // has no added runtime branch
    auto timed = [&](auto&& eval, auto&& cost){
        const auto t0 = Clock::now();
        for(int rep = -o.warmup; rep < o.repeat; rep++){
            double estimate_ms = 0, group_ms = 0, evaluate_ms = 0;
            const auto t = Clock::now();
            if(o.mode == "serial"){
                for(int i = 0; i < n; i++)
                    eval(i);
            }
            else if(o.mode == "omp-static"){
                // equal query counts per thread, decided before the loop
#pragma omp parallel for schedule(static)
                for(int i = 0; i < n; i++)
                    eval(i);
            }
            else if(o.mode == "omp-dynamic"){
                // threads take the next chunk when they finish, absorbing uneven c(x)
#pragma omp parallel for schedule(dynamic, o.chunk)
                for(int i = 0; i < n; i++)
                    eval(i);
            }
            else if(o.mode == "omp-guided"){
                // large chunks first, shrinking towards o.chunk
#pragma omp parallel for schedule(guided, o.chunk)
                for(int i = 0; i < n; i++)
                    eval(i);
            }
            else if(o.mode == "omp-cost"){
                // contiguous ranges of equal estimated work (cpu_schedule.hpp)
                cost_static_repetition(n, r.actual_threads, cost, eval, schedule, estimate_ms, group_ms, evaluate_ms,
                                       o.cost_overhead);
            }
            else
                throw std::runtime_error("invalid CPU mode");
            const double ms = elapsed(t);

            if(rep >= 0){
                r.evaluate.push_back(o.mode == "omp-cost" ? evaluate_ms : ms);
                r.core.push_back(ms);
                r.estimate.push_back(estimate_ms);
                r.group.push_back(group_ms);
            }
        }
        r.backend_wall_ms = elapsed(t0);

        profile_threads(o, n, eval, cost, r);
    };
    if(skip_empty)
        timed(one_skip, cost);
    else
        timed(one, cost);

    // outside timing: how many queries the table skipped
    if(skip_empty)
        for(int i = 0; i < n; i++)
            r.skip_skipped_queries += has_support(skip, qs[i], g.p) ? 0 : 1;
    return r;
}

} // namespace imls
