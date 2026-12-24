// optimised CPU paths for the G/S/O ablation. the original path (run_cpu in cpu.cpp) is untouched and
// is used whenever grid=uniform, kernel=scalar, order=input
#include "cpu_schedule.hpp"
#include "cpu_search.hpp"
#include "cpu_skip.hpp"
#include "thread_profile.hpp"
#include <omp.h>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace imls{

bool cpu_has_avx2(){
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

// G: subdivide dense level-1 cells and regroup their points by sub-cell (counting sort inside each segment)
Adaptive build_adaptive(const std::vector<Point>& pts, const Grid& grid, const Options& o){
    const Params& g = grid.p;
    Adaptive a;
    a.off = grid.offsets;
    a.ids = grid.ids;
    const size_t cells = grid.offsets.size() - 1;
    a.sub_base.assign(cells, -1);
    a.s.assign(cells, 1);
    std::vector<int> tmp, bucket;
    for(size_t c = 0; c < cells; c++){
        const int b = a.off[c];
        const int e = a.off[c + 1];
        const int n = e - b;
        if(!n)
            continue;

        // denser cells are cut finer; sqrt because points lie on a surface
        const int s = o.subdiv_fixed > 0 ? o.subdiv_fixed
                                         : std::clamp(int(std::floor(std::sqrt(double(n) / o.subdiv_target))), 1, o.subdiv_max);
        if(s <= 1)
            continue;
        const int x = int(c % g.nx);
        const int y = int((c / g.nx) % g.ny);
        const int z = int(c / (size_t(g.nx) * g.ny));
        const float lx = g.ox + x * g.h;
        const float ly = g.oy + y * g.h;
        const float lz = g.oz + z * g.h;
        const float hs = g.h / s;
        const int nsub = s * s * s;

        // sub-cell of every point, then counts per sub-cell
        bucket.resize(n);
        std::vector<int> count(nsub + 1, 0);
        for(int j = 0; j < n; j++){
            const Point& p = pts[a.ids[b + j]];
            const int i0 = clampi(int(std::floor((p.x - lx) / hs)), 0, s - 1);
            const int j0 = clampi(int(std::floor((p.y - ly) / hs)), 0, s - 1);
            const int k0 = clampi(int(std::floor((p.z - lz) / hs)), 0, s - 1);
            bucket[j] = (k0 * s + j0) * s + i0;
            ++count[bucket[j] + 1];
        }
        for(int k = 1; k <= nsub; k++)
            count[k] += count[k - 1];

        // sub-cell offsets are absolute positions inside the level-1 segment
        a.sub_base[c] = int(a.sub_off.size());
        a.s[c] = uint8_t(s);
        for(int k = 0; k <= nsub; k++)
            a.sub_off.push_back(b + count[k]);
        tmp.assign(a.ids.begin() + b, a.ids.begin() + e);
        std::vector<int> cursor(count.begin(), count.end() - 1);
        for(int j = 0; j < n; j++)
            a.ids[b + cursor[bucket[j]]++] = tmp[j];
        ++a.subdivided_cells;
        a.subcells += nsub;
        a.subdivided_points += n;
    }
    return a;
}

// S: copy the points into SoA in the given order
Soa build_soa(const std::vector<Point>& pts, const std::vector<int>& ids){
    Soa s;
    const size_t n = ids.size();
    for(auto* v : {&s.x, &s.y, &s.z, &s.nx, &s.ny, &s.nz})
        v->resize(n);
    for(size_t j = 0; j < n; j++){
        const Point& p = pts[ids[j]];
        s.x[j] = p.x;
        s.y[j] = p.y;
        s.z[j] = p.z;
        s.nx[j] = p.nx;
        s.ny[j] = p.ny;
        s.nz[j] = p.nz;
    }
    return s;
}

namespace{

// spread the low 21 bits so that bit i moves to bit 3i (one coordinate of a Morton code)
uint64_t spread3(uint64_t v){
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2) & 0x1249249249249249ULL;
    return v;
}

// O: execution order of the queries along a Z-order curve over their bounding box
std::vector<int> morton_order(const std::vector<Query>& qs){
    double lo[3] = {1e300, 1e300, 1e300};
    double hi[3] = {-1e300, -1e300, -1e300};
    for(auto q : qs){
        const double a[3] = {q.x, q.y, q.z};
        for(int k = 0; k < 3; k++){
            lo[k] = std::min(lo[k], a[k]);
            hi[k] = std::max(hi[k], a[k]);
        }
    }
    std::vector<std::pair<uint64_t, int>> key(qs.size());
    for(size_t i = 0; i < qs.size(); i++){
        const double a[3] = {qs[i].x, qs[i].y, qs[i].z};
        uint64_t m = 0;
        for(int k = 0; k < 3; k++){
            const double t = hi[k] > lo[k] ? (a[k] - lo[k]) / (hi[k] - lo[k]) : 0.;
            m |= spread3(uint64_t(std::min(t, 1.) * 2097151.)) << k;
        }
        key[i] = {m, int(i)};
    }
    std::sort(key.begin(), key.end());
    std::vector<int> perm(qs.size());
    for(size_t i = 0; i < qs.size(); i++)
        perm[i] = key[i].second;
    return perm;
}

// scalar accumulator over the original AoS points (through ids)
struct AosAcc{
    const Point* p;
    const int* ids;
    Query q;
    const Params* g;
    float num = 0, den = 0;
    int count = 0;

    void range(int b, int e){
        for(int j = b; j < e; j++)
            contribution(p[ids[j]], q, *g, num, den, count);
    }
    void culled(){}
};

// scalar accumulator over the SoA copy (same arithmetic as contribution())
struct SoaAcc{
    const Soa* s;
    Query q;
    const Params* g;
    float num = 0, den = 0;
    int count = 0;

    void range(int b, int e){
        for(int j = b; j < e; j++){
            const float x = q.x - s->x[j];
            const float y = q.y - s->y[j];
            const float z = q.z - s->z[j];
            const float d2 = x * x + y * y + z * z;
            if(d2 <= g->r2){
                const float w = expf(-d2 * g->inv2sigma2);
                num += w * (s->nx[j] * x + s->ny[j] * y + s->nz[j] * z);
                den += w;
                ++count;
            }
        }
    }
    void culled(){}
};

// diagnostics only: candidates tested, ranges visited and boxes culled
struct CountAcc{
    long long cand = 0, ranges = 0, culled_n = 0;

    void range(int b, int e){
        cand += e - b;
        ++ranges;
    }
    void culled(){
        ++culled_n;
    }
};

template<class Acc>
void eval_scalar(const EvalCtx& c, int k, Acc acc){
    const Query q = c.qs[k];
    const int id = c.perm ? c.perm[k] : k;
    acc.q = q;
    visit(c, q, acc);
    finish(acc.num, acc.den, acc.count, *c.g, c.field[id], c.valid[id]);
}

} // namespace

Output run_cpu_opt(const std::vector<Point>& pts, const std::vector<Query>& qs, const Grid& grid, const Options& o){
    if(o.kernel == "simd" && !cpu_has_avx2())
        throw std::runtime_error("--kernel simd needs a CPU with AVX2 and FMA");
    Output r;
    auto t = Clock::now();
    r.field.resize(qs.size());
    r.valid.resize(qs.size());
    r.allocation_ms = elapsed(t);

    // structure: adaptive index and/or SoA copy, built once per run (outside core timing, like the grid)
    t = Clock::now();
    Adaptive ad;
    if(o.grid == "adaptive")
        ad = build_adaptive(pts, grid, o);
    const std::vector<int>& order_ids = o.grid == "adaptive" ? ad.ids : grid.ids;
    Soa soa;
    if(o.kernel != "scalar")
        soa = build_soa(pts, order_ids);
    r.structure_ms = elapsed(t);

    // --skip-empty cell: support table over the level-1 grid, also counted in structure
    const bool skip_empty = o.skip_empty == "cell";
    SkipTable skip;
    if(skip_empty){
        t = Clock::now();
        skip = build_skip_table(grid);
        r.skip_table_ms = elapsed(t);
        r.structure_ms += r.skip_table_ms;
        r.skip_supported_cells = skip.supported_cells;
    }


    // query order: one sort, timed separately; queries are copied into execution order
    t = Clock::now();
    std::vector<int> perm;
    std::vector<Query> sorted;
    if(o.order == "morton"){
        perm = morton_order(qs);
        sorted.resize(qs.size());
        for(size_t k = 0; k < qs.size(); k++)
            sorted[k] = qs[perm[k]];
    }
    r.order_ms = elapsed(t);

    EvalCtx c;
    c.g = &grid.p;
    c.adaptive = o.grid == "adaptive";
    c.off = c.adaptive ? ad.off.data() : grid.offsets.data();
    c.ids = order_ids.data();
    c.sub_base = ad.sub_base.data();
    c.s = ad.s.data();
    c.sub_off = ad.sub_off.data();
    c.pts = pts.data();
    c.soa = &soa;
    c.qs = perm.empty() ? qs.data() : sorted.data();
    c.perm = perm.empty() ? nullptr : perm.data();
    c.field = r.field.data();
    c.valid = r.valid.data();

    // evaluator for execution position k (k = original index unless --order morton)
    const int kind = o.kernel == "simd" ? 2 : (o.kernel == "soa" ? 1 : 0);
    auto one = [&](int k){
        if(kind == 2)
            eval_query_avx2(c, k);
        else if(kind == 1)
            eval_scalar(c, k, SoaAcc{&soa, {}, &grid.p});
        else
            eval_scalar(c, k, AosAcc{pts.data(), order_ids.data(), {}, &grid.p});
    };
    // work estimate of execution position k: the original 27-cell c(x) (comparable across variants)
    auto cost = [&](int k){
        return cost_one(grid.offsets.data(), c.qs[k], grid.p);
    };
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    if(o.mode != "serial"){
#pragma omp parallel
        {
#pragma omp single
            r.actual_threads = omp_get_num_threads();
        }
    }
    const int n = int(qs.size());
    CostSchedule schedule(o.mode == "omp-cost" ? n : 0, r.actual_threads);

    // c(x) = 0: write the invalid result at the ORIGINAL query index (execution position k -> perm[k])
    auto one_skip = [&](int k){
        if(!has_support(skip, c.qs[k], grid.p)){
            const int id = c.perm ? c.perm[k] : k;
            c.field[id] = 0;
            c.valid[id] = 0;
            return;
        }
        one(k);
    };

    // timed repetitions for one evaluator; the skip test is chosen once outside the loop, so timed(one, cost)
    // has no added runtime branch
    auto timed = [&](auto&& eval, auto&& cost){
        const auto t0 = Clock::now();
        for(int rep = -o.warmup; rep < o.repeat; rep++){
            double estimate_ms = 0, group_ms = 0, evaluate_ms = 0;
            const auto ts = Clock::now();
            if(o.mode == "serial"){
                for(int k = 0; k < n; k++)
                    eval(k);
            }
            else if(o.mode == "omp-static"){
#pragma omp parallel for schedule(static)
                for(int k = 0; k < n; k++)
                    eval(k);
            }
            else if(o.mode == "omp-dynamic"){
#pragma omp parallel for schedule(dynamic, o.chunk)
                for(int k = 0; k < n; k++)
                    eval(k);
            }
            else if(o.mode == "omp-guided"){
#pragma omp parallel for schedule(guided, o.chunk)
                for(int k = 0; k < n; k++)
                    eval(k);
            }
            else if(o.mode == "omp-cost"){
                cost_static_repetition(n, r.actual_threads, cost, eval, schedule, estimate_ms, group_ms, evaluate_ms,
                                       o.cost_overhead);
            }
            else
                throw std::runtime_error("invalid CPU mode");
            const double ms = elapsed(ts);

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
        for(int k = 0; k < n; k++)
            r.skip_skipped_queries += has_support(skip, c.qs[k], grid.p) ? 0 : 1;

    // diagnostics outside timing: candidates actually tested per query under this structure (indexed by
    // ORIGINAL query id, so _cost.bin stays comparable), ranges visited and boxes culled
    r.variant_costs.assign(qs.size(), 0);
    for(int k = 0; k < n; k++){
        CountAcc counter;
        visit(c, c.qs[k], counter);
        const int id = c.perm ? c.perm[k] : k;
        r.variant_costs[id] = int(counter.cand);
        r.diag.candidates += counter.cand;
        r.diag.ranges += counter.ranges;
        r.diag.culled += counter.culled_n;
    }
    r.diag.subdivided_cells = ad.subdivided_cells;
    r.diag.subcells = ad.subcells;
    r.diag.subdivided_point_fraction = pts.empty() ? 0. : double(ad.subdivided_points) / pts.size();
    r.exec_order = perm;
    return r;
}

} // namespace imls
