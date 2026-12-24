#pragma once
// omp-cost: cost-aware static schedule (C1).
// static keeps queries contiguous and has no runtime scheduling, but splits them by count, so one thread can get
// all the dense queries. omp-cost keeps the contiguous ranges and splits them by estimated work instead:
//   1. estimate  work[k] = c(x_k) + per-query overhead            (parallel)
//   2. group     exclusive prefix sum of work, then range bounds  (parallel scan + binary search)
//   3. evaluate  thread t takes the contiguous range [bounds[t], bounds[t+1])
// all three steps run in every timed repetition, like the GPU cost estimate and grouping.
#include "imls.hpp"
#include <omp.h>
#include <algorithm>
#include <vector>

namespace imls{

// default per-query work that does not depend on c(x) (cell lookups, finish), in candidate-test units;
// Options::cost_overhead (--cost-overhead) overrides it. Any value >= 1 keeps empty queries (c = 0) from being
// free, so the prefix sum is strictly increasing
constexpr long long kQueryOverhead = 16;

// bounds[t] = first k with prefix[k] >= total * t / parts, so every part holds about total / parts work.
// prefix has n + 1 entries (prefix[0] = 0, prefix[n] = total); bounds gets parts + 1 entries
inline void cost_bounds(const std::vector<long long>& prefix, int n, int parts, std::vector<int>& bounds){
    const long long total = prefix[n];
    bounds.assign(parts + 1, n);
    for(int t = 0; t < parts; t++){
        const long long target = total * t / parts;
        bounds[t] = int(std::lower_bound(prefix.begin(), prefix.begin() + n + 1, target) - prefix.begin());
    }
}

// work arrays of omp-cost, allocated once outside the timed repetitions
struct CostSchedule{
    std::vector<long long> work, prefix, block_sum;
    std::vector<int> bounds;

    // block_sum is indexed by the team size, which never exceeds omp_get_max_threads()
    CostSchedule(int n, int parts)
        : work(n), prefix(n + 1), block_sum(std::max(parts, omp_get_max_threads()) + 1), bounds(parts + 1){}
};

// one timed repetition of omp-cost over `parts` ranges (parts = the team size measured before timing).
// cost(k) returns c(x) of execution position k, one(k) evaluates it
template<class Cost, class One>
void cost_static_repetition(int n, int parts, Cost&& cost, One&& one, CostSchedule& s,
                            double& estimate_ms, double& group_ms, double& evaluate_ms, long long overhead = kQueryOverhead){
    // step 1: estimate the work of every query
    auto t = Clock::now();
#pragma omp parallel for schedule(static)
    for(int k = 0; k < n; k++)
        s.work[k] = cost(k) + overhead;
    estimate_ms = elapsed(t);

    // step 2: parallel exclusive prefix sum of the work
    t = Clock::now();
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int team = omp_get_num_threads();
        const int lo = int((long long)n * tid / team);
        const int hi = int((long long)n * (tid + 1) / team);

        // each thread sums its own block
        long long sum = 0;
        for(int k = lo; k < hi; k++)
            sum += s.work[k];
        s.block_sum[tid + 1] = sum;
#pragma omp barrier

        // one thread scans the block sums (team entries); the implicit barrier publishes them
#pragma omp single
        {
            s.block_sum[0] = 0;
            for(int b = 1; b <= team; b++)
                s.block_sum[b] += s.block_sum[b - 1];
        }

        // each thread writes its block of the prefix, starting from the sum of the blocks before it
        long long running = s.block_sum[tid];
        for(int k = lo; k < hi; k++){
            s.prefix[k] = running;
            running += s.work[k];
        }
        if(tid == team - 1)
            s.prefix[n] = running;
    }
    cost_bounds(s.prefix, n, parts, s.bounds);
    group_ms = elapsed(t);

    // step 3: every thread evaluates its contiguous range (the stride covers a smaller team than expected)
    t = Clock::now();
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int team = omp_get_num_threads();
        for(int part = tid; part < parts; part += team){
            for(int k = s.bounds[part]; k < s.bounds[part + 1]; k++)
                one(k);
        }
    }
    evaluate_ms = elapsed(t);
}

} // namespace imls
