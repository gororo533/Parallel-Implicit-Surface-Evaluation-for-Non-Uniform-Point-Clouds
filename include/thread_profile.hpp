#pragma once
// --profile-threads: a separate instrumented pass after the timed repetitions (core samples are untouched).
// each OpenMP thread records how long it worked, how many queries it took and how many candidate tests (c(x),
// the original 27-cell count) those queries contained, under the run's own schedule and chunk. comparing the
// time and work distributions separates schedule-induced imbalance from hardware effects (SMT, P/E cores, frequency)
#include "cpu_schedule.hpp"
#include "imls.hpp"
#include <omp.h>
#include <algorithm>
#include <vector>

namespace imls{

// one(k) evaluates execution position k; cost(k) returns its candidate count (precomputed, outside timing)
template<class One, class Cost>
void profile_threads(const Options& o, int n, One&& one, Cost&& cost, Output& r){
    if(!o.profile_threads || o.mode.rfind("omp", 0) != 0)
        return;
    const int threads = r.actual_threads;
    std::vector<long long> candidates_of(n);
    for(int k = 0; k < n; k++)
        candidates_of[k] = cost(k);

    // omp-cost: the same contiguous ranges the timed run builds from c(x) + overhead
    std::vector<int> bounds;
    if(o.mode == "omp-cost"){
        std::vector<long long> prefix(n + 1, 0);
        for(int k = 0; k < n; k++)
            prefix[k + 1] = prefix[k] + candidates_of[k] + o.cost_overhead;
        cost_bounds(prefix, n, threads, bounds);
    }
    else{
        // same schedule as the timed loop; static without a chunk is the default block partition (chunk <= 0)
        const omp_sched_t kind = o.mode == "omp-static" ? omp_sched_static
                               : o.mode == "omp-dynamic" ? omp_sched_dynamic : omp_sched_guided;
        omp_set_schedule(kind, o.mode == "omp-static" ? 0 : o.chunk);
    }

    const int reps = std::min(o.repeat, 5);
    for(int rep = 0; rep < reps; rep++){
        std::vector<double> busy(threads, 0);
        std::vector<long long> queries(threads, 0), candidates(threads, 0);
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const auto start = Clock::now();
            long long my_queries = 0;
            long long my_candidates = 0;
            if(o.mode == "omp-cost"){
                const int team = omp_get_num_threads();
                for(int part = tid; part < threads; part += team){
                    for(int k = bounds[part]; k < bounds[part + 1]; k++){
                        one(k);
                        ++my_queries;
                        my_candidates += candidates_of[k];
                    }
                }
            }
            else{
                // nowait: each thread stops its clock when its own share is done, not at the barrier
#pragma omp for schedule(runtime) nowait
                for(int k = 0; k < n; k++){
                    one(k);
                    ++my_queries;
                    my_candidates += candidates_of[k];
                }
            }
            busy[tid] = elapsed(start);
            queries[tid] = my_queries;
            candidates[tid] = my_candidates;
        }
        r.thread_busy_ms.push_back(busy);
        r.thread_queries.push_back(queries);
        r.thread_candidates.push_back(candidates);
    }
}

} // namespace imls
