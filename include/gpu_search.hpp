#pragma once
// search helpers for the CUDA kernels. they are host+device so the GPU traversals can be replayed on the
// host in tests; CPU paths keep using eval_one/cost_one from imls.hpp unchanged.
//
// row ranges: the three x-neighbours (x-1, x, x+1) of one (y, z) row are consecutive flat cells, so their CSR
// ranges are contiguous. the 27-cell search of eval_one is therefore 9 row ranges, visited in the same order
// (dz outer, dy inner) with the same candidates; only the loop structure changes
#include "imls.hpp"

// unroll only in device code (host compilers would warn about the pragma)
#if defined(__CUDA_ARCH__)
#define IMLS_UNROLL _Pragma("unroll")
#else
#define IMLS_UNROLL
#endif

// forced inlining keeps the fixed-size arrays and the Point loads in registers (no local-memory frame)
#if defined(__CUDACC__)
#define IMLS_FI HD __forceinline__
#else
#define IMLS_FI inline
#endif

namespace imls{

// CSR [b, e) per row, k = (dz+1)*3 + (dy+1)
struct Rows{
    int b[9], e[9];
};

// the 9 row ranges around cell (gx, gy, gz); the cell may be in the padding ring (gx in [-1, nx])
IMLS_FI void row_ranges_at(const int* off, int gx, int gy, int gz, const Params& g, Rows& r){
    // gx is in [-1, nx], so x0 <= x1 always holds
    const int x0 = gx - 1 < 0 ? 0 : gx - 1;
    const int x1 = gx + 1 >= g.nx ? g.nx - 1 : gx + 1;
    IMLS_UNROLL
    for(int k = 0; k < 9; k++){
        const int y = gy + k % 3 - 1;
        const int z = gz + k / 3 - 1;
        const bool inside = y >= 0 && y < g.ny && z >= 0 && z < g.nz;
        r.b[k] = inside ? off[flat(x0, y, z, g)] : 0;
        r.e[k] = inside ? off[flat(x1, y, z, g) + 1] : 0;
    }
}

// row ranges of a query; false when the query lies outside the padded grid (no candidates, as in eval_one)
IMLS_FI bool row_ranges(const int* off, Query q, const Params& g, Rows& r){
    int gx, gy, gz;
    if(!query_cell(q, g, gx, gy, gz))
        return false;
    row_ranges_at(off, gx, gy, gz, g, r);
    return true;
}

// same value as cost_one (sum of the 27 cell counts), with 18 offset loads instead of 54
IMLS_FI int cost_rows(const int* off, Query q, const Params& g){
    Rows r;
    int total = 0;
    if(!row_ranges(off, q, g, r))
        return 0;
    IMLS_UNROLL
    for(int k = 0; k < 9; k++)
        total += r.e[k] - r.b[k];
    return total;
}

// sorted layout: points are stored in CSR order, so candidate j is points[j] (no ids[] gather)
template<bool Sorted>
IMLS_FI Point candidate(const Point* p, const int* ids, int j){
    if constexpr(Sorted)
        return p[j];
    else
        return p[ids[j]];
}

// thread-per-query evaluation; candidate order and arithmetic match eval_one
template<bool Sorted>
IMLS_FI void eval_rows(const Point* p, const int* ids, const int* off, Query q, const Params& g, float& value, uint8_t& valid){
    Rows r;
    float num = 0, den = 0;
    int count = 0;
    if(row_ranges(off, q, g, r)){
        IMLS_UNROLL
        for(int k = 0; k < 9; k++){
            for(int j = r.b[k]; j < r.e[k]; j++)
                contribution(candidate<Sorted>(p, ids, j), q, g, num, den, count);
        }
    }
    finish(num, den, count, g, value, valid);
}

// lane-packed traversal for cooperative lanes: the 9 row ranges form one virtual sequence 0..total-1, and lane l
// of an L-lane group takes positions l, l+L, ... so the group needs ceil(total/L) iterations instead of
// sum_k ceil(len_k/L). position v maps to CSR index v + (b[m] - start[m]) for the range m containing v; that
// offset is built as a prefix sum of per-range steps, so the lookup is branch-free and needs no dynamic array
// indexing (registers only)
struct Packed{
    int start[9], step[9], shift0, total;
};

IMLS_FI void pack(const Rows& r, Packed& p){
    int s = 0;
    int prev = 0;
    IMLS_UNROLL
    for(int k = 0; k < 9; k++){
        const int delta = r.b[k] - s;
        p.start[k] = s;
        p.step[k] = k ? delta - prev : 0;
        if(!k)
            p.shift0 = delta;
        prev = delta;
        s += r.e[k] - r.b[k];
    }
    p.total = s;
}

// starts are non-decreasing, so for v in range m every start[k] <= v has k <= m and the steps telescope to
// b[m] - start[m]; empty ranges (start[k] == start[k+1]) cancel out
IMLS_FI int packed_index(const Packed& p, int v){
    int j = v + p.shift0;
    IMLS_UNROLL
    for(int k = 1; k < 9; k++)
        j += v >= p.start[k] ? p.step[k] : 0;
    return j;
}

// cuda-cell: key of a query cell in the padded grid ((nx+2) x (ny+2) x (nz+2), the ring holds cells -1 and n)
IMLS_FI int padded_key(int gx, int gy, int gz, const Params& g){
    return ((gz + 1) * (g.ny + 2) + (gy + 1)) * (g.nx + 2) + (gx + 1);
}

IMLS_FI void decode_padded(int key, const Params& g, int& gx, int& gy, int& gz){
    const int px = key % (g.nx + 2);
    const int rest = key / (g.nx + 2);
    gx = px - 1;
    gy = rest % (g.ny + 2) - 1;
    gz = rest / (g.ny + 2) - 1;
}

// cuda-multi granularity classes: 0 = one thread, 1..4 = a group of 4 / 8 / 16 / 32 lanes, 5 = a whole block.
// lanes are chosen so each lane tests about lane_work candidates; very heavy queries get a block
constexpr int kMultiClasses = 6;

IMLS_FI int multi_class(int cost, int lane_work, int block_threshold){
    if(cost >= block_threshold)
        return 5;
    const long long lanes = ((long long)cost + lane_work - 1) / lane_work;
    if(lanes <= 1)
        return 0;
    if(lanes <= 4)
        return 1;
    if(lanes <= 8)
        return 2;
    if(lanes <= 16)
        return 3;
    return 4;
}

// lanes per query of a cuda-multi class (the block class is sized by the launch)
IMLS_FI int multi_lanes(int cls){
    return cls == 0 ? 1 : (cls == 1 ? 4 : (cls == 2 ? 8 : (cls == 3 ? 16 : 32)));
}

} // namespace imls
