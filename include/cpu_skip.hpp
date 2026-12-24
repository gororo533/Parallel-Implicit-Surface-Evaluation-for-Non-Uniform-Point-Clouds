#pragma once
// --skip-empty cell: queries with c(x) = 0 (no point in their 27 cells) are written as invalid without a search.
// nb has one byte per cell of the padded grid (cell coordinates -1 .. n on each axis, stored at +1):
// nb = 1 iff at least one of the cell's 27 neighbours, clipped to the grid, holds a point. Then
//   !query_cell(q) || nb[cell(q) + 1] == 0   <=>   cost_one(q) == 0
// and such a query ends in finish() with count = 0, den = 0, i.e. field = 0, valid = 0 for any min_neighbors.
// the table is a separable dilation (width 3 along x, y, z) of the padded occupancy, O(cells)
#include "imls.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace imls{

struct SkipTable{
    int X = 0, Y = 0, Z = 0;          // padded dimensions nx + 2, ny + 2, nz + 2
    std::vector<uint8_t> nb;
    long long supported_cells = 0;    // padded cells with nb = 1
};

inline SkipTable build_skip_table(const Grid& grid){
    const Params& g = grid.p;
    SkipTable t;
    t.X = g.nx + 2;
    t.Y = g.ny + 2;
    t.Z = g.nz + 2;
    auto at = [&](int x, int y, int z){
        return (size_t(z) * t.Y + y) * t.X + x;
    };

    // padded occupancy: cell (x, y, z) of the grid is stored at (x + 1, y + 1, z + 1); the outer ring stays 0
    std::vector<uint8_t> a(size_t(t.X) * t.Y * t.Z, 0), b(a.size(), 0);
    for(int z = 0; z < g.nz; z++)
        for(int y = 0; y < g.ny; y++)
            for(int x = 0; x < g.nx; x++){
                const int c = flat(x, y, z, g);
                a[at(x + 1, y + 1, z + 1)] = grid.offsets[c + 1] > grid.offsets[c] ? 1 : 0;
            }

    // max over {-1, 0, +1} along one axis; neighbours outside the padded grid count as empty
    auto dilate = [&](const std::vector<uint8_t>& in, std::vector<uint8_t>& out, int axis){
        const size_t stride = axis == 0 ? 1 : (axis == 1 ? size_t(t.X) : size_t(t.X) * t.Y);
        for(int z = 0; z < t.Z; z++)
            for(int y = 0; y < t.Y; y++)
                for(int x = 0; x < t.X; x++){
                    const int pos = axis == 0 ? x : (axis == 1 ? y : z);
                    const int len = axis == 0 ? t.X : (axis == 1 ? t.Y : t.Z);
                    const size_t i = at(x, y, z);
                    uint8_t v = in[i];
                    if(pos > 0)
                        v |= in[i - stride];
                    if(pos + 1 < len)
                        v |= in[i + stride];
                    out[i] = v;
                }
    };
    dilate(a, b, 0);
    dilate(b, a, 1);
    dilate(a, b, 2);
    t.nb = std::move(b);
    for(uint8_t v : t.nb)
        t.supported_cells += v;
    return t;
}

// false when the query's 27 cells hold no point (same query_cell as eval_one, no separate float arithmetic)
inline bool has_support(const SkipTable& t, Query q, const Params& p){
    int x, y, z;
    if(!query_cell(q, p, x, y, z))
        return false;
    return t.nb[(size_t(z + 1) * t.Y + size_t(y + 1)) * t.X + size_t(x + 1)] != 0;
}

} // namespace imls
