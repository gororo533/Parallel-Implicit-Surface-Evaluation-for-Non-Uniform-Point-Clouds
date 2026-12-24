// CUDA backends of the IMLS field evaluation.
//   cuda           one thread per query
//   cuda-warp      one warp per query (lane-packed traversal + shuffle reduction)
//   cuda-binned    cost estimate -> 3 cost classes -> one thread-per-query launch per class      (P1)
//   cuda-adaptive  2 classes: light queries thread-per-query, heavy queries warp-per-query       (P2)
//   cuda-multi     6 classes: thread, 4 / 8 / 16 / 32 lanes or a whole block per query by c(x)    (G2 + G3)
//   cuda-cell      queries sorted by grid cell; one warp per cell streams the shared candidates (G1)
// the class launches of binned / adaptive / multi run on one stream each (--gpu-streams multi, G4)
// optional switches (defaults keep the original code paths):
//   --gpu-layout soa|soa4  structure-of-arrays points; the normal is loaded only after the radius test passes
//   --gpu-layout indexed-soa  input-order structure-of-arrays points addressed through the CSR point IDs
//   --gpu-order cell       counting-sort the queries by grid cell before evaluation, then scatter the results back
//   --cell-stage shared    cuda-cell stages each candidate tile in shared memory instead of 6 warp shuffles per point
#include <cuda_runtime.h>
#include "gpu_search.hpp"
#include "imls.hpp"
#include <climits>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace imls{

// throw with the CUDA error string when a runtime call fails
#define CK(expr)                                                                                       \
    do{                                                                                                \
        const cudaError_t imls_cuda_status_ = (expr);                                                  \
        if(imls_cuda_status_ != cudaSuccess)                                                           \
            throw std::runtime_error(std::string(#expr) + ": " + cudaGetErrorString(imls_cuda_status_)); \
    }while(0)

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarp = 32;
constexpr int kMaxBins = kMultiClasses;       // cuda-multi has the most classes
constexpr int kScanThreads = 256;             // elements scanned by one block of the cell-key scan

// owning device buffer
template<class T>
struct Device{
    T* p = nullptr;

    explicit Device(size_t n){
        CK(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    }
    ~Device(){
        if(p)
            cudaFree(p);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void upload(const std::vector<T>& v){
        CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& v){
        CK(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
    }
    // asynchronous zero fill of the first n elements on the legacy default stream
    void zero(size_t n){
        CK(cudaMemsetAsync(p, 0, n * sizeof(T)));
    }
};

struct Event{
    cudaEvent_t e{};

    Event(){
        CK(cudaEventCreate(&e));
    }
    ~Event(){
        cudaEventDestroy(e);
    }
    void record(cudaStream_t s = 0){
        CK(cudaEventRecord(e, s));
    }
};

// non-blocking stream: it never synchronizes implicitly with the default stream, so fork/join is explicit
struct Stream{
    cudaStream_t s{};

    Stream(){
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }
    ~Stream(){
        cudaStreamDestroy(s);
    }
};

static float diff(Event& a, Event& b){
    float ms;
    CK(cudaEventElapsedTime(&ms, a.e, b.e));
    return ms;
}

// how a cost c(x) becomes a class: binned 3 classes [0,low) [low,high) [high,inf), adaptive 2 classes split at high,
// multi 6 granularity classes (gpu_search.hpp). host and device share it, so the host audit uses the same rule
struct Classifier{
    int kind;                    // 0 binned, 1 adaptive, 2 multi
    int low, high;
    int lane_work, block_threshold;
};

HD inline int classify(int cost, const Classifier& c){
    if(c.kind == 0)
        return cost < c.low ? 0 : (cost < c.high ? 1 : 2);
    if(c.kind == 1)
        return cost >= c.high ? 1 : 0;
    return multi_class(cost, c.lane_work, c.block_threshold);
}

inline int class_count(const Classifier& c){
    return c.kind == 0 ? 3 : (c.kind == 1 ? 2 : kMultiClasses);
}

// ---------------------------------------------------------------- scheduling: cost classes (P1, P2, multi)

// step 1: c(x) of every query from 18 CSR offsets (no point data is read)
__global__ void estimate_cost(const Query* q, int n, const int* off, Params g, int* cost){
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        cost[i] = cost_rows(off, q[i], g);
}

// step 2: queries per class. every warp votes with __ballot_sync and lane 0 adds the popcount, so there is one
// shared atomic per warp and class instead of one per query. the loop runs per warp (base is warp-uniform), so
// every lane takes part in each full-mask ballot; blockDim is a multiple of 32
__global__ void histogram(const int* cost, int n, Classifier cls, int bins, int* counts){
    __shared__ int block_hist[kMaxBins];
    if(int(threadIdx.x) < bins)
        block_hist[threadIdx.x] = 0;
    __syncthreads();

    const int lane = threadIdx.x & 31;
    for(int base = blockIdx.x * blockDim.x + (threadIdx.x & ~31); base < n; base += blockDim.x * gridDim.x){
        const int i = base + lane;
        const int b = i < n ? classify(cost[i], cls) : -1;
        for(int k = 0; k < bins; k++){
            const unsigned votes = __ballot_sync(kFullMask, b == k);
            if(lane == 0 && votes)
                atomicAdd(&block_hist[k], __popc(votes));
        }
    }
    __syncthreads();
    if(int(threadIdx.x) < bins && block_hist[threadIdx.x])
        atomicAdd(&counts[threadIdx.x], block_hist[threadIdx.x]);
}

// step 3: start of every class in the queue (a handful of classes, one thread is enough)
__global__ void prefix_classes(const int* counts, int bins, int* starts, int* cursor){
    if(threadIdx.x == 0){
        int sum = 0;
        for(int b = 0; b < bins; b++){
            starts[b] = sum;
            cursor[b] = sum;
            sum += counts[b];
        }
    }
}

// step 4: block-aggregated compaction. each tile of blockDim queries reserves one contiguous slot range per class
// with a single global atomic, and ranks queries inside the tile by warp ballot + an exclusive scan over the warps.
// contention drops from one atomic per query to one per (tile, class), and inside a tile the queue keeps input
// order, so spatially ordered queries stay adjacent within a class (tile order between blocks is nondeterministic)
__global__ void scatter_ids(const int* cost, int n, Classifier cls, int bins, int* cursor, int* queue){
    __shared__ int warp_off[32][kMaxBins];
    __shared__ int tile_base[kMaxBins];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;

    // block-uniform loop: every thread reaches every __syncthreads
    for(int tile = blockIdx.x * blockDim.x; tile < n; tile += blockDim.x * gridDim.x){
        const int i = tile + threadIdx.x;
        const int b = i < n ? classify(cost[i], cls) : -1;

        // rank inside the warp = lanes below with the same class
        int rank = 0;
        for(int k = 0; k < bins; k++){
            const unsigned votes = __ballot_sync(kFullMask, b == k);
            if(lane == 0)
                warp_off[warp_id][k] = __popc(votes);
            if(b == k)
                rank = __popc(votes & below);
        }
        __syncthreads();

        // one thread per class: exclusive scan over the warps, then reserve the tile's slots
        if(int(threadIdx.x) < bins){
            const int k = threadIdx.x;
            int sum = 0;
            for(int w = 0; w < warps; w++){
                const int c = warp_off[w][k];
                warp_off[w][k] = sum;
                sum += c;
            }
            tile_base[k] = sum ? atomicAdd(&cursor[k], sum) : 0;
        }
        __syncthreads();

        if(b >= 0)
            queue[tile_base[b] + warp_off[warp_id][b] + rank] = i;
        __syncthreads();        // warp_off / tile_base are rewritten by the next tile
    }
}

// ---------------------------------------------------------------- point layouts
// L = kIndexed: points[ids[j]]; kSorted: AoS copy in CSR order (points[j], 24 B per point);
// kSoA: six float arrays in CSR order; kSoA4: float4 positions + float4 normals in CSR order;
// kIndexedSoA: six float arrays in input order, gathered by ids[j].
// The CSR-ordered SoA layouts read the normal only when d2 <= r^2.
constexpr int kIndexed = 0, kSorted = 1, kSoA = 2, kSoA4 = 3, kIndexedSoA = 4;

struct Pts{
    const Point* aos = nullptr;
    const int* ids = nullptr;
    const float *x = nullptr, *y = nullptr, *z = nullptr, *nx = nullptr, *ny = nullptr, *nz = nullptr;
    const float4 *pos = nullptr, *nrm = nullptr;
};

// Read a complete point for the scalar baseline or for cell staging.
template<int L>
__device__ __forceinline__ Point load_point(const Pts& P, int j){
    if constexpr(L == kIndexed || L == kSorted)
        return candidate<L == kSorted>(P.aos, P.ids, j);
    else if constexpr(L == kSoA || L == kIndexedSoA){
        const int i = L == kIndexedSoA ? __ldg(P.ids + j) : j;
        return Point{__ldg(P.x + i), __ldg(P.y + i), __ldg(P.z + i), __ldg(P.nx + i), __ldg(P.ny + i), __ldg(P.nz + i)};
    }
    else{
        const float4 a = __ldg(P.pos + j), b = __ldg(P.nrm + j);
        return Point{a.x, a.y, a.z, b.x, b.y, b.z};
    }
}

template<int L>
__device__ __forceinline__ void accumulate(const Pts& P, int j, const Query& q, const Params& g, float& num, float& den, int& count){
    if constexpr(L == kIndexed || L == kSorted || L == kIndexedSoA)
        contribution(load_point<L>(P, j), q, g, num, den, count);
    else{
        float px, py, pz;
        if constexpr(L == kSoA){
            px = __ldg(P.x + j);
            py = __ldg(P.y + j);
            pz = __ldg(P.z + j);
        }
        else{
            const float4 a = __ldg(P.pos + j);
            px = a.x;
            py = a.y;
            pz = a.z;
        }
        const float x = q.x - px;
        const float y = q.y - py;
        const float z = q.z - pz;
        const float d2 = x * x + y * y + z * z;
        if(d2 <= g.r2){
            float nx, ny, nz;
            if constexpr(L == kSoA){
                nx = __ldg(P.nx + j);
                ny = __ldg(P.ny + j);
                nz = __ldg(P.nz + j);
            }
            else{
                const float4 b = __ldg(P.nrm + j);
                nx = b.x;
                ny = b.y;
                nz = b.z;
            }
            const float w = expf(-d2 * g.inv2sigma2);
            num += w * (nx * x + ny * y + nz * z);
            den += w;
            ++count;
        }
    }
}

// ---------------------------------------------------------------- evaluation kernels
// all of them write field / valid at the original query id, so no separate result scatter is needed

// one thread per query; queue == nullptr evaluates queries 0..n-1 directly. same 9-row traversal as eval_rows
template<int L>
__global__ void evaluate_thread(Pts P, const Query* q, int n, const int* off, Params g,
                                const int* queue, const int* counts, const int* starts, int bin, float* field, uint8_t* valid){
    const int size = queue ? counts[bin] : n;
    const int base = queue ? starts[bin] : 0;
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x){
        const int id = queue ? queue[base + i] : i;
        const Query qi = q[id];
        Rows r;
        float num = 0, den = 0;
        int count = 0;
        if(row_ranges(off, qi, g, r)){
            IMLS_UNROLL
            for(int k = 0; k < 9; k++){
                for(int j = r.b[k]; j < r.e[k]; j++)
                    accumulate<L>(P, j, qi, g, num, den, count);
            }
        }
        finish(num, den, count, g, field[id], valid[id]);
    }
}

// a group of Lanes lanes per query (Lanes = 4, 8, 16 or 32; 32 is the warp-per-query kernel).
// lane `sub` of the group walks the lane-packed row ranges with stride Lanes, then the group reduces with
// __shfl_down_sync(width = Lanes). the outer loop is warp-uniform, so all 32 lanes run every shuffle even when
// some groups of the warp have no query left
template<int L, int Lanes>
__global__ void evaluate_group(Pts P, const Query* qs, int n, const int* off, Params g,
                               const int* queue, const int* counts, const int* starts, int bin, float* field, uint8_t* valid){
    constexpr int groups_per_warp = kWarp / Lanes;
    const int lane = threadIdx.x & 31;
    const int group = lane / Lanes;            // which query of the warp
    const int sub = lane % Lanes;              // lane inside the group
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int warps = (blockDim.x * gridDim.x) >> 5;
    const int size = queue ? counts[bin] : n;
    const int base = queue ? starts[bin] : 0;

    for(int first = warp * groups_per_warp; first < size; first += warps * groups_per_warp){
        const int i = first + group;
        const bool has_query = i < size;
        int id = -1;
        float num = 0, den = 0;
        int count = 0;
        if(has_query){
            id = queue ? queue[base + i] : i;
            const Query q = qs[id];
            Rows r;
            Packed pk{};
            if(row_ranges(off, q, g, r))
                pack(r, pk);
            for(int v = sub; v < pk.total; v += Lanes)
                accumulate<L>(P, packed_index(pk, v), q, g, num, den, count);
        }

        // tree reduction inside each group (width = Lanes keeps the groups apart)
        for(int delta = Lanes / 2; delta > 0; delta >>= 1){
            num += __shfl_down_sync(kFullMask, num, delta, Lanes);
            den += __shfl_down_sync(kFullMask, den, delta, Lanes);
            count += __shfl_down_sync(kFullMask, count, delta, Lanes);
        }
        if(has_query && sub == 0)
            finish(num, den, count, g, field[id], valid[id]);
    }
}

// a whole block per query for the heaviest class: threads stride over the candidates, then a warp reduction and a
// reduction of the warp partials in shared memory. the loop over queries is block-uniform (blockIdx based)
template<int L>
__global__ void evaluate_block(Pts P, const Query* qs, const int* off, Params g,
                               const int* queue, const int* counts, const int* starts, int bin, float* field, uint8_t* valid){
    __shared__ float warp_num[32], warp_den[32];
    __shared__ int warp_count[32];
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int size = counts[bin];
    const int base = starts[bin];

    for(int i = blockIdx.x; i < size; i += gridDim.x){
        const int id = queue[base + i];
        const Query q = qs[id];
        Rows r;
        Packed pk{};
        if(row_ranges(off, q, g, r))
            pack(r, pk);
        float num = 0, den = 0;
        int count = 0;
        for(int v = threadIdx.x; v < pk.total; v += blockDim.x)
            accumulate<L>(P, packed_index(pk, v), q, g, num, den, count);

        // reduce inside each warp
        for(int delta = 16; delta > 0; delta >>= 1){
            num += __shfl_down_sync(kFullMask, num, delta);
            den += __shfl_down_sync(kFullMask, den, delta);
            count += __shfl_down_sync(kFullMask, count, delta);
        }
        if(lane == 0){
            warp_num[warp_id] = num;
            warp_den[warp_id] = den;
            warp_count[warp_id] = count;
        }
        __syncthreads();

        // the first warp reduces the warp partials
        if(warp_id == 0){
            num = lane < warps ? warp_num[lane] : 0.f;
            den = lane < warps ? warp_den[lane] : 0.f;
            count = lane < warps ? warp_count[lane] : 0;
            for(int delta = 16; delta > 0; delta >>= 1){
                num += __shfl_down_sync(kFullMask, num, delta);
                den += __shfl_down_sync(kFullMask, den, delta);
                count += __shfl_down_sync(kFullMask, count, delta);
            }
            if(lane == 0)
                finish(num, den, count, g, field[id], valid[id]);
        }
        __syncthreads();        // the shared partials are rewritten by the next query
    }
}

// ---------------------------------------------------------------- cuda-cell: queries grouped by grid cell (G1)
// every query in one cell has the same 27-cell candidate set and the same c(x). sorting queries by cell lets one
// warp stream that candidate set once per pass for all of them (data reuse) with loops of equal length (balance)

// step 1: padded cell key per query plus the per-cell counts; queries outside the padded grid have no candidates
// and are finished here
__global__ void cell_keys(const Query* qs, int n, Params g, int* keys, int* cell_count, float* field, uint8_t* valid){
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x){
        int gx, gy, gz;
        if(query_cell(qs[i], g, gx, gy, gz)){
            const int key = padded_key(gx, gy, gz, g);
            keys[i] = key;
            atomicAdd(&cell_count[key], 1);
        }
        else{
            keys[i] = -1;
            field[i] = 0.f;
            valid[i] = 0;
        }
    }
}

// inclusive scan of x over one block of kScanThreads threads: shuffle scan inside each warp, then one warp scans
// the warp totals. the caller syncs before warp_totals is reused
__device__ int block_inclusive_scan(int x, int* warp_totals){
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    for(int d = 1; d < 32; d <<= 1){
        const int y = __shfl_up_sync(kFullMask, x, d);
        if(lane >= d)
            x += y;
    }
    if(lane == 31)
        warp_totals[warp_id] = x;
    __syncthreads();

    if(warp_id == 0){
        int total = lane < kScanThreads / 32 ? warp_totals[lane] : 0;
        for(int d = 1; d < 32; d <<= 1){
            const int y = __shfl_up_sync(kFullMask, total, d);
            if(lane >= d)
                total += y;
        }
        if(lane < kScanThreads / 32)
            warp_totals[lane] = total;
    }
    __syncthreads();

    if(warp_id > 0)
        x += warp_totals[warp_id - 1];
    return x;
}

// step 2a: exclusive scan of each tile of kScanThreads counts; the tile total goes to tile_sums
__global__ void scan_tiles(const int* in, int n, int* out, int* tile_sums){
    __shared__ int warp_totals[kScanThreads / 32];
    const int i = blockIdx.x * kScanThreads + threadIdx.x;
    const int x = i < n ? in[i] : 0;
    const int inclusive = block_inclusive_scan(x, warp_totals);
    if(i < n)
        out[i] = inclusive - x;
    if(threadIdx.x == kScanThreads - 1)
        tile_sums[blockIdx.x] = inclusive;
}

// step 2b: one block scans the tile totals chunk by chunk with a running carry; *total = number of queries in cells
__global__ void scan_tile_sums(int* tile_sums, int tiles, int* total){
    __shared__ int warp_totals[kScanThreads / 32];
    int carry = 0;
    for(int base = 0; base < tiles; base += kScanThreads){
        const int i = base + threadIdx.x;
        const int x = i < tiles ? tile_sums[i] : 0;
        const int inclusive = block_inclusive_scan(x, warp_totals);
        if(i < tiles)
            tile_sums[i] = carry + inclusive - x;
        const int chunk_total = warp_totals[kScanThreads / 32 - 1];
        __syncthreads();        // every thread has read warp_totals before the next chunk rewrites it
        carry += chunk_total;
    }
    if(threadIdx.x == 0)
        *total = carry;
}

// step 2c: add the tile offsets, and list the work items: one per cell that holds queries, or with --cell-chunk C
// one per C queries of such a cell (item = cell + chunk index), so a crowded cell is shared by several warps.
// the order of the list does not matter; active == nullptr skips the list, as for --gpu-order cell
__global__ void scan_add_and_list(int* cell_start, const int* tile_sums, const int* cell_count, int cells,
                                  int* active, int* active_chunk, int chunk, int* num_active){
    for(int c = blockIdx.x * blockDim.x + threadIdx.x; c < cells; c += blockDim.x * gridDim.x){
        cell_start[c] += tile_sums[c / kScanThreads];
        if(active && cell_count[c] > 0){
            const int k = chunk ? (cell_count[c] + chunk - 1) / chunk : 1;
            const int base = atomicAdd(num_active, k);
            for(int t = 0; t < k; t++){
                active[base + t] = c;
                active_chunk[base + t] = t;
            }
        }
    }
}

// step 3: place every query in its cell's segment of the queue
__global__ void cell_scatter(const int* keys, int n, const int* cell_start, int* cell_fill, int* cell_queue){
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x){
        const int key = keys[i];
        if(key >= 0)
            cell_queue[cell_start[key] + atomicAdd(&cell_fill[key], 1)] = i;
    }
}

// step 4: persistent warps take the next active cell from a global counter (dynamic schedule over cells).
// the warp streams the cell's candidates 32 at a time: lane v loads candidate tile + v (coalesced) and every query
// reads all 32 through shuffles. with m queries in the cell, `groups` = m rounded up to a power of two (at most 32)
// queries run at once with 32 / groups lanes each, so small cells still use the whole warp
template<int L>
__global__ void evaluate_cell(Pts P, const Query* qs, const int* off, Params g,
                              const int* active, const int* active_chunk, int chunk, const int* num_active, const int* cell_start, const int* cell_queue,
                              int* next_cell, float* field, uint8_t* valid){
    const int lane = threadIdx.x & 31;
    const int active_cells = *num_active;
    for(;;){
        int a = 0;
        if(lane == 0)
            a = atomicAdd(next_cell, 1);
        a = __shfl_sync(kFullMask, a, 0);
        if(a >= active_cells)
            break;
        const int cell = active[a];
        const int first = cell_start[cell] + active_chunk[a] * chunk;
        const int m = chunk ? min(chunk, cell_start[cell + 1] - first) : cell_start[cell + 1] - first;

        // the candidate set shared by every query of the cell
        int gx, gy, gz;
        decode_padded(cell, g, gx, gy, gz);
        Rows r;
        Packed pk{};
        row_ranges_at(off, gx, gy, gz, g, r);
        pack(r, pk);

        // groups of `lanes` lanes, one query each
        int groups = 1;
        while(groups < m && groups < kWarp)
            groups <<= 1;
        const int lanes = kWarp / groups;
        const int group = lane / lanes;
        const int sub = lane % lanes;

        for(int qbase = 0; qbase < m; qbase += groups){
            const int qi = qbase + group;
            const bool has_query = qi < m;
            const int id = has_query ? cell_queue[first + qi] : -1;
            const Query q = has_query ? qs[id] : Query{0.f, 0.f, 0.f};
            float num = 0, den = 0;
            int count = 0;

            for(int tile = 0; tile < pk.total; tile += kWarp){
                // one coalesced load per lane
                const int v = tile + lane;
                Point mine{0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if(v < pk.total)
                    mine = load_point<L>(P, packed_index(pk, v));
                const int in_tile = min(kWarp, pk.total - tile);

                // lane `sub` of each group takes points sub, sub + lanes, ... of the tile (all lanes shuffle)
                for(int s = 0; s < groups; s++){
                    const int src = s * lanes + sub;
                    Point other;
                    other.x = __shfl_sync(kFullMask, mine.x, src);
                    other.y = __shfl_sync(kFullMask, mine.y, src);
                    other.z = __shfl_sync(kFullMask, mine.z, src);
                    other.nx = __shfl_sync(kFullMask, mine.nx, src);
                    other.ny = __shfl_sync(kFullMask, mine.ny, src);
                    other.nz = __shfl_sync(kFullMask, mine.nz, src);
                    if(has_query && src < in_tile)
                        contribution(other, q, g, num, den, count);
                }
            }

            // reduce the lanes of each group
            for(int delta = lanes / 2; delta > 0; delta >>= 1){
                num += __shfl_down_sync(kFullMask, num, delta, lanes);
                den += __shfl_down_sync(kFullMask, den, delta, lanes);
                count += __shfl_down_sync(kFullMask, count, delta, lanes);
            }
            if(has_query && sub == 0)
                finish(num, den, count, g, field[id], valid[id]);
        }
    }
}

// --cell-stage shared: same schedule as evaluate_cell, but each warp stages a tile of kCellTile candidates in its own
// slice of shared memory (float4 position + float4 normal). a lane then reads one 16-byte position per candidate
// (a broadcast when all lanes of the warp read the same point) and the normal only when d2 <= r^2, instead of six
// shuffles per candidate. dynamic shared memory: blockDim / 32 * kCellTile * 32 bytes
constexpr int kCellTile = 64;

template<int L>
__global__ void evaluate_cell_shared(Pts P, const Query* qs, const int* off, Params g,
                                     const int* active, const int* active_chunk, int chunk, const int* num_active, const int* cell_start, const int* cell_queue,
                                     int* next_cell, float* field, uint8_t* valid){
    extern __shared__ float4 cell_smem[];
    const int lane = threadIdx.x & 31;
    float4* spos = cell_smem + (threadIdx.x >> 5) * 2 * kCellTile;
    float4* snrm = spos + kCellTile;
    const int active_cells = *num_active;
    for(;;){
        int a = 0;
        if(lane == 0)
            a = atomicAdd(next_cell, 1);
        a = __shfl_sync(kFullMask, a, 0);
        if(a >= active_cells)
            break;
        const int cell = active[a];
        const int first = cell_start[cell] + active_chunk[a] * chunk;
        const int m = chunk ? min(chunk, cell_start[cell + 1] - first) : cell_start[cell + 1] - first;

        int gx, gy, gz;
        decode_padded(cell, g, gx, gy, gz);
        Rows r;
        Packed pk{};
        row_ranges_at(off, gx, gy, gz, g, r);
        pack(r, pk);

        int groups = 1;
        while(groups < m && groups < kWarp)
            groups <<= 1;
        const int lanes = kWarp / groups;
        const int group = lane / lanes;
        const int sub = lane % lanes;

        for(int qbase = 0; qbase < m; qbase += groups){
            const int qi = qbase + group;
            const bool has_query = qi < m;
            const int id = has_query ? cell_queue[first + qi] : -1;
            const Query q = has_query ? qs[id] : Query{0.f, 0.f, 0.f};
            float num = 0, den = 0;
            int count = 0;

            for(int tile = 0; tile < pk.total; tile += kCellTile){
                const int in_tile = min(kCellTile, pk.total - tile);
                __syncwarp();                       // the previous tile has been read by every lane
                for(int t = lane; t < in_tile; t += kWarp){
                    const Point pt = load_point<L>(P, packed_index(pk, tile + t));
                    spos[t] = make_float4(pt.x, pt.y, pt.z, 0.f);
                    snrm[t] = make_float4(pt.nx, pt.ny, pt.nz, 0.f);
                }
                __syncwarp();
                if(has_query){
                    for(int s = sub; s < in_tile; s += lanes){
                        const float4 a4 = spos[s];
                        const float x = q.x - a4.x;
                        const float y = q.y - a4.y;
                        const float z = q.z - a4.z;
                        const float d2 = x * x + y * y + z * z;
                        if(d2 <= g.r2){
                            const float4 b4 = snrm[s];
                            const float w = expf(-d2 * g.inv2sigma2);
                            num += w * (b4.x * x + b4.y * y + b4.z * z);
                            den += w;
                            ++count;
                        }
                    }
                }
            }

            for(int delta = lanes / 2; delta > 0; delta >>= 1){
                num += __shfl_down_sync(kFullMask, num, delta, lanes);
                den += __shfl_down_sync(kFullMask, den, delta, lanes);
                count += __shfl_down_sync(kFullMask, count, delta, lanes);
            }
            if(has_query && sub == 0)
                finish(num, den, count, g, field[id], valid[id]);
        }
    }
}

// ---------------------------------------------------------------- --gpu-order cell (thread / warp / grouped modes)
// a counting sort of the queries by padded grid cell (row-major, x fastest), with one extra bucket `cells` for queries
// outside the padded grid. after the sort, consecutive queries share most of their candidates: neighbouring threads
// of the thread kernel run loops of the same length over the same points, and consecutive warps reuse L1/L2 lines.
// the mode then runs unchanged on the sorted copy and order_unscatter writes every result to its original id
__global__ void order_keys(const Query* qs, int n, Params g, int outside, int* keys, int* cell_count){
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x){
        int gx, gy, gz;
        const int key = query_cell(qs[i], g, gx, gy, gz) ? padded_key(gx, gy, gz, g) : outside;
        keys[i] = key;
        atomicAdd(&cell_count[key], 1);
    }
}

__global__ void order_gather(const Query* qs, const int* perm, int n, Query* sorted){
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        sorted[i] = qs[perm[i]];
}

__global__ void order_unscatter(const float* field_s, const uint8_t* valid_s, const int* perm, int n, float* field, uint8_t* valid){
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x){
        const int id = perm[i];
        field[id] = field_s[i];
        valid[id] = valid_s[i];
    }
}

// ---------------------------------------------------------------- host driver

Output run_cuda(const std::vector<Point>& points, const std::vector<Query>& qs, const Grid& grid, const Options& o){
    Output r;
    const auto backend = Clock::now();
    auto t = Clock::now();

    // context and device properties
    CK(cudaSetDevice(o.device));
    CK(cudaFree(nullptr));
    int dev;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaRuntimeGetVersion(&r.runtime_version));
    CK(cudaDriverGetVersion(&r.driver_version));
    r.device = prop.name;
    r.sm_count = prop.multiProcessorCount;
    r.actual_threads = 0;
    r.compute_major = prop.major;
    r.compute_minor = prop.minor;
    if(o.block > prop.maxThreadsPerBlock)
        throw std::runtime_error("block exceeds device limit");

    int layout = kSorted;
    if(o.gpu_layout == "indexed")
        layout = kIndexed;
    else if(o.gpu_layout == "soa")
        layout = kSoA;
    else if(o.gpu_layout == "soa4")
        layout = kSoA4;
    else if(o.gpu_layout == "indexed-soa")
        layout = kIndexedSoA;
    const bool input_order_points = layout == kIndexed || layout == kIndexedSoA;
    const bool scalar_arrays = layout == kSoA || layout == kIndexedSoA;
    const bool binned = o.mode == "cuda-binned";
    const bool adaptive = o.mode == "cuda-adaptive";
    const bool multi = o.mode == "cuda-multi";
    const bool cell = o.mode == "cuda-cell";
    const bool shared_cell = cell && o.cell_stage == "shared";
    const bool reorder = !cell && o.gpu_order == "cell";
    const bool grouped = binned || adaptive || multi;
    const bool multi_stream = grouped && o.gpu_streams == "multi";
    const Classifier cls{binned ? 0 : (adaptive ? 1 : 2), o.bin_low, adaptive ? o.warp_threshold : o.bin_high,
                         o.lane_work, o.block_threshold};
    const int bins = grouped ? class_count(cls) : 0;

    // run f with the point layout as a compile-time constant
    auto dispatch = [&](auto&& f){
        switch(layout){
        case kIndexed: f(std::integral_constant<int, kIndexed>{}); break;
        case kSorted: f(std::integral_constant<int, kSorted>{}); break;
        case kSoA: f(std::integral_constant<int, kSoA>{}); break;
        case kIndexedSoA: f(std::integral_constant<int, kIndexedSoA>{}); break;
        default: f(std::integral_constant<int, kSoA4>{});
        }
    };

    // per-kernel limits: register use can cap a kernel below the device maximum (e.g. a cooperative kernel at
    // --block 1024), which would otherwise fail at launch. querying the attributes also loads the module here,
    // inside `context`, so CUDA lazy loading never lands in a timed sample (matters with --warmup 0)
    auto fits = [&](const void* kernel, const char* name){
        cudaFuncAttributes fa{};
        CK(cudaFuncGetAttributes(&fa, kernel));
        if(o.block > fa.maxThreadsPerBlock)
            throw std::runtime_error("--block " + std::to_string(o.block) + " exceeds the limit of " + name + " on this GPU: " +
                                     std::to_string(fa.maxThreadsPerBlock) + " threads per block (" +
                                     std::to_string(fa.numRegs) + " registers per thread); use a smaller --block");
    };
    const bool uses_thread = o.mode == "cuda" || binned || adaptive || multi;
    const bool uses_warp = o.mode == "cuda-warp" || adaptive || multi;
    dispatch([&](auto c){
        constexpr int L = decltype(c)::value;
        if(uses_thread)
            fits((const void*)evaluate_thread<L>, "evaluate_thread");
        if(uses_warp)
            fits((const void*)evaluate_group<L, 32>, "evaluate_group<32> (warp per query)");
        if(multi){
            fits((const void*)evaluate_group<L, 4>, "evaluate_group<4>");
            fits((const void*)evaluate_group<L, 8>, "evaluate_group<8>");
            fits((const void*)evaluate_group<L, 16>, "evaluate_group<16>");
            fits((const void*)evaluate_block<L>, "evaluate_block");
        }
        if(cell)
            fits(shared_cell ? (const void*)evaluate_cell_shared<L> : (const void*)evaluate_cell<L>, "evaluate_cell");
    });
    if(grouped){
        fits((const void*)estimate_cost, "estimate_cost");
        fits((const void*)histogram, "histogram");
        fits((const void*)scatter_ids, "scatter_ids");
    }
    if(cell || reorder){
        fits((const void*)scan_add_and_list, "scan_add_and_list");
        fits((const void*)cell_scatter, "cell_scatter");
    }
    if(cell)
        fits((const void*)cell_keys, "cell_keys");
    if(reorder){
        fits((const void*)order_keys, "order_keys");
        fits((const void*)order_gather, "order_gather");
        fits((const void*)order_unscatter, "order_unscatter");
    }
    const size_t cell_smem = shared_cell ? size_t(o.block / kWarp) * 2 * kCellTile * sizeof(float4) : 0;
    if(cell_smem > 48 * 1024)
        throw std::runtime_error("--cell-stage shared needs " + std::to_string(cell_smem) + " bytes of shared memory per block; use a smaller --block");
    r.context_ms = elapsed(t);

    // launch sizes: grid-stride loops with at most 8 blocks per SM
    const int n = int(qs.size());
    const int bs = o.block;
    auto blocks = [&](long long items, int per_block){
        return int(std::min((items + per_block - 1) / per_block, (long long)prop.multiProcessorCount * 8));
    };
    const int thread_blocks = blocks(n, bs);

    // padded cell grid of cuda-cell (cells -1..n on every axis); --gpu-order cell adds one bucket for outside queries
    const long long padded_cells = (long long)(grid.p.nx + 2) * (grid.p.ny + 2) * (grid.p.nz + 2);
    if((cell || reorder) && padded_cells + 1 >= INT_MAX)
        throw std::runtime_error("padded grid too large for cuda-cell / --gpu-order cell");
    const int cells = cell ? int(padded_cells) : (reorder ? int(padded_cells) + 1 : 1);
    const int scan_tiles_count = (cells + kScanThreads - 1) / kScanThreads;

    // point layouts in CSR order (sorted, soa, soa4): copied once on the host like the grid; timed as structure,
    // outside core. indexed and indexed-soa preserve the input point order.
    t = Clock::now();
    const size_t m = grid.ids.size();
    const size_t soa_count = input_order_points ? points.size() : m;
    std::vector<Point> ordered;
    std::vector<float> soa;
    std::vector<float4> soa4;
    if(layout == kSorted){
        ordered.resize(m);
        for(size_t j = 0; j < m; j++)
            ordered[j] = points[grid.ids[j]];
    }
    else if(scalar_arrays){
        soa.resize(6 * soa_count);
        for(size_t j = 0; j < soa_count; j++){
            const Point& a = points[input_order_points ? j : grid.ids[j]];
            soa[j] = a.x; soa[soa_count + j] = a.y; soa[2 * soa_count + j] = a.z;
            soa[3 * soa_count + j] = a.nx; soa[4 * soa_count + j] = a.ny; soa[5 * soa_count + j] = a.nz;
        }
    }
    else if(layout == kSoA4){
        soa4.resize(2 * m);
        for(size_t j = 0; j < m; j++){
            const Point& a = points[grid.ids[j]];
            soa4[j] = make_float4(a.x, a.y, a.z, 0.f);
            soa4[m + j] = make_float4(a.nx, a.ny, a.nz, 0.f);
        }
    }
    r.structure_ms = elapsed(t);

    // device buffers; modes allocate only what they use (one-element placeholders otherwise)
    t = Clock::now();
    Device<Point> p(layout == kIndexed || layout == kSorted ? points.size() : 1);
    Device<float> pf(scalar_arrays ? soa.size() : 1);
    Device<float4> p4(layout == kSoA4 ? 2 * m : 1);
    Device<Query> q(qs.size());
    Device<int> off(grid.offsets.size()), ids(input_order_points ? m : 1);
    Device<float> field(qs.size());
    Device<uint8_t> valid(qs.size());
    Device<int> costs(grouped ? qs.size() : 1), queue(grouped ? qs.size() : 1);
    Device<int> counts(kMaxBins), starts(kMaxBins), cursor(kMaxBins);
    Device<int> keys(cell || reorder ? qs.size() : 1), cell_queue(cell || reorder ? qs.size() : 1);
    // cuda-cell work items: one per active cell, plus at most n / chunk extra items when crowded cells are split
    const long long items = cell ? std::min<long long>(cells, n) + (o.cell_chunk ? n / o.cell_chunk + 1 : 0) : 1;
    Device<int> cell_count(cells), cell_start(cells + 1), cell_fill(cells), active(items), active_chunk(items);
    Device<int> tile_sums(scan_tiles_count), num_active(1), next_cell(1);
    Device<Query> q_sorted(reorder ? qs.size() : 1);
    Device<float> field_s(reorder ? qs.size() : 1);
    Device<uint8_t> valid_s(reorder ? qs.size() : 1);
    CK(cudaDeviceSynchronize());
    r.allocation_ms = elapsed(t);

    t = Clock::now();
    if(input_order_points)
        ids.upload(grid.ids);
    if(layout == kIndexed)
        p.upload(points);
    else if(layout == kSorted)
        p.upload(ordered);
    else if(scalar_arrays)
        pf.upload(soa);
    else
        p4.upload(soa4);
    q.upload(qs);
    off.upload(grid.offsets);
    CK(cudaDeviceSynchronize());
    r.h2d_ms = elapsed(t);
    r.field.resize(qs.size());
    r.valid.resize(qs.size());

    Pts P;
    P.aos = p.p;
    P.ids = input_order_points ? ids.p : nullptr;
    if(scalar_arrays){
        P.x = pf.p; P.y = pf.p + soa_count; P.z = pf.p + 2 * soa_count;
        P.nx = pf.p + 3 * soa_count; P.ny = pf.p + 4 * soa_count; P.nz = pf.p + 5 * soa_count;
    }
    if(layout == kSoA4){
        P.pos = p4.p;
        P.nrm = p4.p + m;
    }
    // the queries / outputs the evaluation kernels work on (the cell-sorted copies with --gpu-order cell)
    const Query* qe = reorder ? q_sorted.p : q.p;
    float* fe = reorder ? field_s.p : field.p;
    uint8_t* ve = reorder ? valid_s.p : valid.p;

    // one non-blocking stream per class; the default stream forks to them and joins them again
    std::vector<Stream> class_streams(multi_stream ? bins : 0);
    Event fork;
    std::vector<Event> joins(multi_stream ? bins : 0);

    // ---- --gpu-order cell: counting sort by cell (keys, scan, scatter) and a gather of the query records
    auto reorder_stage = [&](){
        cell_count.zero(cells);
        cell_fill.zero(cells);
        order_keys<<<thread_blocks, bs>>>(q.p, n, grid.p, cells - 1, keys.p, cell_count.p);
        scan_tiles<<<scan_tiles_count, kScanThreads>>>(cell_count.p, cells, cell_start.p, tile_sums.p);
        scan_tile_sums<<<1, kScanThreads>>>(tile_sums.p, scan_tiles_count, cell_start.p + cells);
        scan_add_and_list<<<blocks(cells, bs), bs>>>(cell_start.p, tile_sums.p, cell_count.p, cells, nullptr, nullptr, 0, nullptr);
        cell_scatter<<<thread_blocks, bs>>>(keys.p, n, cell_start.p, cell_fill.p, cell_queue.p);
        order_gather<<<thread_blocks, bs>>>(q.p, cell_queue.p, n, q_sorted.p);
    };
    auto reorder_back = [&](){
        order_unscatter<<<thread_blocks, bs>>>(field_s.p, valid_s.p, cell_queue.p, n, field.p, valid.p);
    };

    // ---- scheduling stages (all on the default stream)
    auto estimate = [&](){
        if(grouped)
            estimate_cost<<<thread_blocks, bs>>>(qe, n, off.p, grid.p, costs.p);
        if(cell){
            cell_count.zero(cells);
            cell_fill.zero(cells);
            num_active.zero(1);
            next_cell.zero(1);
            cell_keys<<<thread_blocks, bs>>>(q.p, n, grid.p, keys.p, cell_count.p, field.p, valid.p);
        }
    };
    auto class_histogram = [&](){
        counts.zero(kMaxBins);
        histogram<<<thread_blocks, bs>>>(costs.p, n, cls, bins, counts.p);
    };
    auto class_prefix = [&](){
        prefix_classes<<<1, 1>>>(counts.p, bins, starts.p, cursor.p);
    };
    auto class_scatter = [&](){
        scatter_ids<<<thread_blocks, bs>>>(costs.p, n, cls, bins, cursor.p, queue.p);
    };
    auto cell_scan = [&](){
        scan_tiles<<<scan_tiles_count, kScanThreads>>>(cell_count.p, cells, cell_start.p, tile_sums.p);
        scan_tile_sums<<<1, kScanThreads>>>(tile_sums.p, scan_tiles_count, cell_start.p + cells);
        scan_add_and_list<<<blocks(cells, bs), bs>>>(cell_start.p, tile_sums.p, cell_count.p, cells, active.p, active_chunk.p, o.cell_chunk, num_active.p);
    };
    auto cell_place = [&](){
        cell_scatter<<<thread_blocks, bs>>>(keys.p, n, cell_start.p, cell_fill.p, cell_queue.p);
    };
    auto group = [&](){
        if(grouped){
            class_histogram();
            class_prefix();
            class_scatter();
        }
        if(cell){
            cell_scan();
            cell_place();
        }
    };

    // ---- evaluation launches
    auto thread_kernel = [&](const int* queue_p, int bin, cudaStream_t s){
        dispatch([&](auto c){
            evaluate_thread<decltype(c)::value><<<thread_blocks, bs, 0, s>>>(P, qe, n, off.p, grid.p, queue_p, counts.p, starts.p, bin, fe, ve);
        });
    };
    auto group_kernel = [&](int lanes, const int* queue_p, int bin, cudaStream_t s){
        // a block of bs threads serves bs / lanes queries at a time
        const int grid_size = blocks(n, bs / lanes);
        dispatch([&](auto c){
            constexpr int L = decltype(c)::value;
            switch(lanes){
            case 4: evaluate_group<L, 4><<<grid_size, bs, 0, s>>>(P, qe, n, off.p, grid.p, queue_p, counts.p, starts.p, bin, fe, ve); break;
            case 8: evaluate_group<L, 8><<<grid_size, bs, 0, s>>>(P, qe, n, off.p, grid.p, queue_p, counts.p, starts.p, bin, fe, ve); break;
            case 16: evaluate_group<L, 16><<<grid_size, bs, 0, s>>>(P, qe, n, off.p, grid.p, queue_p, counts.p, starts.p, bin, fe, ve); break;
            default: evaluate_group<L, 32><<<grid_size, bs, 0, s>>>(P, qe, n, off.p, grid.p, queue_p, counts.p, starts.p, bin, fe, ve);
            }
        });
    };
    auto block_kernel = [&](int bin, cudaStream_t s){
        const int grid_size = blocks(n, 1);
        dispatch([&](auto c){
            evaluate_block<decltype(c)::value><<<grid_size, bs, 0, s>>>(P, qe, off.p, grid.p, queue.p, counts.p, starts.p, bin, fe, ve);
        });
    };
    auto cell_kernel = [&](){
        const int grid_size = blocks((long long)n * kWarp, bs);
        dispatch([&](auto c){
            constexpr int L = decltype(c)::value;
            if(shared_cell)
                evaluate_cell_shared<L><<<grid_size, bs, cell_smem>>>(P, q.p, off.p, grid.p, active.p, active_chunk.p, o.cell_chunk, num_active.p, cell_start.p,
                                                                     cell_queue.p, next_cell.p, field.p, valid.p);
            else
                evaluate_cell<L><<<grid_size, bs>>>(P, q.p, off.p, grid.p, active.p, active_chunk.p, o.cell_chunk, num_active.p, cell_start.p,
                                                    cell_queue.p, next_cell.p, field.p, valid.p);
        });
    };
    // the kernel of one class of a grouped mode
    auto class_kernel = [&](int bin, cudaStream_t s){
        if(binned)
            thread_kernel(queue.p, bin, s);
        else if(adaptive){
            if(bin == 0)
                thread_kernel(queue.p, 0, s);
            else
                group_kernel(32, queue.p, 1, s);
        }
        else{
            if(bin == 0)
                thread_kernel(queue.p, 0, s);
            else if(bin == kMultiClasses - 1)
                block_kernel(bin, s);
            else
                group_kernel(multi_lanes(bin), queue.p, bin, s);
        }
    };
    auto evaluate = [&](){
        if(o.mode == "cuda")
            thread_kernel(nullptr, -1, 0);
        else if(o.mode == "cuda-warp")
            group_kernel(32, nullptr, -1, 0);
        else if(cell)
            cell_kernel();
        else if(multi_stream){
            // fork: every class stream waits for the scheduling work, runs its class, and the default stream joins
            fork.record(0);
            for(int bin = 0; bin < bins; bin++){
                CK(cudaStreamWaitEvent(class_streams[bin].s, fork.e, 0));
                class_kernel(bin, class_streams[bin].s);
                joins[bin].record(class_streams[bin].s);
                CK(cudaStreamWaitEvent(0, joins[bin].e, 0));
            }
        }
        else{
            // one class after the other on the default stream
            for(int bin = 0; bin < bins; bin++)
                class_kernel(bin, 0);
        }
        if(reorder)
            reorder_back();
    };

    // ---- timed repetitions: [reorder] | estimate | group | evaluate, bracketed by events on the default stream
    Event a, a2, b, c, d;
    for(int k = -o.warmup; k < o.repeat; k++){
        a.record();
        if(reorder)
            reorder_stage();
        a2.record();
        estimate();
        b.record();
        group();
        c.record();
        evaluate();
        d.record();
        CK(cudaGetLastError());
        CK(cudaEventSynchronize(d.e));
        if(k >= 0){
            const bool scheduled = grouped || cell;
            r.estimate.push_back(scheduled ? diff(a2, b) : 0);
            r.group.push_back(scheduled ? diff(b, c) : 0);
            r.evaluate.push_back(diff(c, d));
            r.core.push_back(diff(a, d));
            if(reorder)
                r.reorder.push_back(diff(a, a2));
        }
    }

    // optional detailed instrumentation is a SEPARATE pass, leaving the primary core timing samples untouched.
    // grouped modes: histogram (with reset) | prefix | queue scatter; cuda-cell: cell count | scan | cell scatter
    if((grouped || cell) && o.profile_stages){
        Event h0, h1, h2, h3, h4;
        for(int k = 0; k < std::min(o.repeat, 7); k++){
            if(reorder)
                reorder_stage();
            if(grouped){
                estimate();
                h0.record();
                class_histogram();
                h1.record();
                class_prefix();
                h2.record();
                class_scatter();
                h3.record();
            }
            else{
                h0.record();
                estimate();
                h1.record();
                cell_scan();
                h2.record();
                cell_place();
                h3.record();
            }
            const auto launch = Clock::now();
            evaluate();
            const double enqueue_ms = elapsed(launch);
            h4.record();
            CK(cudaGetLastError());
            CK(cudaEventSynchronize(h4.e));
            r.histogram_ms.push_back(diff(h0, h1));
            r.prefix_ms.push_back(diff(h1, h2));
            r.compaction_ms.push_back(diff(h2, h3));
            r.dispatch_host_ms.push_back(enqueue_ms);
        }
    }

    t = Clock::now();
    field.download(r.field);
    valid.download(r.valid);
    CK(cudaDeviceSynchronize());
    r.d2h_ms = elapsed(t);

    // cost downloads and queue auditing are diagnostics, deliberately outside transfer/core timing
    if(grouped){
        r.costs.resize(qs.size());
        costs.download(r.costs);
        std::vector<int> all_counts(kMaxBins);
        counts.download(all_counts);
        r.bin_counts.assign(all_counts.begin(), all_counts.begin() + bins);
        if(o.check){
            // the queue must be a permutation of all queries, each in the class its cost belongs to
            std::vector<int> host_queue(qs.size()), host_starts(kMaxBins);
            queue.download(host_queue);
            starts.download(host_starts);
            int sum = 0;
            for(int bin = 0; bin < bins; bin++){
                if(host_starts[bin] != sum)
                    throw std::runtime_error("invalid GPU histogram/prefix");
                sum += r.bin_counts[bin];
            }
            if(sum != n)
                throw std::runtime_error("invalid GPU histogram/prefix");
            std::vector<uint8_t> seen(qs.size(), 0);
            for(int bin = 0; bin < bins; bin++){
                for(int j = host_starts[bin]; j < host_starts[bin] + r.bin_counts[bin]; j++){
                    const int i = host_queue[j];
                    if(i < 0 || i >= n || seen[i]++)
                        throw std::runtime_error("queue is not a permutation");
                    if(classify(r.costs[i], cls) != bin)
                        throw std::runtime_error("query in wrong cost bin");
                }
            }
        }
    }
    if(reorder){
        // the permutation must hold every query once, in non-decreasing key order
        std::vector<int> perm(qs.size());
        cell_queue.download(perm);
        if(o.check){
            std::vector<int> host_keys(qs.size());
            keys.download(host_keys);
            std::vector<uint8_t> seen(qs.size(), 0);
            for(int i = 0; i < n; i++){
                if(perm[i] < 0 || perm[i] >= n || seen[perm[i]]++ || (i && host_keys[perm[i]] < host_keys[perm[i - 1]]))
                    throw std::runtime_error("--gpu-order cell: invalid query permutation");
            }
        }
        if(grouped){
            std::vector<int> by_id(qs.size());
            for(int i = 0; i < n; i++)
                by_id[perm[i]] = r.costs[i];
            r.costs.swap(by_id);
        }
    }
    if(cell){
        std::vector<int> host_active_count(1);
        num_active.download(host_active_count);
        r.active_cells = host_active_count[0];
        if(o.check){
            // every query with a key appears exactly once, inside the segment of its own cell
            std::vector<int> host_keys(qs.size()), host_queue(qs.size()), host_start(cells + 1), host_active(items);
            keys.download(host_keys);
            cell_queue.download(host_queue);
            cell_start.download(host_start);
            active.download(host_active);
            const long long keyed = std::count_if(host_keys.begin(), host_keys.end(), [](int k){ return k >= 0; });
            if(host_start[cells] != keyed)
                throw std::runtime_error("invalid cell scan total");
            std::vector<uint8_t> seen(qs.size(), 0);
            long long placed = 0;
            std::vector<int> host_chunk(host_active.size());
            active_chunk.download(host_chunk);
            for(int a_i = 0; a_i < r.active_cells; a_i++){
                if(host_chunk[a_i] != 0)        // later chunks of a split cell: the cell is audited once
                    continue;
                const int c_i = host_active[a_i];
                for(int j = host_start[c_i]; j < host_start[c_i + 1]; j++){
                    const int i = host_queue[j];
                    if(i < 0 || i >= n || seen[i]++ || host_keys[i] != c_i)
                        throw std::runtime_error("cell queue is not grouped by cell");
                    ++placed;
                }
            }
            if(placed != keyed)
                throw std::runtime_error("cell queue misses queries");
        }
    }
    r.backend_wall_ms = elapsed(backend);
    return r;
}

std::string device_info(){
    int n = 0, runtime = 0, driver = 0;
    CK(cudaGetDeviceCount(&n));
    if(!n)
        throw std::runtime_error("No CUDA-visible NVIDIA GPU");
    CK(cudaRuntimeGetVersion(&runtime));
    CK(cudaDriverGetVersion(&driver));
    std::ostringstream s;
    s << "{\"cuda_runtime\":" << runtime << ",\"cuda_driver\":" << driver << ",\"devices\":[";
    for(int i = 0; i < n; i++){
        cudaDeviceProp p{};
        CK(cudaGetDeviceProperties(&p, i));
        CK(cudaSetDevice(i));
        CK(cudaFree(nullptr));
        if(i)
            s << ',';
        s << "{\"index\":" << i << ",\"name\":" << std::quoted(p.name) << ",\"compute_major\":" << p.major
          << ",\"compute_minor\":" << p.minor << ",\"sm_count\":" << p.multiProcessorCount
          << ",\"memory_bytes\":" << p.totalGlobalMem << "}";
    }
    return s.str() + "]}";
}

} // namespace imls
