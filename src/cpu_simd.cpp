// AVX2 + FMA kernel. this file alone is compiled with -mavx2 -mfma; callers check cpu_has_avx2() first
#include "cpu_search.hpp"
#include <immintrin.h>

namespace imls{
namespace{

// exp(x) for x <= 0 (Cephes-style range reduction + degree-6 polynomial), ~1e-7 relative error.
// matches expf's underflow: results below FLT_MIN stay subnormal (the 2^n scale is applied in two halves so
// neither factor leaves the normal range), and x below ln(2^-150) gives exactly 0
static inline __m256 exp256(__m256 x){
    const __m256 x_in = x;
    x = _mm256_max_ps(x, _mm256_set1_ps(-104.0f));

    // x = n ln2 + f, with n = round(x / ln2) and |f| <= ln2 / 2 (ln2 split into two constants for precision)
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);

    // e^f by a degree-6 polynomial (Horner)
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.f));

    // multiply by 2^n built in the exponent bits, in two halves n1 + n2 (n is in [-150, 0])
    const __m256i n = _mm256_cvtps_epi32(fx);
    const __m256i n1 = _mm256_srai_epi32(n, 1);
    const __m256i n2 = _mm256_sub_epi32(n, n1);
    const __m256i bias = _mm256_set1_epi32(127);
    const __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, bias), 23));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, bias), 23));
    const __m256 result = _mm256_mul_ps(_mm256_mul_ps(y, s1), s2);

    // expf(x) is exactly 0 below ln(2^-150)
    return _mm256_andnot_ps(_mm256_cmp_ps(x_in, _mm256_set1_ps(-103.972084f), _CMP_LT_OQ), result);
}

// accumulator for one query: 8 candidates per step, 8 partial sums kept in the lanes
struct Avx2Acc{
    const Soa* s;
    __m256 qx, qy, qz, r2, k, num, den;
    int count = 0;

    Avx2Acc(const Soa* soa, Query q, const Params& g)
        : s(soa), qx(_mm256_set1_ps(q.x)), qy(_mm256_set1_ps(q.y)), qz(_mm256_set1_ps(q.z)),
          r2(_mm256_set1_ps(g.r2)), k(_mm256_set1_ps(-g.inv2sigma2)), num(_mm256_setzero_ps()), den(_mm256_setzero_ps()){}

    // 8 candidates starting at j; `lanes` marks the real ones (all 8 unless this is the tail of a range)
    inline void step(int j, __m256 lanes, __m256i loadmask, bool full){
        __m256 px, py, pz, nx, ny, nz;
        if(full){
            px = _mm256_loadu_ps(&s->x[j]);
            py = _mm256_loadu_ps(&s->y[j]);
            pz = _mm256_loadu_ps(&s->z[j]);
            nx = _mm256_loadu_ps(&s->nx[j]);
            ny = _mm256_loadu_ps(&s->ny[j]);
            nz = _mm256_loadu_ps(&s->nz[j]);
        }
        else{
            // the masked load never touches memory past the end of the range
            px = _mm256_maskload_ps(&s->x[j], loadmask);
            py = _mm256_maskload_ps(&s->y[j], loadmask);
            pz = _mm256_maskload_ps(&s->z[j], loadmask);
            nx = _mm256_maskload_ps(&s->nx[j], loadmask);
            ny = _mm256_maskload_ps(&s->ny[j], loadmask);
            nz = _mm256_maskload_ps(&s->nz[j], loadmask);
        }
        const __m256 dx = _mm256_sub_ps(qx, px);
        const __m256 dy = _mm256_sub_ps(qy, py);
        const __m256 dz = _mm256_sub_ps(qz, pz);

        // the radius test must round exactly like contribution() ((x*x + y*y) + z*z, no FMA), or a point within an
        // ulp of r is inside for one kernel and outside for the other. FMA is kept for the weighted sums below
        const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
        const __m256 in = _mm256_and_ps(_mm256_cmp_ps(d2, r2, _CMP_LE_OQ), lanes);

        // skip the weight computation when none of the 8 candidates is inside the radius
        const int bits = _mm256_movemask_ps(in);
        if(!bits)
            return;
        const __m256 w = _mm256_and_ps(exp256(_mm256_mul_ps(d2, k)), in);
        const __m256 dot = _mm256_fmadd_ps(nz, dz, _mm256_fmadd_ps(ny, dy, _mm256_mul_ps(nx, dx)));
        num = _mm256_fmadd_ps(w, dot, num);
        den = _mm256_add_ps(den, w);
        count += __builtin_popcount(unsigned(bits));
    }

    // a CSR range [b, e): full batches of 8, then one masked tail
    inline void range(int b, int e){
        const __m256 all = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        int j = b;
        for(; j + 8 <= e; j += 8)
            step(j, all, _mm256_set1_epi32(-1), true);
        if(j < e){
            const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(e - j), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            step(j, _mm256_castsi256_ps(mask), mask, false);
        }
    }

    inline void culled(){}

    // horizontal sum of the 8 lanes
    static inline float hsum(__m256 v){
        __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
        return _mm_cvtss_f32(a);
    }
};

} // namespace

void eval_query_avx2(const EvalCtx& c, int k){
    const Query q = c.qs[k];
    const int id = c.perm ? c.perm[k] : k;
    Avx2Acc acc(c.soa, q, *c.g);
    visit(c, q, acc);
    finish(Avx2Acc::hsum(acc.num), Avx2Acc::hsum(acc.den), acc.count, *c.g, c.field[id], c.valid[id]);
}

} // namespace imls
