#include <immintrin.h>
// Running sums of 8 floats: x0, x0+x1, x0+x1+x2, ...
static inline __m256 running_sum(__m256 x) {
    x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 4)));
    x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 8)));
    __m256 low = _mm256_permute2f128_ps(x, x, 0x08);  // low half moved to the high half
    return _mm256_add_ps(x, _mm256_permute_ps(low, 0xFF));
}
void s323_simd(float *a, float *b, const float *c, const float *d, const float *e, size_t n) {
    if (n == 0) return;
    __m256 carry = _mm256_set1_ps(b[0]);
    size_t i = 1;
    for (; i + 8 <= n; i += 8) {
        __m256 vc = _mm256_loadu_ps(c + i);
        __m256 ce = _mm256_mul_ps(vc, _mm256_loadu_ps(e + i));
        __m256 x = _mm256_fmadd_ps(vc, _mm256_loadu_ps(d + i), ce);
        __m256 s = _mm256_add_ps(running_sum(x), carry);
        _mm256_storeu_ps(b + i, s);
        _mm256_storeu_ps(a + i, _mm256_sub_ps(s, ce));
        carry = _mm256_permutevar8x32_ps(s, _mm256_set1_epi32(7));
    }
    for (; i < n; ++i) {
        a[i] = b[i - 1] + c[i] * d[i];
        b[i] = a[i] + c[i] * e[i];
    }
}
