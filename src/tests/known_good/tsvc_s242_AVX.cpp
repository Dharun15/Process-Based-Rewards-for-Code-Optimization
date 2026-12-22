#include <immintrin.h>
// Running sums of 8 floats: x0, x0+x1, x0+x1+x2, ...
static inline __m256 running_sum(__m256 x) {
    x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 4)));
    x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 8)));
    __m256 low = _mm256_permute2f128_ps(x, x, 0x08);  // low half moved to the high half
    return _mm256_add_ps(x, _mm256_permute_ps(low, 0xFF));
}
void s242_simd(float *a, const float *b, const float *c, const float *d, size_t n, float s1, float s2) {
    const __m256 step = _mm256_set1_ps(s1 + s2);
    __m256 carry = _mm256_set1_ps(a[0]);
    size_t i = 1;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_add_ps(_mm256_add_ps(step, _mm256_loadu_ps(b + i)), _mm256_add_ps(_mm256_loadu_ps(c + i), _mm256_loadu_ps(d + i)));
        __m256 s = _mm256_add_ps(running_sum(x), carry);
        _mm256_storeu_ps(a + i, s);
        carry = _mm256_permutevar8x32_ps(s, _mm256_set1_epi32(7));
    }
    for (; i < n; ++i) {
        a[i] = a[i - 1] + s1 + s2 + b[i] + c[i] + d[i];
    }
}
