#include <immintrin.h>
// Running sums of 8 floats: x0, x0+x1, x0+x1+x2, ...
static inline __m256 running_sum(__m256 x) {
    x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 4)));
    x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 8)));
    __m256 low = _mm256_permute2f128_ps(x, x, 0x08);  // low half moved to the high half
    return _mm256_add_ps(x, _mm256_permute_ps(low, 0xFF));
}
float s3112_simd(const float *a, float *b, size_t n) {
    __m256 carry = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 s = _mm256_add_ps(running_sum(_mm256_loadu_ps(a + i)), carry);
        _mm256_storeu_ps(b + i, s);
        carry = _mm256_permutevar8x32_ps(s, _mm256_set1_epi32(7));
    }
    float sum = _mm256_cvtss_f32(carry);
    for (; i < n; ++i) {
        sum += a[i];
        b[i] = sum;
    }
    return sum;
}
