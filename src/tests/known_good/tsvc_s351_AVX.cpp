#include <immintrin.h>
void s351_simd(float *a, const float *b, const float *c, size_t n) {
    const __m256 alpha = _mm256_set1_ps(c[0]);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_fmadd_ps(alpha, _mm256_loadu_ps(b + i), _mm256_loadu_ps(a + i)));
    }
    for (; i < n; ++i) {
        a[i] += c[0] * b[i];
    }
}
