#include <immintrin.h>
void s222_simd(float *a, const float *b, const float *c, float *e, size_t n) {
    for (size_t k = 1; k < n; ++k) e[k] = e[k - 1] * e[k - 1];
    size_t i = 1;
    for (; i + 8 <= n; i += 8) {
        __m256 p = _mm256_mul_ps(_mm256_loadu_ps(b + i), _mm256_loadu_ps(c + i));
        _mm256_storeu_ps(a + i, _mm256_sub_ps(_mm256_add_ps(_mm256_loadu_ps(a + i), p), p));
    }
    for (; i < n; ++i) {
        a[i] += b[i] * c[i];
        a[i] -= b[i] * c[i];
    }
}
