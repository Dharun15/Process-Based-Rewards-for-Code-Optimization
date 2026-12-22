#include <immintrin.h>
void s481_simd(float *a, const float *b, const float *c, const float *d, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 neg = _mm256_cmp_ps(_mm256_loadu_ps(d + i), _mm256_setzero_ps(), _CMP_LT_OQ);
        if (_mm256_movemask_ps(neg)) break;  // the scalar loop finds the exact element
        _mm256_storeu_ps(a + i, _mm256_fmadd_ps(_mm256_loadu_ps(b + i), _mm256_loadu_ps(c + i), _mm256_loadu_ps(a + i)));
    }
    for (; i < n; ++i) {
        if (d[i] < 0.0f) break;
        a[i] += b[i] * c[i];
    }
}
