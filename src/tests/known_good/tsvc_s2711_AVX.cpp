#include <immintrin.h>
void s2711_simd(float *a, const float *b, const float *c, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 old = _mm256_loadu_ps(a + i), vb = _mm256_loadu_ps(b + i);
        __m256 sum = _mm256_fmadd_ps(vb, _mm256_loadu_ps(c + i), old);
        __m256 mask = _mm256_cmp_ps(vb, _mm256_setzero_ps(), _CMP_NEQ_UQ);
        _mm256_storeu_ps(a + i, _mm256_blendv_ps(old, sum, mask));
    }
    for (; i < n; ++i) {
        if (b[i] != 0.0f) a[i] += b[i] * c[i];
    }
}
