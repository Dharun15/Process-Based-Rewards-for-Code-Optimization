#include <immintrin.h>
void s221_simd(float *a, float *b, const float *c, const float *d, size_t n) {
    // The a update is parallel; the running sum in b stays scalar.
    size_t i = 1;
    for (; i + 8 <= n; i += 8) {
        __m256 na = _mm256_fmadd_ps(_mm256_loadu_ps(c + i), _mm256_loadu_ps(d + i), _mm256_loadu_ps(a + i));
        _mm256_storeu_ps(a + i, na);
        float add[8];
        _mm256_storeu_ps(add, _mm256_add_ps(na, _mm256_loadu_ps(d + i)));
        for (int k = 0; k < 8; ++k) b[i + k] = b[i + k - 1] + add[k];
    }
    for (; i < n; ++i) {
        a[i] += c[i] * d[i];
        b[i] = b[i - 1] + a[i] + d[i];
    }
}
