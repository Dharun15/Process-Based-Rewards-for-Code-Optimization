#include <immintrin.h>
void s253_simd(float *a, const float *b, float *c, const float *d, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i), vb = _mm256_loadu_ps(b + i), vc = _mm256_loadu_ps(c + i);
        __m256 mask = _mm256_cmp_ps(va, vb, _CMP_GT_OQ);
        __m256 s = _mm256_fnmadd_ps(vb, _mm256_loadu_ps(d + i), va);
        _mm256_storeu_ps(c + i, _mm256_blendv_ps(vc, _mm256_add_ps(vc, s), mask));
        _mm256_storeu_ps(a + i, _mm256_blendv_ps(va, s, mask));
    }
    for (; i < n; ++i) {
        if (a[i] > b[i]) {
            float s = a[i] - b[i] * d[i];
            c[i] += s;
            a[i] = s;
        }
    }
}
