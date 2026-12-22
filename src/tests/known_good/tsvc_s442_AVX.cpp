#include <immintrin.h>
void s442_simd(float *a, const float *b, const float *c, const float *d, const float *e, const int* indx, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i id = _mm256_loadu_si256((const __m256i*)(indx + i));
        __m256 x = _mm256_setzero_ps();
        const float* from[4] = {b, c, d, e};
        for (int k = 0; k < 4; ++k) {
            __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(id, _mm256_set1_epi32(k + 1)));
            x = _mm256_blendv_ps(x, _mm256_loadu_ps(from[k] + i), mask);
        }
        _mm256_storeu_ps(a + i, _mm256_fmadd_ps(x, x, _mm256_loadu_ps(a + i)));
    }
    for (; i < n; ++i) {
        float x = indx[i] == 1 ? b[i] : indx[i] == 2 ? c[i] : indx[i] == 3 ? d[i] : indx[i] == 4 ? e[i] : 0.0f;
        a[i] += x * x;
    }
}
