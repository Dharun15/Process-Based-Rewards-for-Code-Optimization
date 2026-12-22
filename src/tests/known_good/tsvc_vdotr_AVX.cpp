#include <immintrin.h>
float vdotr_simd(const float *a, const float *b, size_t n) {
    __m256 acc = _mm256_set1_ps(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float lane[8];
    _mm256_storeu_ps(lane, acc);
    float r = 0.0f;
    for (float x : lane) r = r + x;
    for (; i < n; ++i) {
        r += a[i] * b[i];
    }
    return r;
}
