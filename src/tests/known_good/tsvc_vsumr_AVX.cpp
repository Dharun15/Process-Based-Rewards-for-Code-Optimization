#include <immintrin.h>
float vsumr_simd(const float *a, size_t n) {
    __m256 acc = _mm256_set1_ps(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(a + i));
    }
    float lane[8];
    _mm256_storeu_ps(lane, acc);
    float r = 0.0f;
    for (float x : lane) r = r + x;
    for (; i < n; ++i) {
        r += a[i];
    }
    return r;
}
