#include <immintrin.h>
float s314_simd(const float *a, size_t n) {
    __m256 acc = _mm256_set1_ps(a[0]);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_max_ps(acc, _mm256_loadu_ps(a + i));
    }
    float lane[8];
    _mm256_storeu_ps(lane, acc);
    float r = a[0];
    for (float x : lane) r = x > r ? x : r;
    for (; i < n; ++i) {
        if (a[i] > r) r = a[i];
    }
    return r;
}
