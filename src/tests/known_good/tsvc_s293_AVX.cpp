#include <immintrin.h>
void s293_simd(float *a, size_t n) {
    const float a0 = a[0];
    const __m256 v = _mm256_set1_ps(a0);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(a + i, v);
    }
    for (; i < n; ++i) {
        a[i] = a0;
    }
}
