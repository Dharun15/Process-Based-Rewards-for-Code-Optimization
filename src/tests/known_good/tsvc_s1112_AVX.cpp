#include <immintrin.h>
void s1112_simd(float *a, const float *b, size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(b + i), one));
    }
    for (; i < n; ++i) {
        a[i] = b[i] + 1.0f;
    }
}
