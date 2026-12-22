#include <immintrin.h>
void s173_simd(float *a, const float *b, size_t n) {
    const size_t k = n / 2;
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        _mm256_storeu_ps(a + i + k, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < k; ++i) {
        a[i + k] = a[i] + b[i];
    }
}
