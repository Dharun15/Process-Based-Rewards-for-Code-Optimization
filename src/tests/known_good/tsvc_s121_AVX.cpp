#include <immintrin.h>
void s121_simd(float *a, const float *b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n - 1; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i + 1), _mm256_loadu_ps(b + i)));
    }
    for (; i < n - 1; ++i) {
        a[i] = a[i + 1] + b[i];
    }
}
