#include <immintrin.h>
void s111_simd(float *a, const float *b, size_t n) {
    // Odd elements are written, even ones only read. Blend keeps the even ones.
    size_t i = 1;
    for (; i + 8 <= n; i += 8) {
        __m256 old = _mm256_loadu_ps(a + i);
        __m256 sum = _mm256_add_ps(_mm256_loadu_ps(a + i - 1), _mm256_loadu_ps(b + i));
        _mm256_storeu_ps(a + i, _mm256_blend_ps(old, sum, 0x55));
    }
    for (; i < n; i += 2) {
        a[i] = a[i - 1] + b[i];
    }
}
