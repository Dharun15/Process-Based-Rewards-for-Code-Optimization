#include <immintrin.h>
void s116_simd(float *a, size_t n) {
    // Every element becomes a[i] * a[i + 1], using the old a[i + 1].
    size_t blocks = (n - 5 + 4) / 5;
    size_t end = blocks * 5;
    size_t i = 0;
    for (; i + 8 <= end; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(a + i + 1)));
    }
    for (; i < end; ++i) {
        a[i] = a[i + 1] * a[i];
    }
}
