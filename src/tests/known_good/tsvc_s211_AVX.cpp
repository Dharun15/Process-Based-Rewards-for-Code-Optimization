#include <immintrin.h>
void s211_simd(float *a, float *b, const float *c, const float *d, const float *e, size_t n) {
    // a[i] needs the new b[i - 1]. Moving the b update one element ahead allows two loops.
    if (n < 3) return;
    a[1] = b[0] + c[1] * d[1];
    size_t i = 1;
    for (; i + 8 <= n - 2; i += 8) {
        __m256 nb = _mm256_fnmadd_ps(_mm256_loadu_ps(e + i), _mm256_loadu_ps(d + i), _mm256_loadu_ps(b + i + 1));
        _mm256_storeu_ps(b + i, nb);
        _mm256_storeu_ps(a + i + 1, _mm256_fmadd_ps(_mm256_loadu_ps(c + i + 1), _mm256_loadu_ps(d + i + 1), nb));
    }
    for (; i < n - 2; ++i) {
        b[i] = b[i + 1] - e[i] * d[i];
        a[i + 1] = b[i] + c[i + 1] * d[i + 1];
    }
    b[n - 2] = b[n - 1] - e[n - 2] * d[n - 2];
}
