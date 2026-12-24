#include <immintrin.h>
float s319_simd(float *a, float *b, const float *c, const float *d, const float *e, size_t n) {
    __m256 acc = _mm256_set1_ps(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vc = _mm256_loadu_ps(c + i);
        __m256 va = _mm256_add_ps(vc, _mm256_loadu_ps(d + i));
        __m256 vb = _mm256_add_ps(vc, _mm256_loadu_ps(e + i));
        _mm256_storeu_ps(a + i, va);
        _mm256_storeu_ps(b + i, vb);
        acc = _mm256_add_ps(acc, _mm256_add_ps(va, vb));
    }
    float lane[8];
    _mm256_storeu_ps(lane, acc);
    float r = 0.0f;
    for (float x : lane) r = r + x;
    for (; i < n; ++i) {
        a[i] = c[i] + d[i];
        b[i] = c[i] + e[i];
        r += a[i] + b[i];
    }
    return r;
}
