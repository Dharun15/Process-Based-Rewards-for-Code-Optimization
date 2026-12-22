#include <immintrin.h>
float s4115_simd(const float *a, const float *b, const int* ip, size_t n) {
    __m256 acc = _mm256_set1_ps(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_i32gather_ps(b, _mm256_loadu_si256((const __m256i*)(ip + i)), 4);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), g, acc);
    }
    float lane[8];
    _mm256_storeu_ps(lane, acc);
    float r = 0.0f;
    for (float x : lane) r = r + x;
    for (; i < n; ++i) {
        r += a[i] * b[ip[i]];
    }
    return r;
}
