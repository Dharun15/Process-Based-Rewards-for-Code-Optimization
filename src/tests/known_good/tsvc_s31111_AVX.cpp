#include <immintrin.h>
float s31111_simd(const float *a, size_t n) {
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(a + 8)),
                             _mm256_add_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(a + 24)));
    float lane[8], r = 0.0f;
    _mm256_storeu_ps(lane, s);
    for (float x : lane) r += x;
    return r;
}
