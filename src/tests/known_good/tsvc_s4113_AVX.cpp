#include <immintrin.h>
void s4113_simd(float *a, const float *b, const float *c, const int* ip, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_i32gather_ps(b, _mm256_loadu_si256((const __m256i*)(ip + i)), 4);
        float out[8];
        _mm256_storeu_ps(out, _mm256_add_ps(g, _mm256_loadu_ps(c + i)));
        for (int k = 0; k < 8; ++k) a[ip[i + k]] = out[k];
    }
    for (; i < n; ++i) {
        a[ip[i]] = b[ip[i]] + c[i];
    }
}
