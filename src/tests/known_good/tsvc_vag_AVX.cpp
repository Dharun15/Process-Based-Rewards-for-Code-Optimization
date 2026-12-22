#include <immintrin.h>
void vag_simd(float *a, const float *b, const int* ip, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_i32gather_ps(b, _mm256_loadu_si256((const __m256i*)(ip + i)), 4));
    }
    for (; i < n; ++i) {
        a[i] = b[ip[i]];
    }
}
