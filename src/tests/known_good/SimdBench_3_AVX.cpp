#include <immintrin.h>
void indexed_access_simd(const float *src, const int *indices, float *dst, size_t length) {
    size_t i = 0;
    for (; i + 8 <= length; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_i32gather_ps(src, _mm256_loadu_si256((const __m256i*)(indices + i)), 4));
    }
    for (; i < length; ++i) dst[i] = src[indices[i]];
    for (i = 0; i < length; ++i) dst[indices[i]] = src[i];  // AVX2 has no scatter
}
