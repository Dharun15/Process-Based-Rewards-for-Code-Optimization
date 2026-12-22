#include <immintrin.h>
void int_to_float_scaled_simd(const int32_t* A, int8_t scale, float* B, size_t size) {
    const __m256 s = _mm256_set1_ps((float)scale);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 x = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(A + i)));
        _mm256_storeu_ps(B + i, _mm256_mul_ps(x, s));
    }
    for (; i < size; ++i) {
        B[i] = (float)A[i] * scale;
    }
}
