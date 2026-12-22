#include <immintrin.h>
#include <cstring>
void int_bits_to_float_simd(const uint32_t* A, float* B, size_t size) {
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        _mm256_storeu_ps(B + i, _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(A + i))));
    }
    for (; i < size; ++i) {
        memcpy(B + i, A + i, sizeof(float));
    }
}
