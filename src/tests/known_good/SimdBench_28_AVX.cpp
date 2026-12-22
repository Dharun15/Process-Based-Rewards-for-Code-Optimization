#include <immintrin.h>
void matrix_vector_mul_simd(const float* mat, const float* vec, float* dst, size_t m, size_t n) {
    for (size_t i = 0; i < m; ++i) {
        const float* row = mat + i * n;
        __m256 acc = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 8 <= n; j += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(vec + j), acc);
        }
        float lane[8], sum = 0.0f;
        _mm256_storeu_ps(lane, acc);
        for (float x : lane) sum += x;
        for (; j < n; ++j) sum += row[j] * vec[j];
        dst[i] = sum;
    }
}
