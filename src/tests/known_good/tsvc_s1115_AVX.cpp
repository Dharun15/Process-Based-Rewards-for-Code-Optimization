#include <immintrin.h>
void s1115_simd(float* aa_flat, const float* bb_flat, const float* cc_flat, size_t n_2d) {
    const int n = (int)n_2d;
    const __m256i column = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(n));
    for (size_t i = 0; i < n_2d; ++i) {
        float* a = aa_flat + i * n_2d;
        const float* b = bb_flat + i * n_2d;
        size_t j = 0;
        for (; j + 8 <= n_2d; j += 8) {
            __m256 c = _mm256_i32gather_ps(cc_flat + j * n_2d + i, column, 4);
            _mm256_storeu_ps(a + j, _mm256_fmadd_ps(_mm256_loadu_ps(a + j), c, _mm256_loadu_ps(b + j)));
        }
        for (; j < n_2d; ++j) {
            a[j] = a[j] * cc_flat[j * n_2d + i] + b[j];
        }
    }
}
