#include <immintrin.h>
void s2101_simd(float* aa_flat, const float* bb_flat, const float* cc_flat, size_t n_2d) {
    const size_t step = n_2d + 1;  // distance between diagonal elements
    const __m256i at = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32((int)step));
    size_t i = 0;
    for (; i + 8 <= n_2d; i += 8) {
        float* a = aa_flat + i * step;
        __m256 r = _mm256_fmadd_ps(_mm256_i32gather_ps(bb_flat + i * step, at, 4),
                                   _mm256_i32gather_ps(cc_flat + i * step, at, 4), _mm256_i32gather_ps(a, at, 4));
        float out[8];
        _mm256_storeu_ps(out, r);
        for (int k = 0; k < 8; ++k) a[k * step] = out[k];
    }
    for (; i < n_2d; ++i) aa_flat[i * step] += bb_flat[i * step] * cc_flat[i * step];
}
