#include <immintrin.h>
void s2275_simd(float* a, const float* b, const float* c, const float* d, float* aa_flat, const float* bb_flat, const float* cc_flat, size_t n_2d, size_t n_1d) {
    auto multiply_add = [](float* out, const float* base, const float* x, const float* y, size_t n) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), _mm256_loadu_ps(base + i)));
        }
        for (; i < n; ++i) out[i] = base[i] + x[i] * y[i];
    };
    multiply_add(aa_flat, aa_flat, bb_flat, cc_flat, n_2d * n_2d);
    multiply_add(a, b, c, d, n_2d);
}
