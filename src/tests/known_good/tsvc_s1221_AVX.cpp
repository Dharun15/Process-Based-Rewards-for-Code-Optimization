#include <immintrin.h>
void s1221_simd(const float *a, float *b, size_t n) {
    // Each element needs the one four places before it, so handle two groups of four at once.
    size_t i = 4;
    if (n >= 12) {
        __m256 carry = _mm256_broadcast_ps((const __m128*)b);
        for (; i + 8 <= n; i += 8) {
            __m256 x = _mm256_loadu_ps(a + i);
            __m256 s = _mm256_add_ps(_mm256_add_ps(x, _mm256_permute2f128_ps(x, x, 0x08)), carry);
            _mm256_storeu_ps(b + i, s);
            carry = _mm256_permute2f128_ps(s, s, 0x11);
        }
    }
    for (; i < n; ++i) b[i] = b[i - 4] + a[i];
}
