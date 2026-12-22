#include <immintrin.h>
void s341_simd(float *a, const float *b, size_t n) {
    // Move the positive elements of each group of 8 to the front, then advance by how many there were.
    size_t i = 0, j = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(b + i);
        unsigned keep = _mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GT_OQ));
        int order[8] = {0}, count = 0;
        for (int k = 0; k < 8; ++k) {
            order[count & 7] = k;
            count += (keep >> k) & 1;
        }
        __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(count), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        _mm256_maskstore_ps(a + j, mask, _mm256_permutevar8x32_ps(x, _mm256_loadu_si256((const __m256i*)order)));
        j += count;
    }
    for (; i < n; ++i) if (b[i] > 0.0f) a[j++] = b[i];
}
