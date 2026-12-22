#include <immintrin.h>
#include <utility>
std::pair<float, int> s332_simd(const float *a, size_t n, int t_int) {
    const float t = (float)t_int;
    const __m256 vt = _mm256_set1_ps(t);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        int hit = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(a + i), vt, _CMP_GT_OQ));
        if (hit) {
            size_t at = i + __builtin_ctz(hit);
            return {a[at], (int)at};
        }
    }
    for (; i < n; ++i) {
        if (a[i] > t) return {a[i], (int)i};
    }
    return {-1.0f, -2};
}
