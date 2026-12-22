#include <immintrin.h>
float max_element_simd(std::vector<float> l) {
    __m256 acc = _mm256_set1_ps(-10000.0f);
    size_t i = 0;
    for (; i + 8 <= l.size(); i += 8) acc = _mm256_max_ps(acc, _mm256_loadu_ps(l.data() + i));
    float lane[8], best = -10000.0f;
    _mm256_storeu_ps(lane, acc);
    for (float x : lane) if (x > best) best = x;
    for (; i < l.size(); ++i) if (l[i] > best) best = l[i];
    return best;
}
