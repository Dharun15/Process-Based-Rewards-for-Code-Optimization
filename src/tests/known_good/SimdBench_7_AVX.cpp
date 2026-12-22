#include <immintrin.h>
float diagonal_sum_3d_simd(const float *array, size_t dim) {
    const size_t stride = dim * dim + dim + 1;
    const __m256i index = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32((int)stride));
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_i32gather_ps(array + i * stride, index, 4));
    }
    float lane[8], sum = 0.0f;
    _mm256_storeu_ps(lane, acc);
    for (float x : lane) sum += x;
    for (; i < dim; ++i) sum += array[i * stride];
    return sum;
}
