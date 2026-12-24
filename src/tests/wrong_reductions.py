"""Sums and products that are slightly wrong.

Some tests compare floats with a relaxed tolerance, because adding in another order
rounds differently. These mistakes must still be caught. Each one changes a correct
AVX solution from known_good/ in one place.
"""
from pathlib import Path

KNOWN_GOOD = Path(__file__).parent / "known_good"

_LANES = "for (float x : lane)"
_SKIP_LANE = "for (float x : {lane[0], lane[1], lane[2], lane[3], lane[4], lane[5], lane[6]})"

# name -> (what to replace, replacement)
_HORIZONTAL = {
    "forgets one of the eight lanes": (_LANES, _SKIP_LANE),
    "adds one lane twice": (_LANES, _SKIP_LANE.replace("lane[6]}", "lane[6], lane[7], lane[7]}")),
}
_LOOP = {
    "skips the first element": ("size_t i = 0;", "size_t i = 1;"),
    "forgets the last element": ("; i < n; ++i)", "; i + 1 < n; ++i)"),
}
_RESULT = {
    "result is 0.01% too large": ("return r;", "return r * 1.0001f;"),
}
_ARRAY_RESULT = {
    "forgets the carry between blocks": ("        carry = ", "        // carry = "),
    "carry is 0.01% too large": (", carry);", ", _mm256_mul_ps(carry, _mm256_set1_ps(1.0001f)));"),
}

_SUM = {**_HORIZONTAL, **_LOOP, **_RESULT}
MISTAKES = {
    "tsvc_s311_AVX": {**_SUM, "starts at 0.001": ("float r = 0.0f;", "float r = 0.001f;")},
    "tsvc_vsumr_AVX": _SUM,
    "tsvc_s312_AVX": _SUM,
    "tsvc_s313_AVX": {**_SUM, "adds where it should multiply": ("a[i] * b[i]", "a[i] + b[i]")},
    "tsvc_vdotr_AVX": _SUM,
    "tsvc_s319_AVX": {**_SUM, "leaves one array out of the sum": ("_mm256_add_ps(va, vb)", "va")},
    "tsvc_s4115_AVX": _SUM,
    "tsvc_s31111_AVX": {**_HORIZONTAL, **_RESULT},
    "tsvc_s242_AVX": _ARRAY_RESULT,
    "tsvc_s323_AVX": _ARRAY_RESULT,
    "tsvc_s3112_AVX": _ARRAY_RESULT,
    "SimdBench_7_AVX": {
        **_HORIZONTAL,
        "skips the first element": ("size_t i = 0;", "size_t i = 1;"),
        "forgets the last element": ("; i < dim; ++i)", "; i + 1 < dim; ++i)"),
        "result is 0.01% too large": ("return sum;", "return sum * 1.0001f;"),
    },
    "SimdBench_28_AVX": {
        **_HORIZONTAL,
        "skips the first element": ("size_t j = 0;", "size_t j = 1;"),
        "forgets the last element": ("; j < n; ++j)", "; j + 1 < n; ++j)"),
        "result is 0.01% too large": ("dst[i] = sum;", "dst[i] = sum * 1.0001f;"),
    },
}


def wrong_reductions():
    """Yield (task_id, mistake, code)."""
    for task_id, mistakes in MISTAKES.items():
        code = (KNOWN_GOOD / f"{task_id}.cpp").read_text()
        for mistake, (old, new) in mistakes.items():
            assert old in code, f"{task_id}: cannot apply '{mistake}'"
            yield task_id, mistake, code.replace(old, new, 1)
