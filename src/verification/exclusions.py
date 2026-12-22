"""TSVC kernels left out of RL training for now. See docs/rl_training_exclusions.md.

A kernel is listed only if every result is computed from the result just before it
and that chain cannot be reordered. AVX can then only decorate the solution, so the
AVX requirement would reward work that does not help.

This only affects RL training. The evaluation set (SimdBench) is never filtered.
"""

RL_EXCLUSIONS = {
    "tsvc_s232_AVX": "a[i] = a[i-1] * a[i-1] + b[i]: squares the previous result",
    "tsvc_s321_AVX": "a[i] += a[i-1] * b[i]: multiplies the previous result",
    "tsvc_s322_AVX": "a[i] += a[i-1] * b[i] + a[i-2] * c[i]: multiplies the two previous results",
    "tsvc_s2111_AVX": "a[j][i] = (a[j][i-1] + a[j-1][i]) / 1.9: needs the left and the upper result",
}


def use_for_rl(task: dict) -> bool:
    """TSVC minus the exclusions. SimdBench is held out for the final evaluation."""
    return task["dataset"] == "tsvc" and task["task_id"] not in RL_EXCLUSIONS


def use_for_evaluation(task: dict) -> bool:
    """All of SimdBench, unchanged."""
    return task["dataset"] == "simdbench"
