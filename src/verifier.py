# src/verifier.py
"""Judge a candidate: compiles -> correct on all valid inputs -> really uses AVX."""
import os
from concurrent.futures import ThreadPoolExecutor

from src.correctness import MIN_VECTOR_SHARE, measure_vector_share, verify_simd_correctness
from src.speedup import verify_speedup


def verify(task: dict, sol_simd: str, measure_speed: bool = False) -> dict:
    """
    Return the verdict and the feedback for the next attempt.

    `correct`       the outputs match the scalar code
    `uses_simd`     enough of the executed work is 256-bit AVX (None if not checked)
    `passed`        both of the above; this alone decides the reward
    `avg_speedup`   only with measure_speed=True; a failed timing never changes `passed`
    """
    verif = verify_simd_correctness(task, sol_simd)
    verif.update(correct_format=True, passed=False, uses_simd=None, vector_share=None,
                 avg_speedup=None, speed=None)
    if not verif["correct"]:
        return verif

    share = measure_vector_share(task, sol_simd)
    verif["vector_share"] = share
    verif["uses_simd"] = share is not None and share >= MIN_VECTOR_SHARE
    if not verif["uses_simd"]:
        verif.update(outcome="no_intrinsic", intrinsic=task.get("intrinsic", "AVX"))
        return verif

    verif.update(passed=True, outcome="correct")
    if measure_speed:
        speed = verify_speedup(task, sol_simd)
        verif["speed"] = speed
        if speed["success"]:
            verif.update(outcome=speed["outcome"], avg_speedup=speed["avg_speedup"])
    return verif


def verify_batch(pairs, workers: int = None, measure_speed: bool = False) -> list:
    """verify() for many (task, solution) pairs at once. Results keep the input order."""
    pairs = list(pairs)
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        results = list(pool.map(lambda pair: verify(*pair), pairs))
    if measure_speed:  # afterwards, on a quiet machine, one at a time
        for (task, solution), verif in zip(pairs, results):
            if verif["passed"]:
                speed = verify_speedup(task, solution)
                verif["speed"] = speed
                if speed["success"]:
                    verif.update(outcome=speed["outcome"], avg_speedup=speed["avg_speedup"])
    return results
