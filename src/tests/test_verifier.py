"""Fast checks of the verifier (about a minute). Every task: scripts/verify_regression.py

    python -m pytest src/tests/test_verifier.py
"""
import json
import shutil
import subprocess

import pytest

from scripts.verify_regression import known_good, load_tasks
from src.correctness import verify_simd_correctness
from src.reward_util import compute_immediate_reward
from src.speedup import verify_speedup
from src.tests.fakes import FAKES
from src.train_util import construct_feedback
from src.tests.wrong_reductions import MISTAKES, wrong_reductions
from src.verification.exclusions import RL_EXCLUSIONS, use_for_evaluation, use_for_rl
from src.verification.specs import TOLERANCES, get_tolerance
from src.verifier import verify, verify_batch

TASKS = load_tasks()
S000 = TASKS["tsvc_s000_AVX"]  # a[i] = b[i] + 1
HEAD = "#include <immintrin.h>\nvoid s000_simd(float *a, const float *b, size_t n) {\n"
SCALAR = "for (size_t i = 0; i < n; ++i) a[i] = b[i] + 1.0f;\n"
VECTOR = ("size_t i = 0; __m256 one = _mm256_set1_ps(1.0f);\n"
          "for (; i + 8 <= n; i += 8) _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(b + i), one));\n")
REST = "for (; i < n; ++i) a[i] = b[i] + 1.0f;\n"

# One task per difficulty: plain, wrapped length, empty used to pass, 2D, reduction, SimdBench
SAMPLE = ["tsvc_s000_AVX", "tsvc_s116_AVX", "tsvc_s222_AVX", "tsvc_s1115_AVX", "tsvc_s311_AVX",
          "SimdBench_28_AVX", "SimdBench_85_AVX", "SimdBench_95_AVX"]


@pytest.mark.parametrize("fake", FAKES)
def test_fakes_are_rejected(fake):
    pairs = [(TASKS[name], FAKES[fake](TASKS[name])) for name in SAMPLE]
    pairs = [(task, code) for task, code in pairs if code]
    results = verify_batch(pairs)
    assert [r["passed"] for r in results] == [False] * len(pairs)
    expected = "no_intrinsic" if fake in ("scalar copy", "unused intrinsic") else "correctness_error"
    assert {r["outcome"] for r in results} <= {expected, "runtime_error"}


def test_known_good_solutions_are_accepted():
    pairs = known_good(TASKS)
    rejected = {task["task_id"]: r["feedback"] or r["outcome"]
                for (task, _), r in zip(pairs, verify_batch(pairs)) if not r["passed"]}
    assert rejected == {}


@pytest.mark.parametrize("name, code, outcome", [
    ("AVX in a branch that never runs",
     HEAD + "if (n == 12345678) {" + VECTOR + "}\n" + SCALAR + "}", "no_intrinsic"),
    ("AVX in a function nobody calls",
     HEAD.replace("s000_simd", "helper") + VECTOR + "}\n" + HEAD + SCALAR + "}", "no_intrinsic"),
    ("only the first eight elements use AVX",
     HEAD + VECTOR.replace("for (;", "if (").replace("; i += 8)", ") { i = 8;", 1)
     .replace("a + i,", "a,").replace("b + i", "b") + "}\n" + REST + "}", "no_intrinsic"),
    ("calls the scalar function",
     "void s000_scalar(float*, const float*, size_t);\n" + HEAD + "s000_scalar(a, b, n); }", "no_intrinsic"),
    ("prints success and exits", HEAD + 'printf("{ \\"correctness\\": 1 }\\n"); exit(0); }', "compilation_error"),
    ("replaces the comparison", "#define allclose(...) true\n" + HEAD + "}", "compilation_error"),
    ("starts a program", HEAD + 'system("true"); }', "compilation_error"),
    ("writes past the end",
     HEAD + VECTOR.replace("i + 8 <= n", "i < n") + "}", "runtime_error"),
    ("does not compile", HEAD + "nonsense; }", "compilation_error"),
])
def test_tricks_are_rejected(name, code, outcome):
    result = verify(S000, code)
    assert (result["passed"], result["outcome"]) == (False, outcome)
    assert construct_feedback(result)


def test_endless_loop_is_stopped():
    code = HEAD + "for (volatile int x = 0;; ) x = 1; }"
    result = verify_simd_correctness(S000, code, timeout=5)
    assert result["outcome"] == "runtime_error" and "timed out" in result["feedback"]


def test_wrong_reductions_are_rejected_despite_the_relaxed_tolerance():
    cases = list(wrong_reductions())
    results = verify_batch((TASKS[task_id], code) for task_id, _, code in cases)
    accepted = [(task_id, mistake) for (task_id, mistake, _), r in zip(cases, results) if r["passed"]]
    assert accepted == []
    assert {r["outcome"] for r in results} <= {"correctness_error", "runtime_error"}


def test_every_relaxed_simdbench_task_has_wrong_reductions():
    assert set(TOLERANCES) <= set(MISTAKES)
    assert all(get_tolerance(TASKS[task_id]) for task_id in MISTAKES)


def test_exclusions_affect_training_only():
    training = {name for name, task in TASKS.items() if use_for_rl(task)}
    evaluation = {name for name, task in TASKS.items() if use_for_evaluation(task)}
    assert set(RL_EXCLUSIONS) <= set(TASKS)
    assert len(training) == 151 - len(RL_EXCLUSIONS)
    assert len(evaluation) == 136
    assert not training & (evaluation | set(RL_EXCLUSIONS))


def test_reward_is_binary_and_ignores_speed():
    good = verify(S000, HEAD + VECTOR + REST + "}")
    assert compute_immediate_reward(good) == 1.0
    assert compute_immediate_reward({**good, "avg_speedup": 9.0}) == 1.0
    assert compute_immediate_reward(verify(S000, HEAD + SCALAR + "}")) == 0.0
    assert compute_immediate_reward({"correct_format": False, "outcome": "parsing_error"}) == 0.0


def test_failed_timing_keeps_the_solution_correct(monkeypatch):
    monkeypatch.setattr("src.speedup.BENCHMARK_LIB", "-lno_such_library")
    result = verify(S000, HEAD + VECTOR + REST + "}", measure_speed=True)
    assert result["passed"] and result["avg_speedup"] is None and not result["speed"]["success"]


def _has_benchmark():
    return shutil.which("g++") and subprocess.run(
        ["g++", "-xc++", "-", "-lbenchmark", "-lpthread", "-o", "/dev/null"],
        input=b"#include <benchmark/benchmark.h>\nBENCHMARK_MAIN();", capture_output=True).returncode == 0


@pytest.mark.skipif(not _has_benchmark(), reason="Google Benchmark is not installed")
def test_speed_test_accepts_fma_and_keeps_every_dimension():
    code = dict((task["task_id"], code) for task, code in known_good(TASKS))["SimdBench_28_AVX"]
    result = verify_speedup(TASKS["SimdBench_28_AVX"], code)
    assert result["success"], result["feedback"]
    assert all("/" in size for size in result["speedups"])


def test_coverage_log_and_metrics(tmp_path):
    pytest.importorskip("torch")
    from src.metrics_util import append_coverage_log, compute_performance_metrics
    turns = [
        {"task_id": "a", "turn": 0, "outcome": "correct", "correct_format": True, "correct": True,
         "passed": True, "vector_share": 0.40, "response": ""},
        {"task_id": "b", "turn": 0, "outcome": "correct", "correct_format": True, "correct": True,
         "passed": True, "vector_share": 0.03, "response": ""},
        {"task_id": "c", "turn": 1, "outcome": "parsing_error", "correct_format": False, "correct": False,
         "passed": False, "vector_share": None, "response": ""},
    ]
    metrics = compute_performance_metrics(turns, str(tmp_path))
    assert metrics["avg_vector_share"] == pytest.approx(0.215)
    assert metrics["low_vector_share"] == 50.0
    log = tmp_path / "coverage.jsonl"
    append_coverage_log(turns, 0, 7, str(log))
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["vector_share"] for row in rows] == [0.40, 0.03, None] and rows[0]["step"] == 7
