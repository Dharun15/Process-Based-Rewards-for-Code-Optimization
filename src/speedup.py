# /src/speedup.py
"""Measure how much faster a (correct) solution is than the scalar code.

Speed is reported separately and is not part of the training reward.
"""
import fcntl
import json
import os
import tempfile
from pathlib import Path

from src.correctness import HEADER, extract_code, get_arch_flags  # noqa: F401 (re-exported)
from src.train_util import parse_error_json
from src.verification.sandbox import run_limited

BENCHMARK_TEMPLATE = """
#include <benchmark/benchmark.h>

// scalar function
{{SCALAR_CODE}}

// simd function
{{SIMD_CODE}}

// benchmark template from SIMDBENCH
{{TEST_PERFORMANCE}}
"""

# Google Benchmark is found by the compiler if installed system-wide
# (`apt install libbenchmark-dev`). Otherwise set these two variables.
BENCHMARK_INCLUDE = os.environ.get("BENCHMARK_INCLUDE")
BENCHMARK_LIB = os.environ.get("BENCHMARK_LIB", "-lbenchmark")

# Several short repetitions in random order; the median ignores one-off slowdowns.
RUN_FLAGS = ("--benchmark_format=json", "--benchmark_repetitions=5", "--benchmark_min_time=0.02",
             "--benchmark_enable_random_interleaving=true")

LOCK_FILE = Path(tempfile.gettempdir()) / f"simd_speed_test_{os.getuid()}.lock"


def _failure(outcome, feedback):
    return {"success": False, "speedups": None, "avg_speedup": None, "scalar_times": None,
            "simd_times": None, "outcome": outcome, "feedback": feedback}


def _median_times(bench_data: dict):
    """{input size: median CPU time} for the scalar and the SIMD version."""
    scalar_times, simd_times = {}, {}
    for item in bench_data["benchmarks"]:
        if item.get("aggregate_name") != "median":
            continue
        # "Scalar/64/128/repeats:5" -> "Scalar", "64/128". Keep every dimension:
        # reading only the first made 2D and 3D sizes overwrite each other.
        name, *args = item["run_name"].split("/")
        size = "/".join(a for a in args if ":" not in a)
        times = scalar_times if "scalar" in name.lower() else simd_times
        times[size] = float(item["cpu_time"])
    return scalar_times, simd_times


def verify_speedup(task: dict, simd_solution: str, benchmark_path: str = None, timeout: int = 60) -> dict:
    """Compile and run the dataset's benchmark. Only one timing runs at a time per machine."""
    prefix, rest = BENCHMARK_TEMPLATE.replace("{{SCALAR_CODE}}", task["solution_scalar"]).split("{{SIMD_CODE}}")
    source = prefix + simd_solution + rest.replace("{{TEST_PERFORMANCE}}", task["test_performance"])

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "speed.cpp").write_text(source)
        built = run_limited(
            ["g++", "-std=c++17", "-O3", *get_arch_flags(task.get("intrinsic", "AVX")).split(),
             "-fdiagnostics-format=json", *([f"-I{BENCHMARK_INCLUDE}"] if BENCHMARK_INCLUDE else []),
             "speed.cpp", "-include", str(HEADER), benchmark_path or BENCHMARK_LIB,
             "-o", "speed.out", "-lpthread"],
            cwd=tmp, timeout=30)
        if built.returncode != 0:
            return _failure("compilation_error",
                            parse_error_json(built.stderr, "speed.cpp", prefix.count("\n")))
        with open(LOCK_FILE, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ran = run_limited(["./speed.out", *RUN_FLAGS], cwd=tmp, timeout=timeout, isolate_network=True)

    if ran.timed_out:
        return _failure("runtime_error", f"Speed test took longer than {timeout} seconds")
    if ran.returncode != 0:
        return _failure("runtime_error", ran.stderr[-600:])
    try:
        scalar_times, simd_times = _median_times(json.loads(ran.stdout))
    except (json.JSONDecodeError, KeyError) as error:
        return _failure("runtime_error", f"Could not read the benchmark output: {error}")
    speedups = {size: scalar_times[size] / simd_times[size]
                for size in scalar_times if simd_times.get(size, 0) > 0}
    if not speedups:
        return _failure("runtime_error", "The benchmark reported no comparable timings")
    avg_speedup = sum(speedups.values()) / len(speedups)
    return {"success": True, "speedups": speedups, "avg_speedup": avg_speedup,
            "scalar_times": scalar_times, "simd_times": simd_times,
            "outcome": "correct_fast" if avg_speedup > 1 else "correct_slow", "feedback": None}
