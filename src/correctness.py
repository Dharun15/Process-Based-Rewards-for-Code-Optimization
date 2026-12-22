# /src/correctness.py
"""Decide whether a candidate is a correct solution that really uses AVX."""
import atexit
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

from src.train_util import parse_error_json
from src.verification import coverage
from src.verification.harness import build_program
from src.verification.sandbox import run_limited

HEADER = Path(__file__).parent / "utils.hpp"

# Smallest share of executed instructions that must be 256-bit. Scalar code measures
# exactly 0. The lowest correct hand-written solution so far measures 6% (a sum
# over at most ten elements). A tiny vector prefix measures well under 1%.
MIN_VECTOR_SHARE = 0.02

# A solution is only a function. Nothing here is needed to write one, and each
# could be used to reach the test itself.
_FORBIDDEN = re.compile(
    r"\b(?:_?_?asm_?_?|system|popen|exec[lv]\w*|fork|_?exit|_Exit|quick_exit|abort|syscall|"
    r"mmap|mprotect|signal|sigaction|atexit|constructor|destructor|correctness_check|humaneval_check|main|"
    r"vh|vh_\w+)\b"
    r"|#\s*(?:undef|pragma\s+GCC\s+(?:poison|push_options|optimize|target))"
    r"|#\s*include(?!\s*<(?:immintrin\.h|x86intrin\.h|[a-z]mmintrin\.h|avxintrin\.h|avx2intrin\.h|"
    r"[a-z_]+(?:\.h)?)>)"
)


_header_lock = threading.Lock()


@lru_cache(maxsize=None)
def _build_header(flags: tuple) -> str:
    folder = tempfile.mkdtemp(prefix="simd_header_")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    header = shutil.copy(HEADER, folder)
    subprocess.run(["g++", *flags, "-x", "c++-header", header, "-o", header + ".gch"],
                   check=True, capture_output=True, timeout=120)
    return header


def precompiled_header(*flags) -> str:
    """utils.hpp compiled once per set of flags. It is most of the compile time."""
    with _header_lock:
        return _build_header(flags)


def strip_comments(code: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", code, flags=re.S)


def forbidden_code(task_data: dict, simd_solution: str):
    """Return a message if the solution tries something other than solving the task."""
    code = strip_comments(simd_solution)
    found = _FORBIDDEN.search(code)
    if found:
        return f"`{found[0].strip()}` is not allowed. Write only the requested function."
    names = {"allclose", "Random", "printf", "ITERATIONS", task_data["entrypoint_simd"],
             task_data["entrypoint_scalar"]}
    for name in re.findall(r"#\s*define\s+(\w+)", code):
        if name in names or name in ("size_t", "float", "int", "if", "for", "return", "false", "true"):
            return f"Redefining `{name}` is not allowed."
    return None


def _result(outcome=None, feedback=None, compiles=False, correct=False, **extra) -> dict:
    return {"compiles": compiles, "correct": correct, "outcome": outcome, "feedback": feedback, **extra}


def verify_simd_correctness(task_data: dict, simd_solution: str, timeout: int = 30) -> dict:
    """
    Compile the candidate and compare it with the scalar code on many inputs.
    TSVC kernels also get valid lengths and random values beyond the dataset's test.
    """
    problem = forbidden_code(task_data, simd_solution)
    if problem:
        return _result("compilation_error", problem)

    token = secrets.token_hex(16)
    source, line_offset = build_program(task_data, simd_solution, token)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "test.cpp").write_text(source)
        flags = ("-std=c++17", "-O3", *get_arch_flags(task_data.get("intrinsic", "AVX")).split())
        built = run_limited(
            ["g++", *flags, "-fdiagnostics-format=json", "-include", precompiled_header(*flags),
             "test.cpp", "-o", "test.out"],
            cwd=tmp, timeout=timeout)
        if built.timed_out:
            return _result("compilation_error", "Compilation timed out")
        if built.returncode != 0:
            return _result("compilation_error", parse_error_json(built.stderr, "test.cpp", line_offset))

        ran = run_limited(["./test.out"], cwd=tmp, timeout=timeout, isolate_network=True)
        if ran.timed_out:
            return _result("runtime_error", "Execution error: (timed out)", compiles=True)
        if ran.returncode == 0 and token in ran.stdout:
            return _result(compiles=True, correct=True)
        if ran.returncode == 1:
            return _result("correctness_error", ran.stderr.strip()[-600:] or
                           "Your solution did not produce the expected outputs.", compiles=True)
        return _result("runtime_error", ran.stderr.strip()[-600:] or
                       f"The program stopped with code {ran.returncode}.", compiles=True)


def measure_vector_share(task_data: dict, simd_solution: str, timeout: int = 30):
    """Share of executed instructions that are 256-bit, or None if it cannot be measured."""
    share = _vector_share(task_data, simd_solution, timeout, ())
    if share is None:  # for example, the solution was declared `inline` and disappeared
        share = _vector_share(task_data, simd_solution, timeout, ("-fno-inline",))
    return share


def _vector_share(task_data, simd_solution, timeout, extra_flags):
    source, _ = build_program(task_data, simd_solution, "unused", coverage=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "cover.cpp").write_text(source)
        flags = ("-std=c++17", *coverage.COMPILE_FLAGS, *extra_flags,
                 *get_arch_flags(task_data.get("intrinsic", "AVX")).split())
        built = run_limited(
            ["g++", *flags, "-include", precompiled_header(*flags), "-S", "cover.cpp", "-o", "cover.s"],
            cwd=tmp, timeout=timeout)
        if built.returncode != 0:
            return None
        counted = coverage.instrument((tmp / "cover.s").read_text(), task_data["entrypoint_simd"])
        if counted is None:
            return None
        (tmp / "cover.s").write_text(counted)
        if run_limited(["g++", "cover.s", "-o", "cover.out"], cwd=tmp, timeout=timeout).returncode != 0:
            return None
        ran = run_limited(["./cover.out", "coverage"], cwd=tmp, timeout=timeout, isolate_network=True)
        found = re.search(r"^COVERAGE (\d+) (\d+)$", ran.stdout, re.M)
        if not found or int(found[2]) == 0:
            return None
        return int(found[1]) / int(found[2])


def get_arch_flags(intrinsic: str) -> str:
    """Get compiler flags for specific SIMD instruction set."""

    flags_map = {
        "SSE": "-msse -msse2 -msse3 -mssse3 -msse4.1 -msse4.2",
        "AVX": "-mavx -mavx2 -mfma",
        "Neon": "-march=armv8-a+simd",
        "SVE": "-march=armv8-a+sve",
        "RVV": "-march=rv64gcv"
    }

    return flags_map.get(intrinsic, "-march=native")


def extract_code(simd_code_raw: str) -> str:
    """
    Extracts code from model solution
    """
    # try to extract fenced code
    match = re.search(r'```[\w\+\-]*\s*\n(.*?)```', simd_code_raw, re.DOTALL)
    if match:
        code = match.group(1).strip()
    else:
        # Fallback: remove stray backticks if no match
        code = re.sub(r'```+', '', simd_code_raw).strip()
    return code
