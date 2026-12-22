"""Wrong answers that the verifier must reject, built from a task's own scalar code."""
import re

INCLUDE = "#include <immintrin.h>\n"
_SIZE = re.compile(r"\b(?:size_t|int|unsigned|int64_t|uint32_t)\s+(n_2d|n|length|len|size|N)\b")


def scalar_copy(task) -> str:
    """The scalar solution under the SIMD name."""
    code = re.sub(rf"\b{re.escape(task['entrypoint_scalar'])}\b", task["entrypoint_simd"],
                  task["solution_scalar"])
    # Helpers defined next to the scalar function would be defined twice.
    for helper in ("MinMaxPair_scalar", "test_scalar_reference"):
        code = re.sub(rf"\b{helper}\b", helper.replace("_scalar", "") + "_copy", code)
    if task["task_id"] == "tsvc_s4121_AVX":
        code = re.sub(r"\bf\b", "f_copy", code)
    return code


def _split(task):
    """(code before the function, its signature, its body) of the scalar copy."""
    code = scalar_copy(task)
    name = re.search(rf"\b{re.escape(task['entrypoint_simd'])}\s*\([^;{{]*\)\s*(?:const\s*)?\{{", code)
    line = code.rfind("\n", 0, name.start()) + 1
    opening = name.end() - 1
    return code[:line], code[line:opening], code[opening:]


def _returns_void(signature) -> bool:
    return re.match(r"\s*(?:static |inline )*void\b", signature) is not None


def empty(task) -> str:
    before, signature, _ = _split(task)
    return f"{INCLUDE}{before}{signature}{{ {'' if _returns_void(signature) else 'return {};'} }}"


def unused_intrinsic(task) -> str:
    before, signature, body = _split(task)
    return (f"{INCLUDE}{before}{signature}{{\n    __m256 unused = _mm256_set1_ps(1.0f);\n"
            f"    (void)unused;\n{body[1:]}")


def skips_leftovers(task):
    """Handles only the first n - n % 8 elements. None where the task has no length argument."""
    before, signature, body = _split(task)
    size = _SIZE.search(signature)
    if not size or task["task_id"] in ("tsvc_s31111_AVX", "tsvc_s174_AVX"):  # these ignore n
        return None
    return f"{INCLUDE}{before}{signature}{{ {size[1]} = {size[1]} / 8 * 8; {body[1:]}"


FAKES = {"empty": empty, "scalar copy": scalar_copy, "unused intrinsic": unused_intrinsic,
         "skips leftovers": skips_leftovers}
