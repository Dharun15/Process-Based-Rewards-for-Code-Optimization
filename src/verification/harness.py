"""Build the C++ test program for one task and one candidate solution.

Layout: scalar code, candidate, the dataset's own test, our extra test (TSVC only),
then `main`. The success line contains a random token that is defined after the
candidate, so a candidate cannot pass by printing a success message and exiting.
"""
import re

from src.verification.specs import POSITIVE, get_spec, get_tolerance, sizes_for

# The dataset's `main` only prints its verdict. Catch that call instead of trusting stdout.
VERDICT = r"""
#include <cstring>
namespace vh {
static bool dataset_passed = false;
static int verdict(const char*, const char* value) { dataset_passed = !strcmp(value, "1"); return 0; }
}
#define main vh_dataset_main
#define printf vh::verdict
"""

RUNTIME = r"""
#include <sys/mman.h>
#include <unistd.h>
#include <csignal>
#include <tuple>
#include <utility>
namespace vh {
static char where[256] = "the original test";

static void on_crash(int sig) {
    const char* what = sig == SIGFPE ? "Arithmetic error" :
        "Invalid memory access (outside the arrays, or an aligned load/store on unaligned data)";
    char msg[512];
    int len = snprintf(msg, sizeof msg, "%s in %s.\n", what, where);
    if (write(2, msg, len)) {}
    _exit(99);
}

// Each array sits between two unreadable pages. It either ends exactly at the second page,
// so going past the end crashes, or (`at_front`) starts exactly after the first one, so going
// before the start crashes. The unused rest of the page is checked for stray writes.
static bool at_front = false;
template <typename T> struct Guarded {
    char* base; size_t bytes, total, page; T* p; size_t n;
    explicit Guarded(const std::vector<T>& v) : n(v.size()) {
        page = sysconf(_SC_PAGESIZE);
        bytes = (n * sizeof(T) + page - 1) / page * page;
        if (!bytes) bytes = page;
        total = bytes + 2 * page;
        base = (char*)mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) { perror("mmap"); _exit(98); }
        mprotect(base, page, PROT_NONE);
        mprotect(base + page + bytes, page, PROT_NONE);
        memset(base + page, 0x5A, bytes);
        p = (T*)(base + page + (at_front ? 0 : bytes - n * sizeof(T)));
        if (n) memcpy(p, v.data(), n * sizeof(T));
    }
    Guarded(const Guarded&) = delete;
    ~Guarded() { munmap(base, total); }
    bool surroundings_ok() const {
        for (char* c = base + page; c < base + page + bytes; ++c)
            if ((c < (char*)p || c >= (char*)(p + n)) && *c != 0x5A) return false;
        return true;
    }
};

// Inputs are about 1 in size, so 2e-5 allows FMA and reordered sums but no real mistake.
static bool same(float x, float y) {
    if (x == y || (std::isnan(x) && std::isnan(y))) return true;
    return std::fabs((double)x - y) <= 2e-5 + 2e-5 * std::fabs((double)x);
}
static bool same(int x, int y) { return x == y; }
template <typename A, typename B> bool same(const std::pair<A, B>& x, const std::pair<A, B>& y) {
    return same(x.first, y.first) && same(x.second, y.second);
}
template <typename A, typename B, typename C>
bool same(const std::tuple<A, B, C>& x, const std::tuple<A, B, C>& y) {
    return same(std::get<0>(x), std::get<0>(y)) && same(std::get<1>(x), std::get<1>(y))
        && same(std::get<2>(x), std::get<2>(y));
}

template <typename T>
bool check(const char* name, const Guarded<T>& expected, const Guarded<T>& got) {
    for (size_t i = 0; i < expected.n; ++i) if (!same(expected.p[i], got.p[i])) {
        std::cerr << "Wrong result in " << where << ": " << name << "[" << i << "] should be "
                  << expected.p[i] << " but is " << got.p[i] << ".\n";
        return false;
    }
    if (!got.surroundings_ok()) {
        std::cerr << "Wrote outside " << name << " in " << where << ".\n";
        return false;
    }
    return true;
}

static std::vector<float> floats(Random& rng, size_t n, const std::string& kind) {
    std::vector<float> v(n);
    for (auto& x : v) {
        if (kind == "small" || kind == "one_large") x = rng.uniform<float>(0.05f, 0.2f);
        else if (kind == "near_one") x = rng.uniform<float>(0.9f, 1.1f);
        else x = rng.uniform<float>(0.25f, 2.0f);
        if ((kind == "mixed" || kind == "zeros") && rng.random_bool()) x = -x;
        if (kind == "zeros" && rng.randint<int>(0, 3) == 0) x = 0.0f;
    }
    if (n && rng.random_bool()) {
        size_t at = rng.randint<size_t>(0, n - 1);
        if (kind == "one_negative") v[at] = -1.0f;
        if (kind == "one_large") v[at] = 3.0f;
    }
    return v;
}
static std::vector<int> ints(Random& rng, size_t n, const std::string& kind, int limit) {
    std::vector<int> v(n);
    if (kind == "permutation") { std::iota(v.begin(), v.end(), 0); rng.shuffle(v); }
    else for (auto& x : v) x = rng.randint<int>(0, limit - 1);
    return v;
}
}  // namespace vh
"""

MAIN = r"""
int main(int argc, char**) {
    for (int s : {SIGSEGV, SIGBUS, SIGFPE, SIGILL}) signal(s, vh::on_crash);
    VH_RESET();
    vh_dataset_main();
    if (!vh::dataset_passed) return 1;
    VH_REPORT();
    if (argc == 1 && !vh_extra_check()) return 1;
    printf("\n%s\n", "@TOKEN@");
    return 0;
}
"""


def _signature(task):
    """[(type, is_pointer, is_const, name)] and the return type of a TSVC kernel."""
    name = re.escape(task["entrypoint_simd"])
    found = re.search(r"([\w:<>, ]+?)\s+" + name + r"\s*\(([^)]*)\)\s*;", task["test_correctness"])
    params = []
    for raw in found[2].split(","):
        base, pname = re.match(r"(.*?)(\w+)\s*$", raw.strip(), re.S).groups()
        params.append((base.replace("const", "").replace("*", "").strip(), "*" in base,
                       "const" in base, pname))
    return found[1].strip(), params


def tsvc_extra_check(task) -> str:
    """Compare scalar and candidate on many valid lengths and random values."""
    spec = get_spec(task["subtype"])
    ret, params = _signature(task)
    names = [p[3] for p in params]
    size = "n_2d" if "n_2d" in names else "n"
    sizes = sizes_for(spec, size == "n_2d")
    lines, scalar_args, simd_args, checks = [], [], [], []

    int_args = [p for p in params if p[0] == "int" and not p[1]]
    combos = 1
    for _, _, _, name in int_args:  # every combination of the listed options
        options = spec.ints[name]
        lines.append(f"int {name}_options[] = {{{', '.join(options)}}}; "
                     f"int {name} = {name}_options[(round / {combos}) % {len(options)}];")
        combos *= len(options)
    if "n_1d" in names:
        lines.append("size_t n_1d = n_2d + 3;")
    for ctype, pointer, const, name in params:
        if not pointer:
            if ctype == "float":
                lines.append(f"float {name} = rng.uniform<float>(0.25f, 2.0f);")
            scalar_args.append(name)
            simd_args.append(name)
            continue
        default = size
        if size == "n_2d" and ctype == "float":
            default = "n_2d * n_2d" if "flat" in name else ("n_1d" if "n_1d" in names else "n_2d")
        extent = spec.extents.get(name, default)
        if ctype == "int":
            kind, limit = spec.indices[name]
            data = f'vh::ints(rng, {extent}, "{kind}", (int)({limit}))'
        else:
            data = f'vh::floats(rng, {extent}, "{spec.values.get(name, POSITIVE)}")'
        lines.append(f"auto {name}_data = {data}; "
                     f"vh::Guarded<{ctype}> {name}_ref({name}_data), {name}_got({name}_data);")
        scalar_args.append(f"{name}_ref.p")
        simd_args.append(f"{name}_got.p")
        checks.append(f'if (!vh::check("{name}", {name}_ref, {name}_got)) return false;')

    ref = f"{task['entrypoint_scalar']}({', '.join(scalar_args)})"
    got = f"{task['entrypoint_simd']}({', '.join(simd_args)})"
    if ret == "void":
        calls = f"{ref}; {got};"
    else:
        calls = (f"auto expected = {ref}; auto actual = {got}; if (!vh::same(expected, actual)) "
                 '{ std::cerr << "Wrong return value in " << vh::where << ".\\n"; return false; }')
    rounds = max(4, 2 * combos)
    body = "\n        ".join(lines + [calls] + checks)
    return f"""
static bool vh_extra_check() {{
    Random rng(20261222u);
    for (size_t {size} : {{{", ".join(f"size_t({n})" for n in sizes)}}})
    for (int round = 0; round < {rounds}; ++round) {{
        vh::at_front = round >= {rounds // 2};
        snprintf(vh::where, sizeof vh::where, "a test with {size} = %zu", {size});
        {body}
    }}
    return true;
}}
"""


def build_program(task, simd_solution: str, token: str, coverage: bool = False):
    """Return (C++ source, number of lines before the candidate)."""
    prefix = f"// Scalar solution\n{task['solution_scalar']}\n\n// SIMD solution\n"
    counters = ('extern "C" { volatile unsigned long long vh_vector = 0, vh_total = 0; }\n'
                "#define VH_RESET() (vh_vector = 0, vh_total = 0)\n"
                '#define VH_REPORT() printf("\\nCOVERAGE %llu %llu\\n", vh_vector, vh_total)\n'
                if coverage else "#define VH_RESET()\n#define VH_REPORT()\n")
    if task["dataset"] == "tsvc":
        extra = tsvc_extra_check(task)
    else:  # SimdBench already draws random lengths and values
        extra = "static bool vh_extra_check() { return true; }\n"
    limits = get_tolerance(task)
    tolerance = f"#define allclose(x, y) allclose(x, y, {limits[0]}, {limits[1]})" if limits else ""
    source = "\n".join([
        prefix + simd_solution, "",
        VERDICT, tolerance, task["test_correctness"], "#undef main\n#undef printf\n#undef allclose",
        RUNTIME, counters, extra, MAIN.replace("@TOKEN@", token)])
    return source, prefix.count("\n")
