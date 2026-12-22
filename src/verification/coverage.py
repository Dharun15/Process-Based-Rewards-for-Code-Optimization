"""Measure how much of a solution's executed work is really 256-bit AVX.

Searching the text for `_mm256_` is easy to fool with an unused intrinsic, and
searching the compiled code is fooled by AVX in a branch that never runs. So we:

1. compile with automatic vectorization off, so scalar code stays scalar;
2. add counters to every basic block reachable from the candidate function;
3. run the dataset's test and report 256-bit instructions / all instructions.
"""
import re

COMPILE_FLAGS = ("-O2", "-fno-tree-vectorize", "-fno-tree-slp-vectorize",
                 "-fno-tree-loop-distribute-patterns", "-mno-red-zone",
                 "-fno-reorder-blocks-and-partition", "-fcf-protection=none",
                 # keep the candidate a separate, unmerged function; small helpers marked
                 # inline (std::vector::size and so on) are still inlined
                 "-fno-inline-small-functions", "-fno-inline-functions",
                 "-fno-inline-functions-called-once", "-fno-partial-inlining",
                 "-fno-ipa-icf", "-fno-ipa-cp", "-fno-ipa-sra", "-fno-ipa-pure-const",
                 # GCC copies ordinary structs with 256-bit moves unless told not to
                 "-mmove-max=128", "-mstore-max=128")

_LABEL = re.compile(r"^([.\w$]+):")
_BRANCH = re.compile(r"^\s+(j\w+|ret|call)\s*\*?([.\w$]*)")
_INSTRUCTION = re.compile(r"^\s+([a-z]\w*)\b(.*)")


def _functions(lines):
    """{symbol: (first line, last line)}"""
    found, name, start = {}, None, 0
    for i, line in enumerate(lines):
        label = _LABEL.match(line)
        if label and not label[1].startswith("."):
            name, start = label[1], i
        elif line.strip() == ".cfi_endproc" and name:
            found[name] = (start, i)
            name = None
    return found


def _reachable(lines, functions, entry):
    seen, todo = set(), [entry]
    while todo:
        name = todo.pop()
        if name in seen or name not in functions:
            continue
        seen.add(name)
        start, end = functions[name]
        for line in lines[start:end]:
            branch = _BRANCH.match(line)
            if branch:
                todo.append(branch[2].split("@")[0])
    return seen


def find_entry(assembly: str, function: str):
    """Mangled symbol of a global (or static) C++ function called `function`."""
    found = re.search(rf"^(_ZL?{len(function)}{re.escape(function)}\w*):", assembly, re.M)
    return found[1] if found else None


def instrument(assembly: str, function: str):
    """Return assembly with counters added, or None if the function is missing."""
    entry = find_entry(assembly, function)
    if entry is None:
        return None
    lines = assembly.split("\n")
    functions = _functions(lines)
    out, last = [], 0
    for start, end in sorted(functions[f] for f in _reachable(lines, functions, entry)):
        out += lines[last:start] + _instrument_function(lines[start:end])
        last = end
    return "\n".join(out + lines[last:])


def _instrument_function(lines):
    out, block, in_text = [], [], True

    def flush():
        nonlocal block
        code = [m for m in map(_INSTRUCTION.match, block) if m]
        # A string instruction such as `rep stosb` is not vector work.
        vector = sum("%ymm" in m[2] and m[1] != "vzeroupper" for m in code)
        if code:
            out.extend(["\tpushfq", f"\taddq\t${vector}, vh_vector(%rip)",
                        f"\taddq\t${len(code)}, vh_total(%rip)", "\tpopfq"])
        out.extend(block)
        block = []

    for line in lines:
        text = line.strip()
        if text.startswith((".section", ".text", ".data")):
            flush()
            in_text = text.startswith(".text") or ".text" in text
            out.append(line)
        elif not in_text:
            out.append(line)
        elif _LABEL.match(line):
            flush()
            out.append(line)
        else:
            block.append(line)
            branch = _BRANCH.match(line)
            if branch and branch[1] != "call":
                flush()
    flush()
    return out
