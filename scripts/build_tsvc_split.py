"""Split the 147 RL kernels into training and validation, and save data/splits/tsvc.json.

    python -m scripts.build_tsvc_split

1. Kernels whose loops are at least 90% alike form a family. Every variable counts as the
   same token, so renaming does not hide a copy. Kernels that are 90% alike with their real
   names are linked too, and so are SIMPLE_LOOPS and the pairs in SAME_WORK, which compute
   the same thing in another style.
2. A family is never divided. The largest one, the simple loops, goes to training.
3. The 30 validation kernels are drawn at random from the rest, with every loop type in
   proportion to its size there.
"""
import json
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

from src.verification.exclusions import use_for_rl

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/simd-all-fixed-avx.jsonl"
OUT = ROOT / "data/splits/tsvc.json"
VALIDATION_SIZE = 30
ALIKE = 0.9

SAME_WORK = [
    ("s254", "s291"),      # average of two neighbours
    ("s255", "s292"),      # average of three neighbours
    ("s352", "vdotr"),     # dot product, unrolled by hand
    ("s31111", "vsumr"),   # sum, unrolled by hand
    ("s351", "vpvts"),     # a += scalar * b, unrolled by hand
    ("s353", "s4112"),     # the same with an index array
    ("s1112", "s000"),     # a = b + 1, counted backwards
    ("s4121", "vpvtv"),    # a += b * c, through a helper function
]

# Dharun's decision: the simple-loop family from the first grouping stays in training as a whole.
SIMPLE_LOOPS = ("s000 s112 s1112 s113 s1113 s115 s1115 s171 s293 s311 s3112 s3113 s351 s1351 s353 s431 s491 "
                "s4112 s4113 s4115 s4117 va vag vas vpv vtv vpvtv vpvts vpvpv vtvtv vsumr").split()

# What makes each loop hard to vectorize. Labelled by hand.
LOOP_TYPES = {
    "elementwise": "s000 s112 s1112 s113 s1113 s121 s131 s151 s162 s173 s174 s293 s1351 s351 s421 s1421 s422 "
                   "s423 s424 s431 s451 s452 s453 s4121 va vpv vtv vpvtv vpvts vpvpv vtvtv vbor",
    "several statements": "s116 s152 s211 s212 s1213 s241 s243 s244 s1244 s2244 s251 s1251 s2251 s3251 s252 "
                          "s254 s255 s261 s281 s1281 s291 s292 s471",
    "running result": "s221 s1221 s222 s242 s323 s3112",
    "matrix": "s114 s115 s1115 s118 s119 s1119 s125 s126 s132 s141 s176 s231 s1232 s233 s2233 s235 s256 s257 "
              "s275 s2275 s2101 s2102",
    "if/else": "s124 s161 s1161 s253 s258 s271 s272 s273 s274 s276 s277 s278 s279 s1279 s2710 s2711 s2712 "
               "s441 s442 s443 vif",
    "reduction": "s311 s31111 s312 s313 s314 s316 s317 s319 s352 s3111 s3113 s4115 s4116 vsumr vdotr",
    "search or early exit": "s315 s318 s3110 s13110 s331 s332 s481 s482",
    "packing": "s123 s341 s342 s343",
    "stride or index array": "s111 s1111 s122 s127 s128 s171 s172 s175 s353 s491 s4112 s4113 s4114 s4117 vag vas",
}

KEYWORDS = set("for if else while do switch case return break continue goto int float double long unsigned "
               "const void size_t abs sin cos".split())


def tokens(code: str, keep_names: bool) -> list[str]:
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", code, flags=re.S)
    found = re.findall(r"\w+|[^\w\s]", code[code.index("{"):])
    if keep_names:
        return found
    return ["v" if re.match(r"[A-Za-z_]", t) and t not in KEYWORDS else t for t in found]


def alike(a: list[str], b: list[str]) -> bool:
    for x, y in ((a, b), (b, a)):  # the ratio depends on the order
        match = SequenceMatcher(None, x, y, False)
        if match.real_quick_ratio() >= ALIKE and match.quick_ratio() >= ALIKE and match.ratio() >= ALIKE:
            return True
    return False


def load_kernels() -> dict[str, str]:
    """Name -> scalar code, for example "s000"."""
    tasks = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    return {t["task_id"][len("tsvc_"):-len("_AVX")]: t["solution_scalar"] for t in tasks if use_for_rl(t)}


def build_families(kernels: dict[str, str]) -> list[list[str]]:
    links = SAME_WORK + [(SIMPLE_LOOPS[0], name) for name in SIMPLE_LOOPS[1:]]
    for keep_names in (True, False):
        parts = {name: tokens(code, keep_names) for name, code in kernels.items()}
        links += [(a, b) for a, b in combinations(kernels, 2) if alike(parts[a], parts[b])]

    family = {name: {name} for name in kernels}
    for a, b in links:
        if family[a] is not family[b]:
            family[a] |= family[b]
            for name in family[b]:
                family[name] = family[a]
    unique = {id(members): sorted(members) for members in family.values()}
    return sorted(unique.values(), key=lambda members: (-len(members), members))


def quotas(names: list[str], type_of: dict[str, str]) -> Counter:
    """How many validation kernels each loop type gets, in proportion, at least one."""
    counts = Counter(type_of[name] for name in names)
    exact = {kind: VALIDATION_SIZE * count / len(names) for kind, count in counts.items()}
    result = Counter({kind: max(1, int(share)) for kind, share in exact.items()})
    by_remainder = sorted(exact, key=lambda kind: (int(exact[kind]) - exact[kind], kind))
    for kind in by_remainder[:VALIDATION_SIZE - sum(result.values())]:
        result[kind] += 1
    return result


def draw_validation(families: list[list[str]], type_of: dict[str, str]) -> tuple[list[str], int]:
    """Whole families in random order while they fit. The first seed that fills every quota wins."""
    wanted = quotas([name for members in families for name in members], type_of)
    assert sum(wanted.values()) == VALIDATION_SIZE
    for seed in range(1000):
        left, chosen = wanted.copy(), []
        for members in random.Random(seed).sample(families, len(families)):
            need = Counter(type_of[name] for name in members)
            if all(left[kind] >= count for kind, count in need.items()):
                left -= need
                chosen += members
        if len(chosen) == VALIDATION_SIZE:
            return chosen, seed
    raise RuntimeError("No seed fills every quota")


def build_split() -> dict:
    kernels = load_kernels()
    type_of = {name: kind for kind, names in LOOP_TYPES.items() for name in names.split()}
    assert type_of.keys() == kernels.keys(), type_of.keys() ^ kernels.keys()
    assert sum(len(names.split()) for names in LOOP_TYPES.values()) == len(kernels), "a kernel has two types"

    families = build_families(kernels)
    validation, seed = draw_validation(families[1:], type_of)  # [0] is the largest
    order = list(kernels)
    return {
        "seed": seed,
        "train": [name for name in order if name not in validation],
        "validation": [name for name in order if name in validation],
        "families": families,
        "loop_types": {kind: names.split() for kind, names in LOOP_TYPES.items()},
    }


if __name__ == "__main__":
    split = build_split()
    OUT.parent.mkdir(exist_ok=True)
    lines = ",\n".join(f" {json.dumps(key)}: {json.dumps(value)}" for key, value in split.items())
    OUT.write_bytes(f"{{\n{lines}\n}}\n".encode())
    for kind, names in split["loop_types"].items():
        chosen = [name for name in names if name in split["validation"]]
        print(f"{kind}: {len(names)} kernels, {len(chosen)} in validation: {' '.join(chosen)}")
    print(f"{len(split['families'])} families, the largest has {len(split['families'][0])} | "
          f"{len(split['train'])} train, {len(split['validation'])} validation")
