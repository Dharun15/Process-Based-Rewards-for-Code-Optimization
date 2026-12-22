"""Which inputs are valid for each TSVC kernel.

The original tests use one length (32,000, a multiple of 8) and mostly constant or
smooth values. We need other lengths and values, but not every kernel accepts every
length: s116 computes `n - 5` on an unsigned type, so n = 1 would wrap around and
read out of bounds. The rules are checked by running every scalar kernel through the
same harness: its arrays sit next to unreadable pages, so an invalid case crashes.
"""
from dataclasses import dataclass, field

SIZES_1D = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 20, 23, 24, 25, 31, 32, 33,
            35, 40, 45, 47, 63, 64, 65, 71, 100)
SIZES_2D = (1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 33)

# How a float array is filled. Positive values are the default, because sums of
# mixed signs can cancel and make a correct SIMD version look wrong.
POSITIVE = "positive"        # 0.25 .. 2
MIXED = "mixed"              # the same size, random sign
ZEROS = "zeros"              # mixed, about a quarter exactly 0
SMALL = "small"              # 0.05 .. 0.2, for recurrences that would blow up
NEAR_ONE = "near_one"        # 0.9 .. 1.1, for long products
ONE_NEGATIVE = "one_negative"  # positive, sometimes with one negative (early exit)
ONE_LARGE = "one_large"      # small, sometimes with one 3.0 (early exit)


@dataclass(frozen=True)
class Spec:
    min_n: int = 1
    multiple_of: int = 1
    sizes: tuple = ()                          # replaces the default list
    values: dict = field(default_factory=dict)   # array -> fill
    extents: dict = field(default_factory=dict)  # array -> C++ length expression
    ints: dict = field(default_factory=dict)     # int argument -> C++ expressions to try
    indices: dict = field(default_factory=dict)  # int array -> (kind, C++ limit)


def _mixed(*names):
    return {name: MIXED for name in names}


SPECS = {
    # Lengths with a hard rule
    "s116": Spec(min_n=5),                      # i < n - 5
    "s132": Spec(min_n=2),                      # reads c[1] and row 1
    "s255": Spec(min_n=2),                      # reads b[n - 2]
    "s292": Spec(min_n=2),
    "s31111": Spec(sizes=(32, 33, 40)),         # always reads 32 elements
    "s351": Spec(multiple_of=5),                # unrolled by 5, no remainder loop
    "s352": Spec(multiple_of=5),
    "s353": Spec(multiple_of=5, indices={"ip": ("any", "n")}),
    # Extra integer arguments and larger arrays
    "s122": Spec(ints={"n1": ("1", "2"), "n3": ("1", "2")}),
    "s162": Spec(ints={"k": ("1", "3", "8", "0")}, extents={"a": "n + k"}),
    "s171": Spec(ints={"inc": ("1", "2", "3")}, extents={"a": "n * inc"}),
    "s172": Spec(ints={"n1": ("1", "2"), "n3": ("1", "2")}),
    "s174": Spec(ints={"M": ("(int)(n / 2)",)}),
    "s175": Spec(min_n=3, ints={"inc": ("1", "2", "3")}),
    "s318": Spec(ints={"inc": ("1", "2", "3")}, extents={"a": "n * inc"}, values=_mixed("a")),
    "s422": Spec(extents={"flat_2d_array": "n + 8"}),
    "s423": Spec(extents={"flat_2d_array": "n + 64"}),
    "s424": Spec(extents={"flat_2d_array": "n + 64"}),
    "vbor": Spec(sizes=SIZES_1D, extents={"aa_flat": "n_2d"}),
    # Index arrays. Written positions are a permutation, so the order cannot matter.
    "s442": Spec(indices={"indx": ("category", "6")}),
    "s491": Spec(indices={"ip": ("permutation", "n")}),
    "s4112": Spec(indices={"ip": ("any", "n")}),
    "s4113": Spec(indices={"ip": ("permutation", "n")}),
    "s4114": Spec(ints={"n1": ("1", "2", "3")}, indices={"ip": ("any", "n")}),
    "s4115": Spec(indices={"ip": ("any", "n")}),
    "s4116": Spec(ints={"j": ("1", "(int)n_2d"), "inc": ("1", "2")},
                  extents={"a": "n_2d + inc"}, indices={"ip": ("any", "n_2d")}),
    "vag": Spec(indices={"ip": ("any", "n")}),
    "vas": Spec(indices={"ip": ("permutation", "n")}),
    # Branches: values must take both sides
    "s123": Spec(values=_mixed("c")),
    "s124": Spec(values=_mixed("b")),
    "s161": Spec(values=_mixed("b")),
    "s1161": Spec(values=_mixed("c")),
    "s258": Spec(values=_mixed("a")),
    "s271": Spec(values=_mixed("b")),
    "s272": Spec(ints={"t_int": ("1",)}),
    "s273": Spec(values=_mixed("a", "d")),
    "s274": Spec(values=_mixed("c", "e")),
    "s275": Spec(values=_mixed("aa_flat")),
    "s277": Spec(values=_mixed("a", "b")),
    "s278": Spec(values=_mixed("a", "b")),
    "s279": Spec(values=_mixed("a", "b")),
    "s1279": Spec(values=_mixed("a", "b")),
    "s2710": Spec(ints={"x": ("1", "0")}),
    "s2711": Spec(values={"b": ZEROS}),
    "s314": Spec(values=_mixed("a")),
    "s315": Spec(values=_mixed("a")),
    "s316": Spec(values=_mixed("a")),
    "s3110": Spec(values=_mixed("aa_flat")),
    "s13110": Spec(values=_mixed("aa_flat")),
    "s3111": Spec(values=_mixed("a")),
    "s3113": Spec(values=_mixed("a")),
    "s331": Spec(values=_mixed("a")),
    "s332": Spec(values=_mixed("a"), ints={"t_int": ("0", "1", "5")}),
    "s341": Spec(values=_mixed("b")),
    "s342": Spec(values=_mixed("a")),
    "s343": Spec(values=_mixed("bb_flat")),
    "s441": Spec(values={"d": ZEROS}),
    "s443": Spec(values={"d": ZEROS}),
    "vif": Spec(values=_mixed("b")),
    "s481": Spec(values={"d": ONE_NEGATIVE}),
    "s482": Spec(values={"c": ONE_LARGE}),
    # Recurrences and products that would overflow with the default values
    "s115": Spec(values={"aa_flat": SMALL}),
    "s118": Spec(values={"bb_flat": SMALL}),
    "s222": Spec(values={"e": NEAR_ONE}),
    "s232": Spec(values={"aa_flat": SMALL, "bb_flat": SMALL}),
    "s312": Spec(values={"a": NEAR_ONE}),
    "s321": Spec(values={"b": SMALL}),
    "s322": Spec(values={"b": SMALL, "c": SMALL}),
}


def get_spec(kernel: str) -> Spec:
    return SPECS.get(kernel, Spec())


def sizes_for(spec: Spec, two_dimensional: bool) -> list:
    sizes = spec.sizes or (SIZES_2D if two_dimensional else SIZES_1D)
    return [n for n in sizes if n >= spec.min_n and n % spec.multiple_of == 0]


# The dataset's tests compare floats with a relative tolerance of 1e-5. That rejects
# correct SIMD sums and products, because adding in a different order rounds differently.
# (relative, absolute) tolerances that accept reordering:
TSVC_TOLERANCE = (1e-3, 1e-6)   # sums over 32,000 elements; our extra tests stay strict
TOLERANCES = {
    # Inputs are in -100..100 with mixed signs, so sums can cancel to almost 0.
    "SimdBench_7_AVX": (1e-5, 1e-3),
    "SimdBench_28_AVX": (1e-5, 1e-1),
}


def get_tolerance(task):
    """Tolerance for the dataset's own test, or None to keep the original."""
    return TSVC_TOLERANCE if task["dataset"] == "tsvc" else TOLERANCES.get(task["task_id"])
