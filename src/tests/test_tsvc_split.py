import json

from scripts.build_tsvc_split import DATA, OUT, SIMPLE_LOOPS, build_split, load_kernels
from src.splits import use_for_training, use_for_validation

SPLIT = json.loads(OUT.read_text())


def test_every_rl_kernel_is_on_exactly_one_side():
    assert len(SPLIT["validation"]) == 30
    assert sorted(SPLIT["train"] + SPLIT["validation"]) == sorted(load_kernels())


def test_no_family_is_on_both_sides():
    validation = set(SPLIT["validation"])
    assert all(validation.isdisjoint(f) or validation.issuperset(f) for f in SPLIT["families"])


def test_the_simple_loops_are_all_in_training():
    assert len(SIMPLE_LOOPS) == 31 and set(SIMPLE_LOOPS) <= set(SPLIT["train"])


def test_every_loop_type_is_on_both_sides():
    for names in SPLIT["loop_types"].values():
        assert set(names) & set(SPLIT["validation"]) and set(names) & set(SPLIT["train"])


def test_the_saved_split_can_be_rebuilt():
    assert build_split() == SPLIT


def test_filters_pick_the_split_and_never_simdbench():
    tasks = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    training = [t for t in tasks if use_for_training(t)]
    validation = [t for t in tasks if use_for_validation(t)]
    assert (len(training), len(validation)) == (117, 30)
    assert {t["dataset"] for t in training + validation} == {"tsvc"}
