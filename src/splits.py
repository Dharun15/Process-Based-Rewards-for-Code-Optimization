"""Which TSVC kernels are for training and which for validation. Made by scripts/build_tsvc_split.py."""
import json
from pathlib import Path

SPLIT = json.loads((Path(__file__).resolve().parent.parent / "data/splits/tsvc.json").read_text())


def kernel_name(task: dict) -> str:
    """"tsvc_s000_AVX" -> "s000"."""
    return task["task_id"].removeprefix("tsvc_").removesuffix("_AVX")


def use_for_training(task: dict) -> bool:
    return task["dataset"] == "tsvc" and kernel_name(task) in SPLIT["train"]


def use_for_validation(task: dict) -> bool:
    return task["dataset"] == "tsvc" and kernel_name(task) in SPLIT["validation"]
