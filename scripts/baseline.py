"""How often does the untrained model solve a TSVC kernel on its first try?

    python -m scripts.baseline generate --out results/baseline_1.5b    # needs a GPU
    python -m scripts.baseline score --out results/baseline_1.5b       # needs Linux and g++, no GPU

`generate` saves the settings, the prompts and every raw answer. `score` only reads them, so
answers can be scored again later. SimdBench is not touched: it is for the final test.

settings.json   model, precision as really loaded, sampling, versions, hash of the code
prompts.json    the exact prompt of every kernel
answers.jsonl   one raw answer per line, as the model wrote it
scored.jsonl    the verdict on each answer
summary.json    the numbers, for training and validation kernels apart
"""
import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.splits import SPLIT, kernel_name, use_for_training, use_for_validation

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/simd-all-fixed-avx.jsonl"
KNOWN_GOOD = ROOT / "src/tests/known_good"

# The same as in main.py.
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MAX_SEQ_LENGTH = 4096
SAMPLING = {"temperature": 0.8, "max_new_tokens": 512}


def load_tasks() -> dict:
    tasks = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    return {kernel_name(t): t for t in tasks if use_for_training(t) or use_for_validation(t)}


def read_lines(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")


# --- generate ---

def code_hash() -> str:
    """Changes whenever a source file that could affect the result changes."""
    digest = hashlib.sha256()
    for path in sorted([*(ROOT / "src").glob("*.*"), *(ROOT / "src/verification").glob("*.py"), DATA]):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def describe(engine, samples: int) -> dict:
    """What was really loaded, not what was asked for: Unsloth can swap in a 4-bit model."""
    import torch
    import transformers
    import unsloth
    import vllm
    loaded = engine.model.vllm_engine.llm_engine.model_config
    return {
        "model_requested": MODEL,
        "model_loaded": str(loaded.model),
        "precision": {"dtype": str(loaded.dtype), "quantization": str(loaded.quantization)},
        "max_seq_length": MAX_SEQ_LENGTH,
        "adapter": None,
        "samples_per_kernel": samples,
        "sampling": SAMPLING,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "versions": {m.__name__: m.__version__ for m in (torch, transformers, unsloth, vllm)},
        "code_sha256": code_hash(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def generate(out: Path, samples: int) -> None:
    from src.engine import UnifiedPolicyEngine  # imports unsloth first, as it needs
    from src.config import EngineConfig, LoraConfig, ModelConfig, PrintConfig
    from src.train_util import construct_user_prompt, get_system_prompt

    answers = out / "answers.jsonl"
    if answers.exists():
        raise SystemExit(f"{answers} exists. Choose another --out, so no answers are lost.")
    out.mkdir(parents=True, exist_ok=True)

    engine = UnifiedPolicyEngine(
        EngineConfig(model=ModelConfig(model_name=MODEL, max_seq_length=MAX_SEQ_LENGTH), lora=LoraConfig()),
        PrintConfig())
    settings = describe(engine, samples)
    write_json(out / "settings.json", settings)
    print("loaded", settings["model_loaded"], settings["precision"], flush=True)

    prompts = {
        name: engine.tokenizer.apply_chat_template(
            [{"role": "system", "content": get_system_prompt()},
             {"role": "user", "content": construct_user_prompt({"task": task, "turns": []}, 0, False)}],
            tokenize=False, add_generation_prompt=True)
        for name, task in load_tasks().items()
    }
    write_json(out / "prompts.json", prompts)

    for sample in range(samples):  # saved after every round, so a crash loses one round at most
        responses = engine.generate_responses(list(prompts.values()), use_base_model=True, **SAMPLING)
        with open(answers, "a", encoding="utf-8") as f:
            for name, r in zip(prompts, responses, strict=True):
                f.write(json.dumps({"kernel": name, "sample": sample, "text": r.text, "tokens": len(r.token_ids),
                                    "finished": r.finished, "cut_off": r.cut_off}) + "\n")
        print(f"round {sample + 1} of {samples} saved", flush=True)


# --- score ---

def check_verifier(tasks: dict) -> None:
    """A missing compiler or CPU feature would look like a bad model. Rule that out first."""
    from src.verifier import verify_batch
    good = [(tasks[name], path.read_text()) for path in sorted(KNOWN_GOOD.glob("tsvc_*.cpp"))
            if (name := kernel_name({"task_id": path.stem})) in tasks]
    wrong = [task["task_id"] for (task, _), r in zip(good, verify_batch(good)) if not r["passed"]]
    if wrong or not good:
        raise SystemExit(f"The verifier does not work on this machine. Rejected correct solutions: {wrong}")
    print(f"verifier accepts {len(good)} of {len(good)} known-good solutions", flush=True)


def judge(rows: list, tasks: dict) -> list:
    """Parse and verify the answers the same way the trainer does."""
    from src.train_util import parse_response
    from src.verifier import verify_batch
    verdicts = [parse_response(r["text"], tasks[r["kernel"]]["entrypoint_simd"]) for r in rows]
    valid = [i for i, v in enumerate(verdicts) if v["correct_format"] and v["parse_solution"]]
    checked = verify_batch((tasks[rows[i]["kernel"]], verdicts[i]["simd_solution"]) for i in valid)
    for i, verdict in zip(valid, checked):
        verdicts[i] = verdict
    return [{"kernel": r["kernel"], "sample": r["sample"], "cut_off": r["cut_off"], "outcome": v["outcome"],
             "correct_format": bool(v["correct_format"]), "correct": bool(v.get("correct")),
             "passed": bool(v.get("passed")), "vector_share": v.get("vector_share"), "feedback": v.get("feedback")}
            for r, v in zip(rows, verdicts)]


def summarize(scored: list, names: list) -> dict:
    by_kernel = defaultdict(list)
    for row in scored:
        if row["kernel"] in names:
            by_kernel[row["kernel"]].append(row)
    rows = [row for group in by_kernel.values() for row in group]

    def percent(key):
        return round(100 * sum(row[key] for row in rows) / len(rows), 1)

    # Answers to related kernels are not independent, so whole families are redrawn.
    families = [[row["passed"] for name in family for row in by_kernel.get(name, [])] for family in SPLIT["families"]]
    families = [family for family in families if family]
    rng, means = random.Random(0), []
    for _ in range(2000):
        drawn = [passed for family in rng.choices(families, k=len(families)) for passed in family]
        means.append(100 * sum(drawn) / len(drawn))
    means.sort()

    passes = {name: sum(row["passed"] for row in group) for name, group in by_kernel.items()}
    return {
        "kernels": len(by_kernel),
        "answers": len(rows),
        "passed_percent": percent("passed"),
        "passed_95_range": [round(means[50], 1), round(means[1949], 1)],
        "correct_percent": percent("correct"),
        "correct_format_percent": percent("correct_format"),
        "cut_off_percent": percent("cut_off"),
        "kernels_solved": sum(count > 0 for count in passes.values()),
        "kernels_with_right_and_wrong": sum(0 < passes[name] < len(by_kernel[name]) for name in passes),
        "outcomes": dict(Counter(row["outcome"] for row in rows).most_common()),
        "passes_per_kernel": passes,
    }


def score(out: Path) -> None:
    tasks, rows = load_tasks(), read_lines(out / "answers.jsonl")
    check_verifier(tasks)
    scored = []
    for start in range(0, len(rows), 100):
        scored += judge(rows[start:start + 100], tasks)
        print(f"scored {len(scored)} of {len(rows)}", flush=True)
    (out / "scored.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scored), encoding="utf-8")

    summary = {side: summarize(scored, SPLIT[side]) for side in ("validation", "train")}
    write_json(out / "summary.json", summary)
    for side, numbers in summary.items():
        print(f"\n{side}")
        for key, value in numbers.items():
            if key != "passes_per_kernel":
                print(f"  {key}: {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["generate", "score"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    if args.step == "generate":
        generate(args.out, args.samples)
    else:
        score(args.out)


if __name__ == "__main__":
    main()
