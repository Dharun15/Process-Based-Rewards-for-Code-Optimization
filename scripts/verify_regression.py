"""Run the verifier on wrong and right answers for every task and report the exceptions.

    python -m scripts.verify_regression                      # everything, a few minutes
    python -m scripts.verify_regression --kind empty         # one kind of answer
    python -m scripts.verify_regression --out results.json   # keep the details

No GPU or model is needed.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.tests.fakes import FAKES
from src.tests.wrong_reductions import wrong_reductions
from src.verifier import verify_batch

KINDS = [*FAKES, "wrong reductions", "known good"]
ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data/processed/simd-all-fixed-avx.jsonl"
KNOWN_GOOD = ROOT / "src/tests/known_good"


def load_tasks() -> dict:
    with open(DATASET) as lines:
        return {task["task_id"]: task for task in map(json.loads, lines)}


def known_good(tasks) -> list:
    return [(tasks[path.stem], path.read_text()) for path in sorted(KNOWN_GOOD.glob("*.cpp"))]


def cases(kind: str, tasks: dict) -> list:
    if kind == "known good":
        return known_good(tasks)
    if kind == "wrong reductions":
        return [(tasks[task_id], code) for task_id, _, code in wrong_reductions()]
    pairs = [(task, FAKES[kind](task)) for task in tasks.values()]
    return [(task, code) for task, code in pairs if code is not None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=KINDS, action="append")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()

    tasks, details, failed = load_tasks(), {}, False
    for kind in args.kind or KINDS:
        pairs = cases(kind, tasks)
        results = verify_batch(pairs, workers=args.workers)
        expected = kind == "known good"
        wrong = [task["task_id"] for (task, _), r in zip(pairs, results) if r["passed"] != expected]
        failed |= bool(wrong)
        print(f"{kind}: {len(pairs) - len(wrong)}/{len(pairs)} judged correctly "
              f"({'accept' if expected else 'reject'})  {dict(Counter(r['outcome'] for r in results))}")
        if wrong:
            print("  EXCEPTIONS:", ", ".join(wrong))
        details[kind] = [{"task_id": task["task_id"], **r} for (task, _), r in zip(pairs, results)]
    if args.out:
        Path(args.out).write_text(json.dumps(details, indent=1))
    raise SystemExit(failed)


if __name__ == "__main__":
    main()
