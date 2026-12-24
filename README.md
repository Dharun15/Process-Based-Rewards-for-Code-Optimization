# Process-Based-Rewards-for-Code-Optimization
*Course project for Intro to Deep Learning Fall 2025*
## Contributors
- myhollma@andrew.cmu.edu
- johnzhan@andrew.cmu.edu
- diacl@andrew.cmu.edu
- dharunmn@andrew.cmu.edu

## Branches
- Benchmark branch contains extraction and processing of SIMDBench
- Verification contains verifier classes (WIP)


## Verifier
A candidate earns reward 1 only if all three hold, otherwise 0:

1. it compiles;
2. it matches the scalar code on the dataset's test and, for TSVC, on many valid lengths and random values (`src/verification/specs.py`, `harness.py`);
3. at least 2% of the instructions it executes are 256-bit AVX (`src/verification/coverage.py`).

Speed is measured separately (`src/speedup.py`) and never changes the reward.
Generated programs run with time, memory and file limits (`src/verification/sandbox.py`).
This is not a full security boundary, so run it in a disposable container.

Needs Linux, an AVX2 + FMA processor and GCC 12 or newer. No GPU.

```
apt install g++ libbenchmark-dev
pip install pytest
python -m pytest src/tests/test_verifier.py     # about a minute
python -m scripts.verify_regression             # all 287 tasks, about 7 minutes on 4 cores
```

Latest outputs are in `results/verifier/`.

**Training and evaluation tasks.** RL trains on 147 TSVC kernels. Four are left out for now, see
`docs/rl_training_exclusions.md`. All 136 SimdBench tasks are kept for evaluation.

**AVX coverage log.** Set `PrintConfig.coverage_log_path` to write the AVX share of every attempt.
The metrics file also holds the average share and how many passed solutions are below 5%.

**LoRA sync test.** See `docs/lora_sync_test.md`.

**Adapter handling in the engine.** See `docs/engine_sync.md`.

If Google Benchmark is not installed system-wide, set `BENCHMARK_INCLUDE` and `BENCHMARK_LIB`.

## Related links
- [Baseline model outputs (Qwen2.5-Coder) pass@5](https://drive.google.com/file/d/1YyZxkFOjTxAkBqx40YXieJg3_A0r2-uk/view?usp=sharing)
- [Performance evaluation on baseline results](https://drive.google.com/file/d/1Y2f3s-xPwwVvYIdIHa3tsIbwCQU0KkfU/view?usp=sharing)
