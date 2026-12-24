# Keeping vLLM in sync with training

The engine holds two copies of the model: the one being trained, and vLLM's, which writes the
rollouts. vLLM only knows the base weights. `docs/lora_sync_test.md` showed that the engine never
gave it the trained adapter, so every rollout came from the original model.

## What the engine does now

| Rule | Where | Why |
| --- | --- | --- |
| Every optimizer update gets a new adapter id | `step_training_engine()` calls `publish_adapter()` | vLLM caches adapters by id. New weights under an old id are ignored. |
| The weights are copied when they are published | `publish_adapter()` | Unsloth passes the live training tensors, and vLLM reads them only at the next generation. A copy means an id always stands for one version. |
| A rollout needs the current adapter | `_current_adapter()` | The engine counts updates inside the optimizer. If the count does not match the published adapter, it raises instead of using old weights. |
| The base model only on request | `generate_responses(..., use_base_model=True)` | Leaving the adapter out was the bug, so it cannot be the silent default. |
| Only the current adapter is kept | `publish_adapter()` calls vLLM's `remove_lora` | Frees the old one before the next is loaded. No weights are written to disk. |
| The trainer/vLLM gap is logged every step | `compare_log_probs()`, printed and in the metrics CSV | Both score the same tokens, so the numbers should agree. A gap above 0.1 prints a warning. |

## What the gap can and cannot tell

- It reuses log probs that training computes anyway, so it needs no extra model pass.
- The trainer turns the text into tokens again, which can split it differently from what vLLM sampled.
  Only tokens before the first difference are compared. `gap_compared` is the share that was.
- One update changes the model only a little, so the gap cannot reliably show an adapter that is one
  update old. The id and the update count cover that. The gap is for larger mismatches.
- In the GPU run the average gap was at most 0.0001 with the right weights and 1.054 with the wrong
  ones, so 0.1 separates them there. The 1.5B model and long outputs have not been checked.

## Tests

- `python -m pytest src/tests/test_engine_adapter.py`: the rules above with a fake vLLM, in seconds.
- `python -m scripts.engine_sync_test`: teaches the real engine three phrases, one after another, and
  asks for each through `generate_responses()` itself. Needs a GPU. `notebooks/engine_sync_test.ipynb`
  runs it on a free Colab T4.

## Results

### Without a GPU

Setup: the real engine class and real vLLM 0.17 (processor build) with a tiny random model. A
small stand-in replaces Unsloth. Output: `results/engine_sync/tiny.txt`.

| Engine | Phrase 1 | Phrase 2 | Phrase 3 | Result |
| --- | --- | --- | --- | --- |
| Before the fix | 0 of 8 | not reached | not reached | fails |
| Fix, but one id reused | 8 of 8 | 0 of 8 | not reached | fails |
| Fix | 8 of 8 | 8 of 8 | 8 of 8 | all 15 checks pass |

### On a GPU, with the real Unsloth

Colab T4, Unsloth 2025.11.6, vLLM 0.10.2, Qwen2.5-Coder 0.5B (4-bit), 2026-12-23. All 15 checks pass.
Output: `results/engine_sync/project_t4.txt`.

| Check | Result |
| --- | --- |
| Said the phrase just taught, for each of the three | 8 of 8 |
| Average gap on the taught phrases | at most 0.0001 |
| Average gap on sampled text | 0.0001 |
| Average gap when vLLM used the original weights | 1.054 |
| Rollout with outdated weights | refused |

As in the first test, the notebook's copy of `engine.py` turns vLLM's compilation off for the T4.
