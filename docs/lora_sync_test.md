# LoRA sync test

**Question:** does the text generator use the LoRA weights being trained?

**Answer:** no. This project's engine keeps generating with the original weights after training,
because `src/engine.py` does not pass the adapter to vLLM. Passing it under a new number after each
update fixes this in the test. This page describes the engine before the fix (commit 9c2cc50).
The fix is in `docs/engine_sync.md`.

## How it works

1. Train the adapter until the model says a phrase it would never say by itself.
2. Generate text with and without passing the adapter to vLLM.
3. Teach a second phrase and generate again, to see whether updates arrive.

As a second check, compare the log probability vLLM gave each token with the training model,
adapter on ("trained") and off ("original"). A gap near 0 shows which weights wrote the text.

## Result without a GPU

vLLM 0.17.0 (processor build), PEFT 0.22.0, a tiny random Qwen2 model. Raw output: `results/lora_sync/`.

| When | How the text was generated | Said the phrase | Gap to trained | Gap to original | Weights used |
| --- | --- | --- | --- | --- | --- |
| After phrase 1 | no adapter passed, as `engine.py` does | 0 of 8 | 5.78 | 0.00 | original |
| After phrase 1 | adapter passed | 8 of 8 | 0.00 | 8.73 | trained |
| After phrase 2 | no adapter passed, as `engine.py` does | 0 of 8 | 6.68 | 0.00 | original |
| After phrase 2 | new adapter, old number reused | 0 of 8 | 1.09 | 8.73 | neither |
| After phrase 2 | new adapter, new number | 8 of 8 | 0.00 | 8.79 | trained |

So passing the adapter is not enough. Each update also needs a new number. Reusing the old one gave
neither the original nor the new weights. That fits vLLM keeping the first adapter, but the test does
not compare with the first adapter directly.

## Result with this project's engine on a GPU

Colab T4, Unsloth 2025.11.6, vLLM 0.10.2, Qwen2.5-Coder 0.5B, 2026-12-23. The phrases were learned
after 7 and 6 steps. The result lines are copied from the run into `results/lora_sync/project_t4.txt`.

| When | How the text was generated | Said the phrase | Gap to trained | Gap to original | Weights used |
| --- | --- | --- | --- | --- | --- |
| After phrase 1 | no adapter passed, as `engine.py` does | 0 of 8 | 1.65 | 0.002 | original |
| After phrase 1 | adapter passed | 8 of 8 | 0.00 | 6.981 | trained |
| After phrase 2 | no adapter passed, as `engine.py` does | 0 of 8 | 4.61 | 0.001 | original |
| After phrase 2 | new adapter, old number reused | 0 of 8 | 0.64 | 7.213 | neither |
| After phrase 2 | new adapter, new number | 8 of 8 | 0.00 | 7.849 | trained |

Two workarounds were needed, both only in the test: vLLM's compilation was turned off for the T4, and
the adapter folder argument was renamed, because Unsloth 2025.11.6 calls it `lora_path` and vLLM 0.10.2
calls it `lora_dir`.

The second one matters for a fix in `engine.py`. With these versions, any request that points at an
adapter folder crashes, including Unsloth's `load_lora(path)`. From reading the source,
`load_lora(path, load_tensors=True)` avoids it and gives each request a new number. The test has a row
for it that has not been run yet.

## What this does and does not show

- Shown: without an adapter in the request, the generator uses the original weights, also in this project's engine.
- Shown: passing the adapter under a new number after each update makes it use the trained weights.
- Not shown: that this caused the December training collapse.

## GPU run

Open `notebooks/lora_sync_test.ipynb` in Google Colab with a free T4 GPU and follow the first cell.
It uses the package versions from the December logs and Qwen2.5-Coder 0.5B. In its copy
of `engine.py`, vLLM's compilation is turned off, because vLLM 0.10.2 fails to start on a T4 with it.
