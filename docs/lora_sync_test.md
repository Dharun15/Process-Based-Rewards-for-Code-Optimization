# LoRA sync test

**Question:** does the text generator use the LoRA weights being trained?

**Status:** no. With this project's engine on a GPU, generation used the original weights after
training. The control tests that pass the adapter are still to finish, so `src/engine.py` is unchanged.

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
| After phrase 2 | new adapter, old number reused | 0 of 8 | 1.09 | 8.73 | neither: it kept the first adapter |
| After phrase 2 | new adapter, new number | 8 of 8 | 0.00 | 8.79 | trained |

So passing the adapter is not enough. Each update also needs a new number, or vLLM keeps the old weights.

## First result with this project's engine

Colab T4, Unsloth 2025.11.6, vLLM 0.10.2, Qwen2.5-Coder 0.5B, 2026-12-23:

| When | How the text was generated | Said the phrase | Gap to trained | Gap to original | Weights used |
| --- | --- | --- | --- | --- | --- |
| After phrase 1 | no adapter passed, as `engine.py` does | 0 of 8 | 1.65 | 0.002 | original |

The next row, with the adapter passed, crashed. Unsloth 2025.11.6 names the adapter folder
`lora_path`, but vLLM 0.10.2 expects `lora_dir`. The test now works around this.

It matters for the fix too: with these versions, any request that points at an adapter folder
crashes, including Unsloth's `load_lora(path)`. From reading the source, `load_lora(path, load_tensors=True)`
avoids it and gives each request a new number. The test now has a row for it, not run yet.

## What this does and does not show

- Shown: vLLM uses the original weights unless the request names an adapter.
- Read in the code: in Unsloth 2025.11.6, `fast_generate` is directly vLLM's `generate`, and
  `engine.py` passes no adapter.
- Shown on a GPU: without an adapter, this project's engine also generates with the original weights.
- Not shown yet: that passing the adapter fixes it with Unsloth and vLLM 0.10.2.
- Not shown: that this caused the December training collapse.

## GPU run

Open `notebooks/lora_sync_test.ipynb` in Google Colab with a free T4 GPU and follow the first cell.
It uses the package versions from the December logs and Qwen2.5-Coder 0.5B. In its copy
of `engine.py`, vLLM's compilation is turned off, because vLLM 0.10.2 fails to start on a T4 with it.
