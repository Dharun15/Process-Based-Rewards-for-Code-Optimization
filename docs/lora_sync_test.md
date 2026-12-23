# LoRA sync test

**Question:** does the text generator use the LoRA weights being trained?

**Status:** confirmed for vLLM's rule on a tiny model without a GPU. The run with this
project's own engine (Unsloth on a GPU) is still to do, so `src/engine.py` is unchanged.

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

## What this does and does not show

- Shown: vLLM uses the original weights unless the request names an adapter.
- Read in the code: in Unsloth 2025.11.6, `fast_generate` is directly vLLM's `generate`, and
  `engine.py` passes no adapter.
- Not shown yet: the same result with Unsloth itself, vLLM 0.10.2 and a real Qwen model.
- Not shown: that this caused the December training collapse.

## GPU run

Open `notebooks/lora_sync_test.ipynb` in Google Colab with a free T4 GPU and follow the first cell.
It uses the package versions from the December logs and Qwen2.5-Coder 0.5B. In its copy
of `engine.py`, vLLM's compilation is turned off, because vLLM 0.10.2 fails to start on a T4 with it.
There is no GPU result yet.
