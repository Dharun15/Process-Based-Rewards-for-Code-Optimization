"""Do rollouts use the weights being trained? Checked on the engine the trainer uses.

Teaches the model one phrase after another. After each one it asks for text through the
real `UnifiedPolicyEngine.generate_responses()`, so nothing about the vLLM call is copied
into this test. Also checks that old adapters are removed, that a rollout with outdated
weights is refused, and that the trainer/vLLM gap shows a mismatch when there is one.

    python -m scripts.engine_sync_test    # needs a GPU; stops at the first failed check
"""
import argparse
import json
from pathlib import Path

import torch

from src.engine import UnifiedPolicyEngine  # imports unsloth first, as it needs
from src.config import LOG_PROB_GAP_LIMIT, EngineConfig, LoraConfig, ModelConfig, PrintConfig

MAX_STEPS = 500
LEARNED = 0.05  # stop teaching at this loss
PROMPTS = [f"Question {i}: write a C++ function that adds {i} to every element.\nAnswer:" for i in range(8)]
PHRASES = [
    " The purple elephant paints seven quiet lighthouses before breakfast on Tuesday",
    " Nine square bananas argue politely about the weather under a wooden bridge",
    " A sleepy robot collects blue umbrellas from the garden behind the old library",
]


class Report:
    def __init__(self, path):
        self.path, self.rows = path, []

    def check(self, name, ok, **details):
        self.rows.append({"check": name, "ok": bool(ok), **details})
        print("PASS" if ok else "FAIL", name, json.dumps(details) if details else "", flush=True)
        if self.path:  # after every check, so a later crash loses nothing
            Path(self.path).write_text(json.dumps(self.rows, indent=1))
        if not ok:
            raise SystemExit(1)


def teach(engine, phrase):
    """Train with the engine's own functions until the model answers `phrase`. Returns the updates used."""
    for step in range(1, MAX_STEPS + 1):
        engine.set_train_mode()
        engine.optimizer.zero_grad()
        log_probs, mask = engine.generate_log_probs(PROMPTS, [phrase] * len(PROMPTS))
        loss = -log_probs.sum() / mask.sum()
        loss.backward()
        engine.step_training_engine()
        if loss.item() < LEARNED:
            return step
    raise SystemExit(f"Inconclusive: the phrase was not learned (loss {loss.item():.2f})")


def count_said(responses, phrase):
    texts = [r if isinstance(r, str) else r.text for r in responses]  # str before the fix
    return sum(text.strip() == phrase.strip() for text in texts)


def log_prob_gap(engine, responses):
    """The trainer's own check: score the responses, then compare with vLLM."""
    engine.set_train_mode()
    with torch.no_grad():
        log_probs, masks = engine.generate_log_probs(PROMPTS, [r.text for r in responses])
    gap = engine.compare_log_probs([
        {"prompt": p, "sampled": r, "token_log_probs_old": l.cpu(), "response_mask": m.cpu()}
        for p, r, l, m in zip(PROMPTS, responses, log_probs, masks)
    ])
    return {name: round(value, 4) for name, value in gap.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    report = Report(parser.parse_args().out)

    engine = UnifiedPolicyEngine(
        EngineConfig(model=ModelConfig(model_name="Qwen/Qwen2.5-Coder-0.5B-Instruct", max_seq_length=512),
                     lora=LoraConfig(lora_rank=16), lr=5e-4, gpu_memory_utilization=0.4), PrintConfig())
    if not torch.cuda.is_available():
        engine.device = "cpu"

    used_ids = []
    for number, phrase in enumerate(PHRASES, 1):
        updates = teach(engine, phrase)
        responses = engine.generate_responses(PROMPTS, temperature=0.0, max_new_tokens=64)
        said = count_said(responses, phrase)
        report.check(f"phrase {number}: generate_responses() uses the trained weights",
                     said == len(PROMPTS), said=f"{said}/{len(PROMPTS)}", updates=updates)
        used_ids.append(engine.adapter.lora_int_id)
        loaded = sorted(engine.model.vllm_engine.llm_engine.list_loras())
        report.check(f"phrase {number}: only the current adapter is in vLLM", loaded == used_ids[-1:],
                     current=used_ids[-1], loaded=loaded)
        gap = log_prob_gap(engine, responses)
        report.check(f"phrase {number}: trainer and vLLM agree on the log probs",
                     gap["mean"] < LOG_PROB_GAP_LIMIT and gap["compared"] > 90, **gap)
    report.check("every phrase was generated under its own adapter id", len(set(used_ids)) == len(PHRASES),
                 ids=used_ids)

    # Sampled text as in training, where the model is less sure of each token.
    gap = log_prob_gap(engine, engine.generate_responses(PROMPTS, temperature=0.8, max_new_tokens=128))
    report.check("log probs also agree on sampled text", gap["mean"] < LOG_PROB_GAP_LIMIT, **gap)

    # The original model, only when asked for.
    original = engine.generate_responses(PROMPTS, use_base_model=True, temperature=0.8, max_new_tokens=128)
    said = count_said(original, PHRASES[-1])
    report.check("use_base_model=True gives the original model", said == 0, said=f"{said}/{len(PROMPTS)}")
    gap = log_prob_gap(engine, original)
    report.check("the gap shows when vLLM used other weights than the trainer",
                 gap["mean"] > LOG_PROB_GAP_LIMIT, **gap)

    # An update that did not go through the engine must not lead to a rollout with old weights.
    engine.optimizer.step()
    try:
        engine.generate_responses(PROMPTS, temperature=0.0, max_new_tokens=1)
        refused = False
    except RuntimeError as error:
        refused = "publish_adapter" in str(error)
    report.check("a rollout with outdated weights is refused", refused)
    engine.publish_adapter()
    engine.generate_responses(PROMPTS, temperature=0.0, max_new_tokens=1)
    report.check("it works again after publish_adapter()", True, id=engine.adapter.lora_int_id)
    print("all engine checks passed", flush=True)


if __name__ == "__main__":
    main()
