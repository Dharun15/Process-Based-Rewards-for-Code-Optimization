"""Does the text generator use the LoRA weights we are training?

The idea: teach the model a phrase it would never say by itself, then ask for text.
If the generator uses the trained weights, it says the phrase. If it silently uses
the original model, it does not. Then teach a second phrase and ask again, to see
whether updates arrive too.

Each way of generating is also checked with numbers. We take the tokens it wrote and
the log probability it gave them, and compare with the training model with its adapter
on ("trained") and off ("original"). The gap close to 0 shows which weights wrote the text.

    python -m scripts.lora_sync_test --backend tiny      # no GPU: vLLM + PEFT, tiny random model
    python -m scripts.lora_sync_test --backend project   # GPU: this project's engine (Unsloth)

`tiny` tests vLLM's rule alone. Only `project` tests this project's own code.
"""
import argparse
import json
import tempfile
from pathlib import Path

import torch

MAX_STEPS = 500
LEARNED = 0.05   # stop teaching at this loss
SAME = 0.3       # a smaller average gap in log probability means "the same weights"
NEW_TOKENS = 12
ONE, TWO = 101, 102  # adapter numbers; Unsloth hands out its own from 1 upwards


class TinyBackend:
    """A tiny random Qwen2 model, trained with PEFT and served by vLLM."""

    def __init__(self, folder):
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from vllm import LLM

        torch.manual_seed(0)
        config = Qwen2Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
                             bos_token_id=0, eos_token_id=1, tie_word_embeddings=False)
        base = Qwen2ForCausalLM(config).float()
        base.lm_head.weight.data *= 10  # a random output layer is too weak to learn a phrase
        self.folder = Path(folder)
        base.save_pretrained(self.folder / "base")
        self.model = get_peft_model(base, LoraConfig(
            r=16, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                 "gate_proj", "up_proj", "down_proj"]))
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=3e-3)
        self.llm = LLM(str(self.folder / "base"), skip_tokenizer_init=True, enable_lora=True, max_lora_rank=16,
                       dtype="float32", max_model_len=128, enforce_eager=True, enable_prefix_caching=False)
        self.prompts = [torch.randint(2, 512, (10,)).tolist() for _ in range(8)]
        self.phrases = [torch.randint(2, 512, (NEW_TOKENS,)).tolist() for _ in range(2)]

    def step(self):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def save_adapter(self, name):
        path = self.folder / name
        self.model.save_pretrained(path)
        return str(path)

    def adapter_request(self, name, number, path):
        from vllm.lora.request import LoRARequest
        return LoRARequest(name, number, path)

    def generate(self, sampling, request=None):
        prompts = [{"prompt_token_ids": p} for p in self.prompts]
        return self.llm.generate(prompts, sampling, use_tqdm=False,
                                 **({"lora_request": request} if request else {}))


def accept_unsloth_adapter_path():
    """Let Unsloth 2025.11.6 load an adapter from a folder into vLLM 0.10.2.

    Unsloth calls the folder `lora_path`, this vLLM calls it `lora_dir`, so every request
    that points at a folder crashes. Only the name differs. This changes nothing about
    which weights are used.
    """
    import inspect
    from vllm.lora.models import LoRAModel

    original = LoRAModel.from_local_checkpoint
    if "lora_dir" not in inspect.signature(original).parameters:
        return

    def renamed(cls, *args, lora_path=None, **kwargs):
        if lora_path is not None:
            kwargs["lora_dir"] = lora_path
        return original(*args, **kwargs)

    # Unsloth looks at the parameter names before calling, so keep the original ones visible.
    renamed.__signature__ = inspect.signature(LoRAModel.__dict__["from_local_checkpoint"].__func__)
    LoRAModel.from_local_checkpoint = classmethod(renamed)


class ProjectBackend:
    """This project's UnifiedPolicyEngine, exactly as the trainer uses it."""

    def __init__(self, folder):
        from src.engine import UnifiedPolicyEngine  # imports unsloth first, as it needs
        from src.config import EngineConfig, LoraConfig, ModelConfig, PrintConfig

        accept_unsloth_adapter_path()
        self.folder = Path(folder)
        self.engine = UnifiedPolicyEngine(
            EngineConfig(model=ModelConfig(model_name="Qwen/Qwen2.5-Coder-0.5B-Instruct", max_seq_length=512),
                         lora=LoraConfig(lora_rank=16), lr=5e-4, gpu_memory_utilization=0.4), PrintConfig())
        self.model = self.engine.model
        encode = lambda text: self.engine.tokenizer(text, add_special_tokens=False).input_ids
        self.prompts = [encode(f"Question {i}: write a C++ function that adds {i} to every element.\nAnswer:")
                        for i in range(8)]
        self.phrases = [encode(" The purple elephant paints seven quiet lighthouses before breakfast on Tuesday"),
                        encode(" Nine square bananas argue politely about the weather under a wooden bridge")]

    def step(self):
        self.engine.step_training_engine()
        self.engine.optimizer.zero_grad()

    def save_adapter(self, name):
        path = str(self.folder / name)
        self.model.save_lora(path)
        return path

    def adapter_request(self, name, number, path):
        from vllm.lora.request import LoRARequest
        return LoRARequest(name, number, path)

    def generate(self, sampling, request=None):
        # The call in engine.generate_responses, with the adapter as the only difference.
        from unsloth import FastLanguageModel
        FastLanguageModel.for_inference(self.model)
        texts = [self.engine.tokenizer.decode(p) for p in self.prompts]
        return self.model.fast_generate(texts, sampling_params=sampling,
                                        **({"lora_request": request} if request else {}))


def token_log_probs(model, prompt, answer):
    device = next(model.parameters()).device
    ids = torch.tensor([prompt + answer], device=device)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0].float()
    picked = logits[len(prompt) - 1:-1].log_softmax(-1)
    return picked.gather(1, ids[0, len(prompt):, None])[:, 0]


def teach(backend, phrase):
    """Train the adapter until the model says `phrase` after every prompt."""
    if isinstance(backend, ProjectBackend):
        backend.engine.set_train_mode()
    backend.model.train()
    for step in range(1, MAX_STEPS + 1):
        loss = -sum(token_log_probs(backend.model, p, phrase).mean() for p in backend.prompts) / len(backend.prompts)
        loss.backward()
        backend.step()
        if loss.item() < LEARNED:
            print(f"phrase learned after {step} steps", flush=True)
            return
    raise SystemExit(f"Inconclusive: the phrase was not learned (loss {loss.item():.2f}), so there is nothing to test")


def measure(backend, phrase, request):
    """How often the phrase is said, and how far the generator is from each set of weights."""
    from vllm import SamplingParams
    outputs = backend.generate(
        SamplingParams(temperature=0.0, max_tokens=len(phrase), logprobs=0, ignore_eos=True), request)
    said, gap_trained, gap_original = 0, [], []
    backend.model.eval()
    with torch.no_grad():
        for prompt, output in zip(backend.prompts, outputs):
            assert list(output.prompt_token_ids) == list(prompt), "prompt was tokenized differently"
            answer = list(output.outputs[0].token_ids)
            said += answer == list(phrase)
            theirs = torch.tensor([step[token].logprob for step, token in zip(output.outputs[0].logprobs, answer)])
            gap_trained.append((token_log_probs(backend.model, prompt, answer).cpu() - theirs).abs().mean())
            with backend.model.disable_adapter():
                gap_original.append((token_log_probs(backend.model, prompt, answer).cpu() - theirs).abs().mean())
    trained, original = (float(torch.stack(g).mean()) for g in (gap_trained, gap_original))
    return {"said_phrase": f"{said}/{len(outputs)}", "gap_to_trained": round(trained, 4),
            "gap_to_original": round(original, 4),
            "weights_used": "trained" if trained < SAME else "original" if original < SAME else "neither"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["tiny", "project"], required=True)
    parser.add_argument("--out")
    args = parser.parse_args()

    rows = []
    with tempfile.TemporaryDirectory() as folder:
        backend = (TinyBackend if args.backend == "tiny" else ProjectBackend)(folder)

        def record(when, how, phrase, request=None):
            rows.append({"when": when, "how": how, **measure(backend, phrase, request)})
            print(json.dumps(rows[-1]), flush=True)
            if args.out:  # after every row, so a later crash loses nothing
                Path(args.out).write_text(json.dumps(rows, indent=1))

        first, second = backend.phrases
        teach(backend, first)
        path1 = backend.save_adapter("adapter1")
        record("after phrase 1", "as the project does now (no adapter passed)", first)
        record("after phrase 1", "adapter passed", first, backend.adapter_request("one", ONE, path1))

        teach(backend, second)
        path2 = backend.save_adapter("adapter2")
        record("after phrase 2", "as the project does now (no adapter passed)", second)
        record("after phrase 2", "new adapter, old number reused", second, backend.adapter_request("one", ONE, path2))
        record("after phrase 2", "new adapter, new number", second, backend.adapter_request("two", TWO, path2))
        if args.backend == "project":
            # Unsloth's own way: weights straight from memory, and a new number every time.
            record("after phrase 2", "Unsloth load_lora from memory", second,
                   backend.model.load_lora(path2, load_tensors=True))
        print("all phrase tests finished", flush=True)


if __name__ == "__main__":
    main()
