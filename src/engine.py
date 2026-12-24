# src/engine.py
# Wraps model into policy
# TODO: install unsloth vllm
# os.environ["UNSLOTH_VLLM_STANDBY"] = "1" # unsloth optimization
import unsloth
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from vllm import SamplingParams
from unsloth import FastLanguageModel
from src.config import EngineConfig, PrintConfig


@dataclass
class SampledResponse:
    """One response as vLLM sampled it."""
    text: str
    token_ids: list[int]
    log_probs: list[float]  # what vLLM gave each sampled token, before temperature
    finished: bool          # the model wrote the end token itself
    cut_off: bool           # stopped by the token limit


class UnifiedPolicyEngine:
    def __init__(
        self,
        config: EngineConfig,
        print_config: PrintConfig
    ):
        self.config = config
        self.print_config = print_config
        self.device = "cuda"
        self.learning_rate = self.config.lr
        self.max_seq_length = config.model.max_seq_length
        self.debug = config.debug

        # load model
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.model.model_name,
            max_seq_length=self.max_seq_length,
            load_in_16bit=True,
            dtype=config.model.dtype, # load and use in fp16
            gpu_memory_utilization = config.gpu_memory_utilization, # 0.95, 0.6
            # enable_sleep_mode=config.vllm_sleep,
            max_lora_rank=config.lora.lora_rank, # vLLM refuses adapters above this
            fast_inference=True
        )

        # if self.debug:
        #     print(f"[DEBUG] EOS token: {self.tokenizer.eos_token}")
        #     print(f"[DEBUG] PAD token: {self.tokenizer.pad_token}")
        #     print(f"[DEBUG] Special tokens: {self.tokenizer.special_tokens_map}")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # LoRA adapter
        # https://thinkingmachines.ai/blog/lora/
        # https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
        """
        - RL requires low capacity
        - Target all layers
        - 10x learning rate of full ft
        """
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=config.lora.lora_rank,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"], # target all layers
            lora_alpha=config.lora.lora_rank,
            lora_dropout=config.lora.lora_dropout,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=config.lora.random_state,
        )

        # 3. optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.config.weight_decay
        )

        # ensure pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 4. adapter for vLLM
        # vLLM has its own copy of the base weights and never sees the adapter we train,
        # so every update has to be handed over. The hook counts updates in the optimizer
        # itself, so an update that was not handed over is noticed wherever it came from.
        self.updates = 0
        self.optimizer.register_step_post_hook(self._count_update)
        self.adapter = None          # the LoRARequest rollouts use
        self.adapter_updates = None  # number of updates it contains
        self._adapter_folder = tempfile.TemporaryDirectory()  # holds one small config file
        self.publish_adapter()

    def _count_update(self, *_):
        self.updates += 1

    def publish_adapter(self):
        """
        Hands the current LoRA weights to vLLM under a new id and drops the previous ones.

        vLLM caches adapters by id, so new weights under an old id would be ignored.
        """
        previous, self.adapter = self.adapter, None
        if previous is not None:
            vllm = self.model.vllm_engine.llm_engine
            if previous.lora_int_id in vllm.list_loras():
                vllm.remove_lora(previous.lora_int_id)

        # Unsloth counts the id up on every call. load_tensors=True takes the weights from
        # memory; loading them from a folder crashes with Unsloth 2025.11.6 and vLLM 0.10.2.
        adapter = self.model.load_lora(
            str(Path(self._adapter_folder.name) / "adapter"), load_tensors=True
        )
        # These tensors are the ones being trained and vLLM reads them only at the next
        # generation. Copy them, so that this id always means the weights as they are now.
        adapter.lora_tensors = {
            name: tensor.detach().to("cpu", copy=True)
            for name, tensor in adapter.lora_tensors.items()
        }
        self.adapter = adapter
        self.adapter_updates = self.updates

    def _current_adapter(self):
        if self.adapter is None or self.adapter_updates != self.updates:
            raise RuntimeError(
                f"vLLM has the adapter from update {self.adapter_updates}, the model is at update "
                f"{self.updates}. Update through step_training_engine() or call publish_adapter()."
            )
        return self.adapter

    def generate_responses(
        self, prompts: list[str], use_base_model: bool = False, **kwargs
    ) -> list[SampledResponse]:
        """
        Switches to Inference Mode and generates responses for a batch of prompts.

        Uses the current adapter and raises if vLLM does not have it. Only
        use_base_model=True generates without it, to evaluate the original model.
        """
        adapter = None if use_base_model else self._current_adapter()

        # 1. Switch to optimized inference kernels (FlashAttn 2, no gradient tracking)
        FastLanguageModel.for_inference(self.model)
        self.model.eval()
        # Inference requires left padding
        self.tokenizer.padding_side = "left"
        torch.cuda.empty_cache() # clear cache

        sampling_params = SamplingParams(
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_new_tokens", 512),
            logprobs=0, # only the sampled token's
        )

        # prepare batch
        # inputs = self.tokenizer(
        #     prompts,
        #     return_tensors="pt",
        #     padding=True,
        #     truncation=True,
        #     max_length=self.max_seq_length
        # ).to(self.device)

        # generate responses
        # with torch.no_grad():
        with torch.inference_mode():
            # outputs = self.model.generate(
            #     **inputs,
            #     max_new_tokens=kwargs.get("max_new_tokens", 512),
            #     do_sample=kwargs.get("do_sample", True),
            #     temperature=kwargs.get("temperature", 0.7),
            #     use_cache=True,
            #     pad_token_id=self.tokenizer.pad_token_id,
            #     eos_token_id=self.tokenizer.eos_token_id,
            # )
            outputs = self.model.fast_generate(
                prompts,
                sampling_params=sampling_params,
                lora_request=adapter
            )
        if adapter is not None and adapter.lora_int_id not in self.model.vllm_engine.llm_engine.list_loras():
            raise RuntimeError(f"vLLM did not load adapter {adapter.lora_int_id}")

        # old
        # input_tensor_width = inputs.input_ids.shape[1]
        # completions = []
        # for i, output_ids in enumerate(outputs):
        #     # Slice using the full width
        #     generated_ids = output_ids[input_tensor_width:]

        #     completion = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        #     completions.append(completion)

        # new
        completions = []
        for request_output in outputs:
            output = request_output.outputs[0]
            token_ids = list(output.token_ids)
            completions.append(SampledResponse(
                text=output.text,
                token_ids=token_ids,
                log_probs=[step[token].logprob for step, token in zip(output.logprobs, token_ids)],
                finished=token_ids[-1:] == [self.tokenizer.eos_token_id],
                cut_off=output.finish_reason == "length",
            ))


        # 🔍 DEBUG LOGGING HERE
        if self.print_config.prompts_and_completions:
            print("\n[UnifiedPolicyEngine.generate] Debug samples:")
            for i, (p, full, c) in enumerate(zip(prompts, outputs, completions)):
                print(f"\n--- Sample {i} ---")
                print("PROMPT:\n", p)
                print("\nFULL MODEL OUTPUT:\n", full)
                print("\nCOMPLETION (after stripping prompt):\n", c.text, "...")

        torch.cuda.empty_cache()
        return completions

    def generate_log_probs(
        self, prompts: list[str], responses: list[str], micro_batch_size: int = 8,
        finished: list[bool] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes log probabilities for the 'responses' given the 'prompts'.
        Used for both:
        1. Calculating 'old_log_probs' (no_grad) during Rollout.
        2. Calculating 'new_log_probs' (grad) during Update.

        Only finished responses get an end token. The model never wrote one in a response that
        was cut off, so it must not be trained on it. Without `finished`, all count as finished.

        Returns:
            log_probs: (B, T) - Log probs of the response tokens
            masks: (B, T) - 1.0 for response tokens, 0.0 for padding/prompt
        """
        # Setup
        self.tokenizer.padding_side = "right" # training/forward pass requires RIGHT padding
        if finished is None:
            finished = [True] * len(responses)
        responses = [
            r + self.tokenizer.eos_token if done else r
            for r, done in zip(responses, finished, strict=True)
        ]
        full_texts = [p + r for p, r in zip(prompts, responses)] # construct full texts

        # Tokenize everything
        inputs = self.tokenizer(
            full_texts,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
        ).to(self.device)
        input_ids = inputs.input_ids
        attention_mask = inputs.attention_mask
        # Determine where the prompt ends and response begins
        prompt_inputs = self.tokenizer(
            prompts,
            add_special_tokens=False,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_seq_length
        )
        prompt_lens = prompt_inputs.attention_mask.sum(dim=1).to(self.device) # calculate prompt lengths

        all_log_probs = []
        all_masks = []
        num_samples = input_ids.size(0)
        for i in range(0, num_samples, micro_batch_size):
            # Define slice
            end = min(i + micro_batch_size, num_samples)
            batch_slice = slice(i, end)

            curr_input_ids = input_ids[batch_slice]
            curr_attn_mask = attention_mask[batch_slice]
            curr_prompt_lens = prompt_lens[batch_slice]

            outputs = self.model(
                input_ids=curr_input_ids,
                attention_mask=curr_attn_mask,
                use_cache=False
            )
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = curr_input_ids[..., 1:].contiguous()

            # loss
            loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
            log_probs = -loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

            log_probs = log_probs.view(shift_labels.shape) # Reshape back to [MicroBatch, SeqLen]

            # immediate cleanup
            del logits, shift_logits, outputs
            torch.cuda.empty_cache()

            # masking logic
            mask = torch.zeros_like(log_probs)
            for j, p_len in enumerate(curr_prompt_lens):
                start_idx = max(p_len - 1, 0)
                mask[j, start_idx:] = 1.0
            padding_mask = curr_attn_mask[:, 1:]
            final_mask = mask * padding_mask
            log_probs = log_probs * final_mask
            all_log_probs.append(log_probs)
            all_masks.append(final_mask)

        # re-assembly
        token_log_probs = torch.cat(all_log_probs, dim=0)
        final_mask = torch.cat(all_masks, dim=0)

        if self.print_config.log_probs:
            with torch.no_grad():
                mask_counts = final_mask.sum(dim=1)
                print("\n[get_batch_log_probs] batch size:", final_mask.size(0))
                print("[get_batch_log_probs] seq len:", final_mask.size(1))
                print("[get_batch_log_probs] nonzero mask per sample:", mask_counts.tolist())
                print("[get_batch_log_probs] total nonzero mask:", mask_counts.sum().item())
                print("[get_batch_log_probs] token_logprobs_all mean:",
                    float(token_log_probs.mean().item()))
                print("[get_batch_log_probs] token_log_probs (after mask) mean:",
                    float(token_log_probs.mean().item()))

        return token_log_probs, final_mask

    def compare_log_probs(self, trajectories: list[dict]) -> dict:
        """
        How far the trainer's log probs are from the ones vLLM sampled with.

        Both should be the same model, so a large gap means they are not. The trainer tokenizes
        the text again, which can split it differently. Only the tokens before the first
        difference are compared, because after it the two are scoring different sequences.
        """
        gaps, sampled = [], 0
        for t in trajectories:
            response = t["sampled"]
            sampled += len(response.token_ids)
            prompt_ids = self.tokenizer(t["prompt"], add_special_tokens=False).input_ids
            full_text = t["prompt"] + response.text + (self.tokenizer.eos_token if response.finished else "")
            trainer_ids = self.tokenizer(full_text, add_special_tokens=False).input_ids[len(prompt_ids):]
            trainer_log_probs = t["token_log_probs_old"][t["response_mask"].bool()].tolist()
            for ours, theirs, ours_id, theirs_id in zip(
                trainer_log_probs, response.log_probs, trainer_ids, response.token_ids
            ):
                if ours_id != theirs_id:
                    break
                gaps.append(abs(ours - theirs))
        return {
            "mean": sum(gaps) / len(gaps) if gaps else float("nan"),
            "max": max(gaps, default=float("nan")),
            "compared": len(gaps) / max(sampled, 1) * 100,
        }

    def step_training_engine(self):
        """
        Performs a single gradient update step and hands the new weights to vLLM.
        Args:
            loss
        Returns:
            loss: float (The training loss for logging)
        """
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.publish_adapter()
        # return loss.item()

    def set_train_mode(self):
        FastLanguageModel.for_training(self.model)
        self.model.train()

    def save_model(self, output_dir: str):
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
