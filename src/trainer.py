# src/trainer.py
# multi-turn RL GSPO trainer
import torch
from src.engine import UnifiedPolicyEngine
from src.verifier import verify_batch
from src.config import LOG_PROB_GAP_LIMIT, TrainerConfig
from src.reward_util import compute_immediate_reward, compute_advantages
from src.rl_util import compute_policy_loss_gspo
from src.train_util import construct_user_prompt, get_system_prompt, parse_response
from src.metrics_util import (
    append_coverage_log, compute_performance_metrics, compute_reward_distribution, write_metrics_csv
)

class MultiTurnRLTrainer():
    def __init__(self,
        config: TrainerConfig,
    ):
        """
        Class for MultiTurnRL Trainer
        """
        # config yaml
        self.config = config
        self.print_config = config.print_config

        # initialize training/inference engine
        self.config.engine.debug = self.config.debug
        self.engine = UnifiedPolicyEngine(config.engine, config.print_config)
        #

        # retrieve training config
        self.max_turns = config.max_turns
        self.parallel_trajectories = config.parallel_trajectories
        self.use_cot = config.use_cot
        self.debug = config.debug
        self.mini_batch_size = config.mini_batch_size


    def train(self, dataloader):
        """
        Top-level training loop.
        Rollout -> Update Policy
        """
        print("Number of batches: ", len(dataloader))

        if self.print_config.metrics_save_path != "":
            with open(self.print_config.metrics_save_path, "w") as f:
                f.write(
                    "epoch, step, avg_rwd, std_rwd, per_format, per_corr, per_pass, avg_avx, per_low_avx, off_loss, off_KL, off_clip, adapter_id, gap_mean, gap_max, gap_compared, per_cut_off\n"
                )


        for epoch in range(self.config.epochs): # loop through epochs
            for batch_idx, batch in enumerate(dataloader): # loop through batches
                # 1. per-batch rollout
                trajectories = self.rollout(batch['tasks'])

                # did vLLM sample from the model we are about to update?
                adapter_id = self.engine.adapter.lora_int_id
                gap = self.engine.compare_log_probs(trajectories)
                print(f"[Epoch {epoch} Step {batch_idx}] Adapter {adapter_id} | "
                      f"Log prob gap trainer/vLLM: {gap['mean']:.4f} mean, {gap['max']:.4f} max "
                      f"({gap['compared']:.1f}% of tokens compared)")
                if not gap['mean'] <= LOG_PROB_GAP_LIMIT: # also true for nan
                    print(f"WARNING: the gap is not below {LOG_PROB_GAP_LIMIT}. "
                          "vLLM may not be using the weights being trained.")

                # 2. calculate policy gradients to update policy
                # on-policy update
                on_policy_loss, on_policy_metrics = self.update_policy(trajectories)
                # off-policy update
                off_policy_loss, off_policy_metrics = self.update_policy(trajectories)

                # model collapse metrics
                reward_avg, reward_std = compute_reward_distribution(trajectories)

                save_path = self.print_config.sol_save_path
                perf_metrics = compute_performance_metrics(trajectories, save_path)

                # print metrics
                print(f"[Epoch {epoch} Step {batch_idx}] On-Policy"
                        f"Loss: {on_policy_loss:.4f} | "
                        f"KL: {on_policy_metrics['actor/ppo_kl']:.4f} | "
                        f"Clip: {on_policy_metrics['actor/pg_clipfrac']:.4f}")
                print(f"[Epoch {epoch} Step {batch_idx}] Off-Policy "
                        f"Loss: {off_policy_loss:.4f} | "
                        f"KL: {off_policy_metrics['actor/ppo_kl']:.4f} | "
                        f"Clip: {off_policy_metrics['actor/pg_clipfrac']:.4f}")
                print("Model Collapse Metrics: ")
                print(f"Reward AVG: {reward_avg:.6f}\t\tReward STD: {reward_std:.6f}")
                print(f"Correct Format%: {perf_metrics['correct_format']:.4f}")
                print(f"Cut off by the token limit%: {perf_metrics['cut_off']:.4f}")
                print(f"Correct%: {perf_metrics['correct']:.4f}")
                print(f"Correct with SIMD%: {perf_metrics['passed']:.4f}")
                print(f"AVX share of passed solutions: {perf_metrics['avg_vector_share']:.4f} "
                      f"({perf_metrics['low_vector_share']:.1f}% of them are close to the limit)")
                if self.print_config.coverage_log_path:
                    append_coverage_log(trajectories, epoch, batch_idx, self.print_config.coverage_log_path)

                write_metrics_csv(
                    epoch=epoch,
                    step=batch_idx,
                    avg_reward=reward_avg,
                    std_reward=reward_std,
                    per_format=perf_metrics['correct_format'],
                    per_correct=perf_metrics['correct'],
                    per_passed=perf_metrics['passed'],
                    avg_vector_share=perf_metrics['avg_vector_share'],
                    per_low_vector_share=perf_metrics['low_vector_share'],
                    loss=off_policy_loss,
                    kl=off_policy_metrics['actor/ppo_kl'],
                    clip=off_policy_metrics['actor/pg_clipfrac'],
                    adapter_id=adapter_id,
                    gap=gap,
                    per_cut_off=perf_metrics['cut_off'],
                    csv_path=self.print_config.metrics_save_path
                )

                del trajectories


    def rollout(self, batch: list[dict]) -> list[dict]:
        """
        batch -> tasks -> model -> trajectories
        """
        # initialize trajectories and context managers
        envs = self.init_envs(batch)

        # multi-turn RL
        for turn in range(self.max_turns):
            # A. construct prompts
            prompts = self.construct_prompts(envs, turn)

            # B. batched response generation
            responses = self.engine.generate_responses(
                prompts,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature
            )

            # C. Evaluation and calculating immediate rewards
            envs = self.evaluate(envs, prompts, responses, turn)

        # D. Future credit assignment & Advantage calculation
        # flatten parallel trajectories
        trajectories = [env["trajectory"] for env in envs]
        trajectories = compute_advantages(trajectories)

        # E. Flatten trajectories (all the way)
        trajectories = [turn for trajectory in trajectories for turn in trajectory['turns']]

        # F. Compute "old" (on-policy) logprobs
        # extract prompts and responses
        old_log_probs, masks = self.get_log_probs(
            trajectories, requires_grad=False
        )
        # repack logprobs and masks
        for i, t in enumerate(trajectories):
            t["token_log_probs_old"] = old_log_probs[i].detach().cpu()
            t["response_mask"] = masks[i].detach().cpu()

        return trajectories


    def update_policy(self, trajectories: list[dict], pg_mini_batch: int = 4):
        self.engine.optimizer.zero_grad()
        n_trajectories = len(trajectories)
        total_epoch_loss = 0
        all_metrics = []

        # gradient accumulation
        for i in range(0, n_trajectories, pg_mini_batch):
            batch_trajectories = trajectories[i : i + pg_mini_batch] # slice trajectories for batch
            # A. Calculate current/new log probs
            current_log_probs, current_mask = self.get_log_probs(
                batch_trajectories, requires_grad=True
            )
            # B. Process trajectories for policy loss calculation
            gspo_variables = self.process_trajectories(
                batch_trajectories, current_log_probs, current_mask
            )
            # C. Compute policy loss using GSPO
            pg_loss, metrics = compute_policy_loss_gspo(
                old_log_prob=gspo_variables['old_log_probs_padded'],
                log_prob=gspo_variables['current_log_probs'],
                advantages=gspo_variables['advantages'],
                response_mask=gspo_variables['final_mask'],
                config=self.config.gspo
            )
            # D. Scale loss to chunk size
            loss_scaling_factor = len(batch_trajectories) / n_trajectories
            chunk_loss = pg_loss * loss_scaling_factor
            # E. Accumlate
            chunk_loss.backward()
            total_epoch_loss += chunk_loss.item()
            # logging
            all_metrics.append(metrics)

        # F. Step/update training engine
        self.engine.step_training_engine()

        avg_metrics = {}
        if all_metrics:
            keys = all_metrics[0].keys()
            for k in keys:
                avg_metrics[k] = sum(d[k] for d in all_metrics) / len(all_metrics)

        return total_epoch_loss, avg_metrics

    def construct_prompts(self, envs, turn):
        """
        Construct prompts and apply tokenizer chat template.
        """
        prompts = []
        system_prompt = get_system_prompt(self.use_cot)
        for env in envs:
            user_prompt = construct_user_prompt(env["context_buffer"], turn, self.use_cot)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt}
            ]
            p = self.engine.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            prompts.append(p)
        return prompts


    def evaluate(self, envs, prompts, responses, turn):
        """
        eval should contain 'outcome' and 'feedback'
        """
        evals = [
            parse_response(response.text, env['context_buffer']['task']['entrypoint_simd'], self.use_cot)
            for env, response in zip(envs, responses)
        ]
        parsed = [(e['simd_solution'], e['cot']) for e in evals]

        # only verify solutions whose format is correct, all in parallel
        valid = [i for i, e in enumerate(evals) if e['correct_format'] and e['parse_solution']]
        verified = verify_batch(
            (envs[i]['context_buffer']['task'], parsed[i][0]) for i in valid
        )
        for i, verif in zip(valid, verified):
            evals[i] = verif

        for i, (env, response) in enumerate(zip(envs, responses)):
            eval = evals[i]
            sol_simd, cot = parsed[i]
            eval['task_id'] = env['context_buffer']['task']['task_id']
            # immediate reward
            reward = compute_immediate_reward(eval, self.print_config.reward_and_speedup)

            # Update buffers
            env["context_buffer"]["turns"].append({
                "turn": turn, "cot": cot, "solution": sol_simd,
                "eval": eval
            })

            # Store trajectory data temporarily
            env["trajectory"]["turns"].append({
                "task_id": eval['task_id'],
                "turn": turn,
                "prompt": prompts[i],
                "response": response.text,
                "sampled": response, # tokens and log probs from vLLM
                "cut_off": response.cut_off,
                "reward": float(reward),
                "correct_format": bool(eval['correct_format']),
                "correct": bool(eval.get('correct')),
                "passed": bool(eval.get('passed')),
                "outcome": eval['outcome'],
                "vector_share": eval.get('vector_share')
            })
        return envs

    def init_envs(self, batch: list[dict]) -> list:
        """
        Util function to initialize trajectories and context buffers.
        """
        envs = []
        for task in batch:
            for _ in range(self.config.parallel_trajectories):
                envs.append({
                    "context_buffer": {"task": task, "turns": []},
                    "trajectory": {
                        "task_id": task["task_id"], # Ensure task_id exists for normalization
                        "turns": []
                    }
                })
        return envs

    def get_log_probs(self, trajectories, requires_grad):
        """
        current/new logprobs require grad
        """
        # unpack prompts and responses
        prompts = [t["prompt"] for t in trajectories]
        responses = [t["response"] for t in trajectories]
        finished = [t["sampled"].finished for t in trajectories]
        self.engine.set_train_mode()
        if requires_grad:
            old_log_probs, masks = self.engine.generate_log_probs(prompts, responses, self.mini_batch_size, finished)
        else:
            with torch.no_grad():
                old_log_probs, masks = self.engine.generate_log_probs(prompts, responses, self.mini_batch_size, finished)
        return old_log_probs, masks

    def process_trajectories(self, trajectories, current_log_probs, current_mask):
        # Extract advantages
        advantages_list = [t["advantage"] for t in trajectories]
        advantages_tensor = torch.tensor(advantages_list, device=self.engine.device, dtype=torch.float32)

        # Retrieve pre-calculated old data
        old_log_probs_padded = torch.nn.utils.rnn.pad_sequence(
            [t["token_log_probs_old"].to(self.engine.device) for t in trajectories],
            batch_first=True
        )
        response_mask_padded = torch.nn.utils.rnn.pad_sequence(
            [t["response_mask"].to(self.engine.device) for t in trajectories],
            batch_first=True
        )

        min_len = min(current_log_probs.size(1), old_log_probs_padded.size(1))
        current_log_probs = current_log_probs[:, :min_len]
        old_log_probs_padded = old_log_probs_padded[:, :min_len]
        final_mask = current_mask[:, :min_len] * response_mask_padded[:, :min_len]

        advantages = advantages_tensor.unsqueeze(1) * final_mask

        return {
            'current_log_probs': current_log_probs,
            'old_log_probs_padded': old_log_probs_padded,
            'advantages': advantages,
            'final_mask': final_mask
        }
