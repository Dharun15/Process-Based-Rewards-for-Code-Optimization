# src/reward_util.py
import numpy as np

def compute_immediate_reward(eval: dict, print_rewards=False) -> float:
    """
    1 if the solution is correct and really uses SIMD, otherwise 0.
    Speed is measured separately, because timing is noisy.
    """
    reward = 1.0 if eval.get('passed') else 0.0
    if print_rewards:
        print(f"{eval['task_id']}\t{reward}\t{eval['outcome']}")
    return reward


def batch_immediate_rewards(
    trajectories: list[dict],
    num_turns: int = 5
) -> np.ndarray:
    """
    Unpacks trajectories and packs rewards into array to
    batch future credit assignment.
    """
    # unpack trajectories and pack rewards
    rewards = np.array([
        [turn["reward"] for turn in traj["turns"]]
        for traj in trajectories
    ], dtype=np.float32)
    return rewards

def compute_future_credit(
    rewards: np.ndarray, # (batch_size, num_turns)
    gamma: float = 0.4 # kevin found 0.4 w/ sum aggregation to be most effective
) -> np.ndarray:
    """
    Assigns future credit using sum aggregation
    (rewards -> return)
    """
    batch_size, num_turns = rewards.shape
    future_credit = np.zeros_like(rewards)
    future_credit[:, -1] = rewards[:, -1]
    for t in range(num_turns - 2, -1, -1):
        # see Kevin 4.3
        future_credit[:, t] = rewards[:, t] + gamma * future_credit[:, t + 1]
    return future_credit


def get_task_indices(trajectories):
    task_indices = {}
    for i, traj in enumerate(trajectories):
        task_id = traj['task_id']
        if task_id not in task_indices:
            task_indices[task_id] = []
        task_indices[task_id].append(i)
    return task_indices

def center_rewards_per_turn(batched_rewards, task_indices) -> np.ndarray:
    """
    Reward minus the average of all tries at the same task and the same turn.
    Earlier turns hold more future credit, so turns must not share one average.
    Not divided by the std, which would blow small differences up to full size.
    """
    advantages = np.zeros_like(batched_rewards)
    for indices in task_indices.values():
        task_rewards = batched_rewards[indices]  # (num_traj_for_task, num_turns)
        advantages[indices] = task_rewards - task_rewards.mean(axis=0)
    return advantages

def compute_advantages(
    trajectories: list[dict]
):
    """
    Runs full pipeline:
        (immediate rewards -> future credit assignment -> advantages)
    """
    batched_rewards = batch_immediate_rewards(trajectories) # batched immediate rewards
    fca_rewards = compute_future_credit(batched_rewards) # batched rewards w/ future credit assignment

    task_indices = get_task_indices(trajectories) # group indices by task
    advantages = center_rewards_per_turn(fca_rewards, task_indices) # batched advantage calculation

    for i, traj in enumerate(trajectories): # repack advantages into trajectories
        for t, turn in enumerate(traj["turns"]):
            turn['immediate_reward'] = float(batched_rewards[i, t])
            turn['fca_reward'] = float(fca_rewards[i, t])
            turn["advantage"] = float(advantages[i, t])

    return trajectories
