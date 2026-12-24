import json
import string
import secrets
import os
import torch
import numpy as np
from src.reward_util import get_task_indices

# Passed solutions below this AVX share deserve a look: the limit is 2%, and
# scalar work with pointless AVX beside it has been seen to pass at 2.3%.
LOW_VECTOR_SHARE = 0.05

def compute_gradient_norm(model_parameters) -> float:
    """
    Computes the L2 norm of the policy gradient.
    Spikers in gradiet norm indicate model collapse and instability.
    model_parameters: model.parameters()
    """
    total_norm = torch.nn.utils.clip_grad_norm_(model_parameters, max_norm=float('inf'))
    return total_norm.item()

def compute_reward_distribution(trajectories) -> tuple[float, float]:
    """
    std is calculated per task
    then average of all stds is calculated
    """
    fca_rewards = np.array([traj['fca_reward'] for traj in trajectories])

    task_stds = []

    task_indices = get_task_indices(trajectories)
    for task_id, indices in task_indices.items():
        task_rewards = fca_rewards[indices]  # (num_traj_for_task, num_turns)
        std = task_rewards.std()
        task_stds.append(std)

    average_reward_std = float(np.mean(task_stds))
    average_reward = float(np.mean(fca_rewards))
    return average_reward, average_reward_std

def compute_performance_metrics(trajectories, save_path:str="") -> dict:
    total = len(trajectories)
    for trajectory in trajectories:
        if trajectory['passed']:
            save_solution(trajectory, save_path)

    metrics = {
        key: sum(t[key] for t in trajectories) / total * 100
        for key in ('correct_format', 'correct', 'passed', 'cut_off')
    }
    shares = [t['vector_share'] for t in trajectories if t['passed']]
    metrics['avg_vector_share'] = sum(shares) / len(shares) if shares else 0.0
    metrics['low_vector_share'] = (
        sum(share < LOW_VECTOR_SHARE for share in shares) / len(shares) * 100 if shares else 0.0
    )
    return metrics


def append_coverage_log(trajectories, epoch: int, step: int, path: str) -> None:
    """One JSON line per attempt. `vector_share` is null if the attempt was not correct."""
    with open(path, 'a') as f:
        for t in trajectories:
            row = {key: t[key] for key in ('task_id', 'turn', 'outcome', 'passed', 'vector_share')}
            f.write(json.dumps({'epoch': epoch, 'step': step, **row}) + '\n')


def save_solution(trajectory, save_path) -> None:
    alphabet = string.ascii_letters + string.digits
    uuid = ''.join(secrets.choice(alphabet) for _ in range(8))   # 8-char
    file_name = f"{trajectory['task_id']}-{uuid}.txt"
    print(f'Saving... {file_name}')
    with open(os.path.join(save_path, file_name), 'w') as f:
        f.write(trajectory['response'])

def write_metrics_csv(
    epoch: int, step: int,
    avg_reward: float, std_reward: float,
    per_format: float, per_correct: float, per_passed: float,
    avg_vector_share: float, per_low_vector_share: float,
    loss: float, kl: float, clip: float,
    adapter_id: int, gap: dict, per_cut_off: float,
    csv_path:str
) -> None:
    with open(csv_path, 'a') as f:
        row = f"{epoch}, {step}, {avg_reward}, {std_reward}, {per_format}, {per_correct}, {per_passed}, {avg_vector_share}, {per_low_vector_share}, {loss}, {kl}, {clip}, {adapter_id}, {gap['mean']}, {gap['max']}, {gap['compared']}, {per_cut_off}\n"
        f.write(row)
