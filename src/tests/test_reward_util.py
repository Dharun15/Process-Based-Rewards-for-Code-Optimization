import numpy as np
import pytest

from src.reward_util import compute_advantages


def advantages(*rewards, task_ids=None):
    """One row of rewards per trajectory, one column per turn."""
    task_ids = task_ids or ["task"] * len(rewards)
    trajectories = [{"task_id": task, "turns": [{"reward": r} for r in row]}
                    for task, row in zip(task_ids, rewards)]
    return np.array([[turn["advantage"] for turn in t["turns"]] for t in compute_advantages(trajectories)])


@pytest.mark.parametrize("tries", range(1, 17))
@pytest.mark.parametrize("row", [(1, 1), (0, 1), (1, 0), (0, 0)])
def test_equal_tries_get_zero_on_every_turn(tries, row):
    assert np.abs(advantages(*[row] * tries)).max() < 1e-6


def test_a_repair_is_encouraged_on_both_turns():
    result = advantages((0, 1), (0, 0))  # only the first try is repaired; turn 1 gets 0.4 credit
    assert result == pytest.approx(np.array([[0.2, 0.5], [-0.2, -0.5]]))


def test_a_correct_second_turn_is_never_punished():
    result = advantages((1, 1), (1, 1), (0, 1), (0, 0))
    assert (result[:3, 1] > 0).all() and result[3, 1] < 0


def test_advantage_is_reward_minus_average():
    assert advantages((1,), (0,), (0,), (1,))[:, 0] == pytest.approx([0.5, -0.5, -0.5, 0.5])
    # one success in four is not scaled up
    assert advantages((1,), (0,), (0,), (0,))[:, 0] == pytest.approx([0.75, -0.25, -0.25, -0.25])


def test_tasks_are_compared_separately():
    result = advantages((1,), (1,), (0,), (0,), task_ids=["easy", "easy", "hard", "hard"])
    assert np.abs(result).max() < 1e-6
