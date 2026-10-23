import numpy as np
import pytest

from langact.envs.fetch_tasks import TASKS, make_env


@pytest.mark.parametrize("task", sorted(TASKS))
def test_masked_observation_has_no_goal_dict(task: str) -> None:
    env = make_env(task, mask_goal=True, seed=0)
    try:
        obs, _ = env.reset(seed=0)
        assert isinstance(obs, np.ndarray)
        assert obs.dtype == np.float32
        assert obs.ndim == 1
        assert env.observation_space.contains(obs)

        next_obs, _, _, _, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(next_obs)
        assert env.last_goal.shape == (3,)
        assert env.last_achieved_goal.shape == (3,)
        assert np.isfinite(env.goal_distance)
    finally:
        env.close()


def test_raw_fetch_observation_contains_goal() -> None:
    env = make_env("reach", mask_goal=False, seed=0)
    try:
        obs, _ = env.reset(seed=0)
        assert isinstance(obs, dict)
        assert {"observation", "achieved_goal", "desired_goal"} <= set(obs)
    finally:
        env.close()
