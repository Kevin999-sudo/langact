import mujoco
import numpy as np
import pytest

from langact.envs.fetch_tasks import make_env
from langact.envs.state_perturbations import LEVELS, get_spec


def test_nominal_level_is_a_no_op() -> None:
    nominal = make_env("pick_place", mask_goal=True, seed=0, max_episode_steps=10, perturbation="nominal")
    plain = make_env("pick_place", mask_goal=True, seed=0, max_episode_steps=10)
    try:
        obs_a, _ = nominal.reset(seed=7)
        obs_b, _ = plain.reset(seed=7)
        np.testing.assert_allclose(obs_a, obs_b, rtol=0, atol=0)
        assert get_spec("nominal").changes_model is False
    finally:
        nominal.close()
        plain.close()


def test_perturbation_is_repeatable_and_does_not_compound() -> None:
    env = make_env("pick_place", mask_goal=True, seed=0, max_episode_steps=10, perturbation="moderate")
    object_body = mujoco.mj_name2id(env.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, "object0")
    try:
        obs_first, _ = env.reset(seed=11)
        env.set_goal(np.asarray(env.last_goal, dtype=np.float64))
        achieved_first = np.asarray(env.last_achieved_goal, dtype=np.float64).copy()
        mass_first = float(env.unwrapped.model.body_mass[object_body])

        env.reset(seed=11)
        env.set_goal(np.asarray(env.last_goal, dtype=np.float64))
        achieved_second = np.asarray(env.last_achieved_goal, dtype=np.float64)
        mass_second = float(env.unwrapped.model.body_mass[object_body])

        np.testing.assert_allclose(achieved_first, achieved_second, rtol=0, atol=1e-9)
        assert mass_first == pytest.approx(mass_second)
        assert mass_first == pytest.approx(2.0 * LEVELS["moderate"].object_mass_scale)
        assert obs_first.shape == (25,)
    finally:
        env.close()


def test_perturbation_keeps_the_goal_masked() -> None:
    env = make_env("pick_place", mask_goal=True, seed=0, perturbation="severe")
    try:
        obs, _ = env.reset(seed=3)
        assert isinstance(obs, np.ndarray)
        assert obs.ndim == 1
        assert env.observation_space.contains(obs)
        assert env.last_goal.shape == (3,)
    finally:
        env.close()


def test_reach_has_no_object_to_perturb() -> None:
    """FetchReach has no manipulable body, so object perturbations must fail loudly."""
    env = make_env("reach", mask_goal=True, seed=0, perturbation="moderate")
    try:
        with pytest.raises(RuntimeError, match="object0"):
            env.reset(seed=1)
    finally:
        env.close()


def test_levels_are_ordered_in_severity() -> None:
    assert LEVELS["nominal"].action_noise == 0.0
    assert LEVELS["moderate"].action_noise < LEVELS["severe"].action_noise
    assert LEVELS["moderate"].object_position_noise < LEVELS["severe"].object_position_noise


def test_mass_change_does_not_teleport_the_object() -> None:
    """mj_setConst resets qpos to the model default; the wrapper must restore it."""
    from langact.envs.state_perturbations import PerturbationSpec, PerturbationWrapper

    reference = make_env("pick_place", mask_goal=True, seed=0, max_episode_steps=20)
    perturbed = PerturbationWrapper(
        make_env("pick_place", mask_goal=True, seed=0, max_episode_steps=20),
        PerturbationSpec("mass_only", object_mass_scale=1.5),
    )
    try:
        reference.reset(seed=4242)
        reference.set_goal(np.asarray(reference.last_goal, dtype=np.float64))
        nominal_start = np.asarray(reference.last_achieved_goal, dtype=np.float64).copy()

        perturbed.reset(seed=4242)
        perturbed.set_goal(np.asarray(perturbed.last_goal, dtype=np.float64))
        perturbed_start = np.asarray(perturbed.last_achieved_goal, dtype=np.float64)

        body = mujoco.mj_name2id(perturbed.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, "object0")
        np.testing.assert_allclose(perturbed_start, nominal_start, rtol=0, atol=1e-9)
        assert float(perturbed.unwrapped.model.body_mass[body]) == pytest.approx(
            2.0 * 1.5
        )
    finally:
        reference.close()
        perturbed.close()
