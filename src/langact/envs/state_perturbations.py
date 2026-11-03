"""Evaluation-time dynamical and observation perturbations.

The policies are trained on nominal dynamics, so this module exists to measure
robustness rather than to improve it.  Perturbations are drawn from an RNG
seeded by the episode seed, which keeps a perturbed benchmark reproducible.

Object position noise is refused when the environment's ``desired_goal`` is the
object itself (FetchReach), because moving that body would silently move the
goal the instruction refers to.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import gymnasium as gym
import mujoco
import numpy as np

OBJECT_BODY = "object0"
OBJECT_JOINT = "object0:joint"


@dataclass(frozen=True)
class PerturbationSpec:
    name: str
    object_position_noise: float = 0.0
    object_mass_scale: float = 1.0
    object_frictionloss: float = 0.0
    action_noise: float = 0.0
    action_delay: int = 0

    @property
    def changes_model(self) -> bool:
        return (
            self.object_position_noise > 0.0
            or self.object_mass_scale != 1.0
            or self.object_frictionloss > 0.0
        )

    def to_dict(self) -> dict:
        return asdict(self)


LEVELS: dict[str, PerturbationSpec] = {
    "nominal": PerturbationSpec(name="nominal"),
    "moderate": PerturbationSpec(
        name="moderate",
        object_position_noise=0.02,
        object_mass_scale=1.5,
        object_frictionloss=0.02,
        action_noise=0.05,
        action_delay=1,
    ),
    "severe": PerturbationSpec(
        name="severe",
        object_position_noise=0.04,
        object_mass_scale=2.5,
        object_frictionloss=0.05,
        action_noise=0.10,
        action_delay=3,
    ),
}


def get_spec(name: str) -> PerturbationSpec:
    if name not in LEVELS:
        raise ValueError(f"Unknown perturbation {name!r}; choose from {sorted(LEVELS)}")
    return LEVELS[name]


def _body_id(model: mujoco.MjModel, name: str) -> int | None:
    for index in range(model.nbody):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) == name:
            return index
    return None


def _joint_id(model: mujoco.MjModel, name: str) -> int | None:
    for index in range(model.njnt):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index) == name:
            return index
    return None


class PerturbationWrapper(gym.Wrapper):
    """Apply seed-deterministic dynamics perturbations around a Fetch env.

    It must sit above :class:`langact.envs.obs_wrapper.FetchGoalMaskWrapper`, so
    the observation the policy receives stays goal-free.  gymnasium only
    forwards a fixed attribute whitelist through ``Wrapper``, so the goal-mask
    evaluation API is re-exported explicitly.
    """

    def __init__(self, env: gym.Env, spec: PerturbationSpec) -> None:
        super().__init__(env)
        self.perturbation = spec
        self._delay_buffer: deque[np.ndarray] = deque()
        self._rng = np.random.default_rng(0)
        self._base_mass: float | None = None

    def set_goal(self, goal: np.ndarray) -> None:
        self.env.set_goal(goal)

    @property
    def last_goal(self) -> np.ndarray:
        return self.env.last_goal

    @property
    def last_achieved_goal(self) -> np.ndarray:
        return self.env.last_achieved_goal

    @property
    def goal_distance(self) -> float:
        return self.env.goal_distance

    @property
    def is_success(self) -> bool:
        return self.env.is_success

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self._rng = np.random.default_rng(0 if seed is None else int(seed))
        obs, info = self.env.reset(seed=seed, options=options)
        if self.perturbation.action_delay > 0:
            action_dim = int(self.action_space.shape[0])
            self._delay_buffer = deque(
                [np.zeros(action_dim, dtype=np.float32)] * self.perturbation.action_delay,
                maxlen=self.perturbation.action_delay,
            )
        if self.perturbation.changes_model:
            obs = self._perturb_state(obs)
        return obs, info

    def _perturb_state(self, obs: np.ndarray) -> np.ndarray:
        base = self.unwrapped
        model: mujoco.MjModel = base.model
        data: mujoco.MjData = base.data

        desired_before = np.asarray(base._get_obs()["desired_goal"], dtype=np.float64)
        body_id = _body_id(model, OBJECT_BODY)
        joint_id = _joint_id(model, OBJECT_JOINT)
        if body_id is None or joint_id is None:
            raise RuntimeError(
                "This environment has no object0 body/joint; object perturbations are "
                "defined for push and pick_place only. FetchReach has no manipulable object."
            )

        qpos_adr = int(model.jnt_qposadr[joint_id])
        saved_qpos = np.array(data.qpos, dtype=np.float64, copy=True)
        saved_qvel = np.array(data.qvel, dtype=np.float64, copy=True)

        if self.perturbation.object_mass_scale != 1.0:
            if self._base_mass is None:
                self._base_mass = float(model.body_mass[body_id])
            model.body_mass[body_id] = self._base_mass * float(self.perturbation.object_mass_scale)
            # mj_setConst recalculates derived inertias but also resets qpos/qvel
            # to the model default, so the just-reset state is restored below.
            mujoco.mj_setConst(model, data)

        if self.perturbation.object_frictionloss > 0.0:
            dof_adr = int(model.jnt_dofadr[joint_id])
            model.dof_frictionloss[dof_adr : dof_adr + 6] = float(self.perturbation.object_frictionloss)

        data.qpos[:] = saved_qpos
        data.qvel[:] = saved_qvel

        if self.perturbation.object_position_noise > 0.0:
            offset = self._rng.normal(0.0, self.perturbation.object_position_noise, size=2)
            offset = np.clip(offset, -3.0 * self.perturbation.object_position_noise, 3.0 * self.perturbation.object_position_noise)
            data.qpos[qpos_adr] += float(offset[0])
            data.qpos[qpos_adr + 1] += float(offset[1])

        mujoco.mj_forward(model, data)

        desired_after = np.asarray(base._get_obs()["desired_goal"], dtype=np.float64)
        if np.linalg.norm(desired_after - desired_before) > 1e-6:
            raise RuntimeError(
                "Perturbing the object also moved desired_goal "
                f"({self.perturbation.name}); this task's goal is the object body, so state "
                "perturbation would invalidate the instruction."
            )
        return self.env.observation(base._get_obs())

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        if self.perturbation.action_noise > 0.0:
            action = action + self._rng.normal(0.0, self.perturbation.action_noise, size=action.shape)
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        if self.perturbation.action_delay > 0:
            executed = self._delay_buffer[0].copy()
            self._delay_buffer.append(action)
            action = executed

        return self.env.step(action)
