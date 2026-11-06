"""ROS2 environment node for the LangAct minimal closed loop."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from threading import Event

import gymnasium as gym
import gymnasium_robotics  # noqa: F401
import mujoco
import numpy as np
import rclpy
from gymnasium_robotics.utils import mujoco_utils
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String


def _patch_gymnasium_robotics_joint_types() -> None:
    """Work around numpy enum comparison in some MuJoCo Python bindings."""
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    ball = int(mujoco.mjtJoint.mjJNT_BALL)
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    slide = int(mujoco.mjtJoint.mjJNT_SLIDE)

    def ndim(joint_type: int, addr_kind: str) -> int:
        if joint_type == free:
            return {"qpos": 7, "qvel": 6}[addr_kind]
        if joint_type == ball:
            return {"qpos": 4, "qvel": 3}[addr_kind]
        assert joint_type in (hinge, slide)
        return 1

    def set_joint_qpos(model, data, name, value):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert joint_id != -1, f"Joint with name '{name}' is not part of the model!"
        joint_type = int(model.jnt_type[joint_id])
        joint_addr = model.jnt_qposadr[joint_id]
        n = ndim(joint_type, "qpos")
        value = np.asarray(value)
        if n > 1:
            assert value.shape == (n,), f"Value has incorrect shape {name}: {value}"
        data.qpos[joint_addr : joint_addr + n] = value

    def set_joint_qvel(model, data, name, value):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert joint_id != -1, f"Joint with name '{name}' is not part of the model!"
        joint_type = int(model.jnt_type[joint_id])
        joint_addr = model.jnt_dofadr[joint_id]
        n = ndim(joint_type, "qvel")
        value = np.asarray(value)
        if n > 1:
            assert value.shape == (n,), f"Value has incorrect shape {name}: {value}"
        data.qvel[joint_addr : joint_addr + n] = value

    def get_joint_qpos(model, data, name):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert joint_id != -1, f"Joint with name '{name}' is not part of the model!"
        joint_type = int(model.jnt_type[joint_id])
        joint_addr = model.jnt_qposadr[joint_id]
        n = ndim(joint_type, "qpos")
        return data.qpos[joint_addr : joint_addr + n].copy()

    def get_joint_qvel(model, data, name):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert joint_id != -1, f"Joint with name '{name}' is not part of the model!"
        joint_type = int(model.jnt_type[joint_id])
        joint_addr = model.jnt_dofadr[joint_id]
        n = ndim(joint_type, "qvel")
        return data.qvel[joint_addr : joint_addr + n].copy()

    mujoco_utils.set_joint_qpos = set_joint_qpos
    mujoco_utils.set_joint_qvel = set_joint_qvel
    mujoco_utils.get_joint_qpos = get_joint_qpos
    mujoco_utils.get_joint_qvel = get_joint_qvel


_patch_gymnasium_robotics_joint_types()

TEMPLATES = (
    "pick up the block and place it at the {relation} target",
    "put the block on the {relation} target",
    "carry the block to the {relation} goal",
)


class LangActEnvNode(Node):
    def __init__(self) -> None:
        super().__init__("langact_env_node")
        self.declare_parameter("artifacts_dir", "/tmp/langact_ros_artifacts")
        self.declare_parameter("relation_goals_file", "relation_goals.json")
        self.declare_parameter("episodes", 50)
        self.declare_parameter("max_steps", 120)
        self.declare_parameter("seed_base", 200_000)
        self.declare_parameter("trivial_threshold", 0.08)
        self.declare_parameter("success_threshold", 0.05)
        self.declare_parameter("relations", ["back-right"])
        self.declare_parameter("output_path", "/tmp/langact_ros_closed_loop_result.json")

        self.artifacts_dir = Path(self.get_parameter("artifacts_dir").value)
        self.relation_goals = json.loads(
            (self.artifacts_dir / self.get_parameter("relation_goals_file").value).read_text(encoding="utf-8")
        )
        self.episodes = int(self.get_parameter("episodes").value)
        self.max_steps = int(self.get_parameter("max_steps").value)
        self.seed_base = int(self.get_parameter("seed_base").value)
        self.trivial_threshold = float(self.get_parameter("trivial_threshold").value)
        self.success_threshold = float(self.get_parameter("success_threshold").value)
        self.relations = [str(x) for x in self.get_parameter("relations").value]
        self.output_path = Path(self.get_parameter("output_path").value)

        self.request_pub = self.create_publisher(String, "/langact/request", 10)
        self.result_pub = self.create_publisher(String, "/langact/result", 10)
        self.action_sub = self.create_subscription(String, "/langact/action", self.action_callback, 10)

        self._action_event = Event()
        self._action: np.ndarray | None = None

    def action_callback(self, msg: String) -> None:
        self._action = np.asarray(json.loads(msg.data), dtype=np.float32)
        self._action_event.set()

    def wait_for_action(self, executor: SingleThreadedExecutor, timeout: float = 5.0) -> np.ndarray:
        self._action_event.clear()
        start = time.perf_counter()
        while not self._action_event.wait(timeout=0.01):
            executor.spin_once(timeout_sec=0.01)
            if time.perf_counter() - start > timeout:
                raise TimeoutError("timed out waiting for /langact/action")
        assert self._action is not None
        return self._action

    def wait_for_policy(self, executor: SingleThreadedExecutor, timeout: float = 10.0) -> None:
        start = time.perf_counter()
        while self.request_pub.get_subscription_count() == 0:
            executor.spin_once(timeout_sec=0.05)
            if time.perf_counter() - start > timeout:
                raise TimeoutError("no subscriber on /langact/request")
            time.sleep(0.05)

    def run(self, executor: SingleThreadedExecutor) -> None:
        self.wait_for_policy(executor)
        env = gym.make("FetchPickAndPlace-v4")
        results = []
        latencies = []
        attempts = 0
        skipped_trivial = 0

        try:
            while len(results) < self.episodes:
                relation = self.relations[len(results) % len(self.relations)]
                seed = self.seed_base + attempts
                attempts += 1
                rng = random.Random(seed)
                instruction = rng.choice(TEMPLATES).format(relation=relation)
                intended_goal = np.asarray(self.relation_goals[relation], dtype=np.float32)

                obs_dict, _ = env.reset(seed=seed)
                env.unwrapped.goal = intended_goal.astype(np.float64)
                obs = np.asarray(obs_dict["observation"], dtype=np.float32)
                achieved = np.asarray(obs_dict["achieved_goal"], dtype=np.float32)
                if float(np.linalg.norm(achieved - intended_goal)) < self.trivial_threshold:
                    skipped_trivial += 1
                    continue

                success = False
                step = 0
                for step in range(self.max_steps):
                    msg = String()
                    msg.data = json.dumps(
                        {"instruction": instruction, "observation": obs.tolist()},
                        ensure_ascii=False,
                    )
                    publish_time = time.perf_counter()
                    self.request_pub.publish(msg)

                    action = self.wait_for_action(executor)
                    latencies.append((time.perf_counter() - publish_time) * 1000.0)

                    obs_dict, _, terminated, truncated, _ = env.step(action)
                    obs = np.asarray(obs_dict["observation"], dtype=np.float32)
                    achieved = np.asarray(obs_dict["achieved_goal"], dtype=np.float32)
                    if float(np.linalg.norm(achieved - intended_goal)) < self.success_threshold:
                        success = True
                        break
                    if terminated or truncated:
                        break

                result = {
                    "relation": relation,
                    "seed": seed,
                    "instruction": instruction,
                    "success": bool(success),
                    "steps": int(step + 1),
                }
                results.append(result)
                result_msg = String()
                result_msg.data = json.dumps(result, ensure_ascii=False)
                self.result_pub.publish(result_msg)
                self.get_logger().info(
                    f"episode {len(results)}/{self.episodes} relation={relation} "
                    f"success={success} steps={step + 1}"
                )
        finally:
            env.close()

        summary = {
            "episodes": len(results),
            "successes": int(sum(1 for r in results if r["success"])),
            "success_rate": float(np.mean([1.0 if r["success"] else 0.0 for r in results])) if results else 0.0,
            "skipped_trivial": skipped_trivial,
            "mean_steps": float(np.mean([r["steps"] for r in results])) if results else 0.0,
            "observation_to_action_latency_ms": {
                "p50": float(np.percentile(latencies, 50)) if latencies else 0.0,
                "p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
                "mean": float(np.mean(latencies)) if latencies else 0.0,
            },
            "results": results,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        self.get_logger().info(f"wrote {self.output_path}")


def main() -> None:
    rclpy.init()
    node = LangActEnvNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        node.run(executor)
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
