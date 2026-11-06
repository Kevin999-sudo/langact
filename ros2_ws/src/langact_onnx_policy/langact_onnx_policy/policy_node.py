"""ROS2 ONNX policy node for the LangAct minimal closed loop."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

DEPTHS = ("front", "center", "back")
HORIZONTALS = ("left", "center", "right")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def encode(text: str, tokens: list[str]) -> np.ndarray:
    vector = np.zeros(len(tokens), dtype=np.float32)
    index = {token: i for i, token in enumerate(tokens)}
    for token in tokenize(text):
        i = index.get(token)
        if i is not None:
            vector[i] = 1.0
    return vector


def compose_relation(depth: str, horizontal: str) -> str | None:
    if depth == "center" and horizontal == "center":
        return None
    if depth == "center":
        return horizontal
    if horizontal == "center":
        return depth
    return f"{depth}-{horizontal}"


class LangActPolicyNode(Node):
    def __init__(self) -> None:
        super().__init__("langact_policy_node")
        self.declare_parameter("artifacts_dir", "/tmp/langact_ros_artifacts")
        self.declare_parameter("policy_onnx", "pick_place_policy.onnx")
        self.declare_parameter("parser_onnx", "relation_parser.onnx")
        self.declare_parameter("parser_vocab", "relation_parser_vocab.json")
        self.declare_parameter("relation_goals", "relation_goals.json")
        self.declare_parameter("policy_norm_vocab", "policy_norm_vocab.json")

        artifacts = Path(self.get_parameter("artifacts_dir").value)
        self.policy_session = ort.InferenceSession(
            str(artifacts / self.get_parameter("policy_onnx").value),
            providers=["CPUExecutionProvider"],
        )
        self.parser_session = ort.InferenceSession(
            str(artifacts / self.get_parameter("parser_onnx").value),
            providers=["CPUExecutionProvider"],
        )
        self.parser_tokens = json.loads(
            (artifacts / self.get_parameter("parser_vocab").value).read_text(encoding="utf-8")
        )["tokens"]
        self.relation_goals = json.loads(
            (artifacts / self.get_parameter("relation_goals").value).read_text(encoding="utf-8")
        )
        norm = json.loads(
            (artifacts / self.get_parameter("policy_norm_vocab").value).read_text(encoding="utf-8")
        )
        self.obs_mean = np.asarray(norm["obs_mean"], dtype=np.float32)
        self.obs_std = np.asarray(norm["obs_std"], dtype=np.float32)
        self.policy_tokens = norm["policy_vocab"]["tokens"]

        self.action_pub = self.create_publisher(String, "/langact/action", 10)
        self.inference_latency_pub = self.create_publisher(String, "/langact/inference_latency", 10)
        self.create_subscription(String, "/langact/request", self.request_callback, 10)

        self.prev_action = np.zeros(4, dtype=np.float32)
        self.get_logger().info("LangAct policy node ready: ONNX parser + ONNX policy")

    def request_callback(self, msg: String) -> None:
        payload = json.loads(msg.data)
        instruction = str(payload["instruction"])
        obs = np.asarray(payload["observation"], dtype=np.float32)

        parser_text = encode(instruction, self.parser_tokens).reshape(1, -1)
        depth_logits, horizontal_logits = self.parser_session.run(None, {"text": parser_text})
        depth = DEPTHS[int(np.argmax(depth_logits[0]))]
        horizontal = HORIZONTALS[int(np.argmax(horizontal_logits[0]))]
        relation = compose_relation(depth, horizontal) or "left"
        goal = np.asarray(self.relation_goals[relation], dtype=np.float32)

        normalized_obs = ((obs - self.obs_mean) / self.obs_std).astype(np.float32)
        normalized_goal = ((goal - self.obs_mean[:3]) / self.obs_std[:3]).astype(np.float32)
        policy_text = encode(instruction, self.policy_tokens).reshape(1, -1)

        start = time.perf_counter()
        action = self.policy_session.run(
            None,
            {
                "obs": normalized_obs.reshape(1, -1),
                "text": policy_text,
                "goal": normalized_goal.reshape(1, -1),
                "prev_action": self.prev_action.reshape(1, -1),
            },
        )[0][0]
        latency_ms = (time.perf_counter() - start) * 1000.0

        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self.prev_action = action.copy()

        action_msg = String()
        action_msg.data = json.dumps(action.tolist(), ensure_ascii=False)
        self.action_pub.publish(action_msg)

        latency_msg = String()
        latency_msg.data = json.dumps(
            {"relation": relation, "inference_latency_ms": latency_ms},
            ensure_ascii=False,
        )
        self.inference_latency_pub.publish(latency_msg)


def main() -> None:
    rclpy.init()
    node = LangActPolicyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
