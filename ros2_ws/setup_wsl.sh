#!/usr/bin/env bash
# Prepare a WSL2 Ubuntu environment for the LangAct ROS2 minimal closed loop.
set -euo pipefail

WSL_HOME="${HOME}/langact_ros_ws"
ARTIFACTS="/tmp/langact_ros_artifacts"
REPO_WIN="${LANGACT_REPO_WIN:-/mnt/d/projects/langact-local}"

mkdir -p "$WSL_HOME" "$ARTIFACTS"
rsync -a --delete "$REPO_WIN/ros2_ws/src/" "$WSL_HOME/src/"

cp "$REPO_WIN/checkpoints/onnx/pick_place_policy.onnx" "$ARTIFACTS/pick_place_policy.onnx"
cp "$REPO_WIN/checkpoints/onnx/relation_parser.onnx" "$ARTIFACTS/relation_parser.onnx"
cp "$REPO_WIN/checkpoints/onnx/relation_parser_vocab.json" "$ARTIFACTS/relation_parser_vocab.json"
cp "$REPO_WIN/checkpoints/onnx/relation_goals.json" "$ARTIFACTS/relation_goals.json"
cp "$REPO_WIN/checkpoints/onnx/policy_norm_vocab.json" "$ARTIFACTS/policy_norm_vocab.json"

python3 -m pip install --break-system-packages \
  numpy \
  onnxruntime \
  gymnasium \
  gymnasium-robotics \
  mujoco

cd "$WSL_HOME"
source /opt/ros/jazzy/setup.bash
colcon build --packages-select langact_onnx_policy
echo "ROS2 workspace ready: $WSL_HOME"
