"""Launch the LangAct ROS2 minimal closed loop."""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    artifacts_dir = "/tmp/langact_ros_artifacts"
    return LaunchDescription(
        [
            Node(
                package="langact_onnx_policy",
                executable="policy_node",
                name="langact_policy_node",
                output="screen",
                parameters=[{"artifacts_dir": artifacts_dir}],
            ),
            Node(
                package="langact_onnx_policy",
                executable="env_node",
                name="langact_env_node",
                output="screen",
                parameters=[
                    {
                        "artifacts_dir": artifacts_dir,
                        "episodes": 50,
                        "max_steps": 120,
                        "seed_base": 200_000,
                        "relations": ["back-right"],
                        "output_path": "/tmp/langact_ros_closed_loop_result.json",
                    }
                ],
            ),
        ]
    )
