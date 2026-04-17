"""Launch the barista_task_node with all MoveIt parameters loaded.

Run this while demo.launch.py (or gazebo.launch.py) is already up so that
  - joint_states are being published
  - move_group controllers / trajectory action servers are active

Usage:
  ros2 launch arctos_moveit_config barista_task.launch.py
"""

from moveit_configs_utils import MoveItConfigsBuilder
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    moveit_config = (
        MoveItConfigsBuilder("arctos_urdf", package_name="arctos_moveit_config")
        .moveit_cpp(file_path="config/moveit_cpp.yaml")
        .to_moveit_configs()
    )

    task_node = Node(
        package="arctos_moveit_config",
        executable="barista_task_node.py",
        name="barista_task_node",
        output="screen",
        parameters=[moveit_config.to_dict()],
    )

    return LaunchDescription([task_node])
