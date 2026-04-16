from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_demo_launch

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder(
        "arctos_urdf", package_name="arctos_moveit_config"
    ).to_moveit_configs()

    ld: LaunchDescription = generate_demo_launch(moveit_config)

    # Publish static collision objects (pole obstacle) into the planning scene.
    ld.add_action(
        Node(
            package="arctos_moveit_config",
            executable="spawn_scene_objects.py",
            name="scene_object_spawner",
            output="screen",
        )
    )

    return ld
