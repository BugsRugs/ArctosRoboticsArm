"""
gazebo.launch.py — spawns the Arctos arm in Gazebo Harmonic with full
ros2_control + MoveIt2 integration.
"""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    pkg_share = Path(get_package_share_directory("arctos_moveit_config"))
    pkg_ros_gz_sim = get_package_share_directory("ros_gz_sim")

    # ── GZ_SIM_RESOURCE_PATH ─────────────────────────────────────────────────
    # Gazebo converts package:// URIs to model:// and searches resource paths.
    # Adding the share/ parent of arctos_description lets Gazebo resolve
    # model://arctos_description/meshes/...
    arctos_share_parent = str(
        Path(get_package_share_directory("arctos_description")).parent
    )
    existing_gz_path = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    gz_resource_path = (
        arctos_share_parent + ":" + existing_gz_path
        if existing_gz_path
        else arctos_share_parent
    )

    # ── MoveIt config ─────────────────────────────────────────────────────────
    moveit_config = (
        MoveItConfigsBuilder("arctos_urdf", package_name="arctos_moveit_config")
        .robot_description(file_path="config/arctos_urdf.gz.urdf.xacro")
        .to_moveit_configs()
    )

    # ── Gazebo Harmonic ───────────────────────────────────────────────────────
    world_file = str(pkg_share / "worlds" / "barista.sdf")
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": f"-r {world_file}"}.items(),
    )

    # ── Robot State Publisher ─────────────────────────────────────────────────
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[
            moveit_config.robot_description,
            {"use_sim_time": True},
        ],
    )

    # ── Spawn robot into Gazebo ───────────────────────────────────────────────
    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        name="spawn_arctos",
        arguments=[
            "-name", "arctos_urdf",
            "-topic", "/robot_description",
            "-x", "0.0", "-y", "0.0", "-z", "0.0",
        ],
        output="screen",
    )

    # ── Clock bridge (Gazebo → ROS2) ─────────────────────────────────────────
    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="clock_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
        output="screen",
    )

    # ── Controller spawners ───────────────────────────────────────────────────
    # Controller manager is started by gz_ros2_control plugin inside Gazebo.
    # Spawners also need use_sim_time so their timeout logic uses sim clock.
    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        name="joint_state_broadcaster_spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager", "/controller_manager",
            "--ros-args", "-p", "use_sim_time:=true",
        ],
        output="screen",
    )

    arm_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        name="arm_controller_spawner",
        arguments=[
            "arctos_arm_controller",
            "--controller-manager", "/controller_manager",
            "--ros-args", "-p", "use_sim_time:=true",
        ],
        output="screen",
    )

    gripper_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        name="gripper_controller_spawner",
        arguments=[
            "arctos_gripper_controller",
            "--controller-manager", "/controller_manager",
            "--ros-args", "-p", "use_sim_time:=true",
        ],
        output="screen",
    )

    delayed_controllers = TimerAction(
        period=5.0,
        actions=[
            joint_state_broadcaster_spawner,
            arm_controller_spawner,
            gripper_controller_spawner,
        ],
    )

    # ── Static TF: world → base_link ─────────────────────────────────────────
    static_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_transform_publisher",
        output="screen",
        arguments=["0", "0", "0", "0", "0", "0", "world", "base_link"],
        parameters=[{"use_sim_time": True}],
    )

    # ── MoveIt move_group ─────────────────────────────────────────────────────
    move_group_params = moveit_config.to_dict()
    move_group_params["use_sim_time"] = True

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        name="move_group",
        output="screen",
        parameters=[move_group_params],
    )

    # ── RViz with MoveIt MotionPlanning plugin ────────────────────────────────
    rviz_config = str(pkg_share / "config" / "moveit.rviz")
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="log",
        arguments=["-d", rviz_config],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.planning_pipelines,
            moveit_config.robot_description_kinematics,
            moveit_config.joint_limits,
            {"use_sim_time": True},
        ],
    )

    # ── Scene object spawner ──────────────────────────────────────────────────
    scene_spawner = Node(
        package="arctos_moveit_config",
        executable="spawn_scene_objects.py",
        name="scene_object_spawner",
        output="screen",
        parameters=[{"use_sim_time": True}],
    )

    return LaunchDescription([
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", gz_resource_path),
        gazebo,
        robot_state_publisher,
        spawn_robot,
        clock_bridge,
        static_tf,
        delayed_controllers,
        move_group,
        rviz_node,
        scene_spawner,
    ])
