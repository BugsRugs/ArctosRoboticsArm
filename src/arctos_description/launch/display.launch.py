"""RViz + robot_state_publisher + joint_state_publisher_gui for the Arctos arm."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory("arctos_description"))
    urdf_path = pkg_share / "urdf" / "arctos.urdf"
    rviz_config = pkg_share / "rviz" / "arctos_display.rviz"
    robot_description = urdf_path.read_text()

    return LaunchDescription(
        [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[{"robot_description": robot_description}],
            ),
            Node(
                package="joint_state_publisher_gui",
                executable="joint_state_publisher_gui",
                name="joint_state_publisher_gui",
                output="screen",
                # Load URDF from file so joints are configured even if topic QoS/name differ.
                arguments=[str(urdf_path)],
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", str(rviz_config)],
            ),
        ]
    )
