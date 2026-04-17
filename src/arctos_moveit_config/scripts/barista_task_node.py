#!/usr/bin/env python3
"""Barista task node — Phase 4 simple probe plan.

Drives the Arctos end-effector through three "almost-touching" waypoints to
verify that MoveIt2 can plan collision-free paths to each piece of barista
equipment.  This is the seed for the full espresso state machine.

Architecture note — two-step plan/execute:
  /plan_kinematic_path  (service)  — plans from an explicit start state
  /execute_trajectory   (action)   — executes the returned trajectory

This avoids the /move_action start-state consistency check that rejects
requests when the mock hardware's current joint state (leftover from a prior
run) doesn't match the plan's explicit start state.

Waypoint geometry (world frame, +X forward, +Y left, +Z up):
  0. home              — all joints zero (SRDF named state)
  1. portafilter_probe — (0.20,  0.00, 0.07)  2.5 cm above basket top
  2. grinder_probe     — (0.55, -0.40, 0.45)  5 cm above grinder top
  3. group_head_probe  — (0.45,  0.15, 0.22)  2.5 cm below group head

End-effector orientation for all waypoints: gripper pointing downward.
Quaternion (0, 0.7071, 0, 0.7071) = 90° rotation about world Y-axis.

Run alongside demo.launch.py (or gazebo.launch.py):
  ros2 run arctos_moveit_config barista_task_node.py
"""

import json
import math
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    MotionPlanRequest,
    OrientationConstraint,
    PositionConstraint,
    RobotState,
    WorkspaceParameters,
    BoundingVolume,
)
from moveit_msgs.srv import GetMotionPlan
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive


# ---------------------------------------------------------------------------
# Waypoint definitions
# ---------------------------------------------------------------------------

_Q_DOWN = dict(x=0.0, y=0.7071068, z=0.0, w=0.7071068)

# All robot joints in /joint_states order
_ALL_JOINTS = ["jaw1", "jaw2", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
_ARM_JOINTS  = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

WAYPOINTS = [
    {
        "name": "portafilter_probe",
        "desc": "2.5 cm above portafilter basket top",
        "position": (0.20,  0.00, 0.07),
        "orientation": _Q_DOWN,
    },
    {
        "name": "grinder_probe",
        # Closest accessible point above the grinder: front-inner corner.
        # Grinder BOX centre (0.55, -0.40, 0.20), half-extents (0.10, 0.125, 0.20).
        # Front-inner corner ≈ (0.45, -0.275, 0.40 top) → probe at z=0.46.
        # No orientation constraint here — position-only lets KDL find a
        # comfortable joint configuration for this lateral reach.
        "desc": "6 cm above grinder closest corner (position-only goal)",
        "position": (0.45, -0.275, 0.46),
        "orientation": None,  # position-only for grinder
    },
    {
        "name": "group_head_probe",
        "desc": "2.5 cm below group head (approach from below)",
        "position": (0.45,  0.15, 0.22),
        "orientation": _Q_DOWN,
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _log(event: str, **kwargs) -> None:
    record = {"ts": round(time.time(), 3), "event": event, **kwargs}
    print(json.dumps(record), flush=True)


def _current_robot_state(node: "BaristaTaskNode") -> RobotState:
    """Read one /joint_states message and return it as a RobotState.

    Plans from actual hardware state so the JointTrajectoryController
    start-state check passes on execution.
    """
    msg = None

    def _cb(m):
        nonlocal msg
        msg = m

    sub = node.create_subscription(JointState, "/joint_states", _cb, 1)
    deadline = node.get_clock().now().nanoseconds + int(5e9)
    while msg is None and node.get_clock().now().nanoseconds < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)

    rs = RobotState()
    if msg is not None:
        rs.joint_state = msg
        # OMPL's SO(2) state space for continuous joints silently rejects
        # angles outside [-π, π].  Normalise every position before planning.
        rs.joint_state.position = [
            ((v + math.pi) % (2 * math.pi)) - math.pi
            for v in rs.joint_state.position
        ]
    else:
        node.get_logger().warn("No /joint_states received — falling back to all-zeros")
        rs.joint_state.name = list(_ALL_JOINTS)
        rs.joint_state.position = [0.0] * len(_ALL_JOINTS)
    rs.is_diff = False
    return rs


def _base_request(start_state: RobotState) -> MotionPlanRequest:
    req = MotionPlanRequest()
    req.group_name = "arm"
    req.num_planning_attempts = 10
    req.allowed_planning_time = 10.0
    req.max_velocity_scaling_factor = 0.5
    req.max_acceleration_scaling_factor = 0.5
    req.planner_id = "RRTConnectkConfigDefault"
    req.workspace_parameters = WorkspaceParameters()
    req.workspace_parameters.header.frame_id = "base_link"
    req.workspace_parameters.min_corner.x = -2.0
    req.workspace_parameters.min_corner.y = -2.0
    req.workspace_parameters.min_corner.z = -0.5
    req.workspace_parameters.max_corner.x = 2.0
    req.workspace_parameters.max_corner.y = 2.0
    req.workspace_parameters.max_corner.z = 2.0
    req.start_state = start_state
    return req


def _home_request(start: RobotState) -> MotionPlanRequest:
    req = _base_request(start)
    c = Constraints()
    c.name = "home"
    for jn in _ARM_JOINTS:
        jc = JointConstraint()
        jc.joint_name = jn
        jc.position = 0.0
        jc.tolerance_above = 0.01
        jc.tolerance_below = 0.01
        jc.weight = 1.0
        c.joint_constraints.append(jc)
    req.goal_constraints = [c]
    return req


def _pose_request(position: tuple, orientation, start: RobotState) -> MotionPlanRequest:
    """Build a pose goal request.

    orientation: dict with x/y/z/w keys, or None for position-only.
    """
    req = _base_request(start)
    c = Constraints()

    # Position constraint — 1 cm sphere
    pc = PositionConstraint()
    pc.header.frame_id = "world"
    pc.link_name = "Gripper_1"
    pc.target_point_offset.x = 0.0
    pc.target_point_offset.y = 0.0
    pc.target_point_offset.z = 0.0
    bv = BoundingVolume()
    sp = SolidPrimitive()
    sp.type = SolidPrimitive.SPHERE
    sp.dimensions = [0.01]
    bv.primitives = [sp]
    centre = Pose()
    centre.position.x = float(position[0])
    centre.position.y = float(position[1])
    centre.position.z = float(position[2])
    centre.orientation.w = 1.0
    bv.primitive_poses = [centre]
    pc.constraint_region = bv
    pc.weight = 1.0
    c.position_constraints = [pc]

    if orientation is not None:
        # Orientation constraint — 0.4 rad (≈23°) tolerance on all axes
        oc = OrientationConstraint()
        oc.header.frame_id = "world"
        oc.link_name = "Gripper_1"
        oc.orientation.x = float(orientation["x"])
        oc.orientation.y = float(orientation["y"])
        oc.orientation.z = float(orientation["z"])
        oc.orientation.w = float(orientation["w"])
        oc.absolute_x_axis_tolerance = 0.4
        oc.absolute_y_axis_tolerance = 0.4
        oc.absolute_z_axis_tolerance = 0.4
        oc.weight = 1.0
        c.orientation_constraints = [oc]

    req.goal_constraints = [c]
    return req


# ---------------------------------------------------------------------------
# Plan + Execute Node
# ---------------------------------------------------------------------------


class BaristaTaskNode(Node):

    def __init__(self):
        super().__init__("barista_task_node")
        self._plan_client  = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self._exec_client  = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")

    def _wait_services(self, timeout: float = 15.0) -> bool:
        logger = self.get_logger()
        logger.info("Waiting for /plan_kinematic_path …")
        if not self._plan_client.wait_for_service(timeout_sec=timeout):
            logger.error("  /plan_kinematic_path not available")
            return False
        logger.info("Waiting for /execute_trajectory action …")
        if not self._exec_client.wait_for_server(timeout_sec=timeout):
            logger.error("  /execute_trajectory not available")
            return False
        # Give move_group a moment to receive the planning scene from
        # spawn_scene_objects.py after it comes up; without this the first
        # plan returns FAILURE immediately because the scene is empty.
        logger.info("Waiting 4 s for planning scene to populate …")
        deadline = self.get_clock().now().nanoseconds + int(4e9)
        while self.get_clock().now().nanoseconds < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
        return True

    def plan_and_execute(self, plan_req: MotionPlanRequest, label: str) -> bool:
        logger = self.get_logger()

        # ---- 1. Plan --------------------------------------------------------
        srv_req = GetMotionPlan.Request()
        srv_req.motion_plan_request = plan_req
        future = self._plan_client.call_async(srv_req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=30.0)

        if not future.done():
            _log("plan_timeout", label=label)
            logger.error(f"  ✗ {label} planning timed out")
            return False

        plan_resp = future.result().motion_plan_response
        ec = plan_resp.error_code.val
        if ec != MoveItErrorCodes.SUCCESS:
            _log("plan_failed", label=label, error_code=ec)
            logger.error(f"  ✗ {label} planning failed (error_code={ec})")
            return False

        _log("plan_succeeded", label=label,
             planning_time=round(plan_resp.planning_time, 3))
        logger.info(f"  Plan found in {plan_resp.planning_time:.2f}s — executing …")

        # ---- 2. Execute -----------------------------------------------------
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = plan_resp.trajectory
        exec_future = self._exec_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, exec_future, timeout_sec=20.0)

        if not exec_future.done():
            _log("execute_goal_timeout", label=label)
            logger.error(f"  ✗ {label} execute goal timed out")
            return False

        goal_handle = exec_future.result()
        if not goal_handle.accepted:
            _log("execute_rejected", label=label)
            logger.error(f"  ✗ {label} execute goal rejected")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=60.0)

        if not result_future.done():
            _log("execute_result_timeout", label=label)
            logger.error(f"  ✗ {label} execute result timed out")
            return False

        exec_ec = result_future.result().result.error_code.val
        if exec_ec != MoveItErrorCodes.SUCCESS:
            _log("execute_failed", label=label, error_code=exec_ec)
            logger.error(f"  ✗ {label} execution failed (error_code={exec_ec})")
            return False

        _log("execute_succeeded", label=label)
        logger.info(f"  ✓ {label} reached")
        return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    rclpy.init()
    _log("node_starting")
    node = BaristaTaskNode()
    logger = node.get_logger()

    try:
        if not node._wait_services():
            _log("services_unavailable")
            return

        # Step 0 — home (plan from actual current state)
        logger.info("Step 0: moving to home position …")
        start = _current_robot_state(node)
        _log("start_state_read",
             joints=dict(zip(start.joint_state.name, start.joint_state.position)))
        node.plan_and_execute(_home_request(start), "home")

        # Steps 1–3 — probe each waypoint from home (re-read current state
        # after each move so every plan starts exactly where the arm is).
        for i, wp in enumerate(WAYPOINTS, start=1):
            logger.info(f"Step {i}: {wp['name']} — {wp['desc']}")
            start = _current_robot_state(node)
            ok = node.plan_and_execute(
                _pose_request(wp["position"], wp["orientation"], start),
                wp["name"],
            )
            if not ok:
                _log("waypoint_failed", step=i, waypoint=wp["name"])

        _log("probe_run_complete", waypoints_attempted=len(WAYPOINTS))
        logger.info("Probe run complete.")

    except Exception as exc:
        _log("fatal_exception", error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
