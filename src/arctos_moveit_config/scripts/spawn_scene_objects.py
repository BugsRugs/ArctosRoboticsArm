#!/usr/bin/env python3
"""Populates the MoveIt planning scene with barista workspace collision objects.

Two-step population (separated by a short delay) so stale-remove arrives
before add:
  Step 0  (t = 2.0 s)  — remove any stale objects from previous sessions
  Step 1  (t = 2.5 s)  — add all static scene objects

Uses the /apply_planning_scene SERVICE (not the /planning_scene topic).
The topic uses VOLATILE durability — messages sent before move_group's
subscriber connects are silently dropped.  The service call is guaranteed
to be delivered once the service is available.

Scene layout (metres, world origin = arm base_link):
  counter          BOX  2.80×1.60×0.04  centre (0.60,  0.00, −0.02)
  espresso_machine BOX  0.34×0.42×0.38  centre (0.62,  0.15,  0.26)  front face x=0.45
  group_head       CYL  r=0.035 h=0.050  centre (0.45,  0.15,  0.27)  vertical Z
  grinder          BOX  0.20×0.25×0.40  centre (0.55, −0.40,  0.20)
  drip_tray        BOX  0.15×0.09×0.02  centre (0.45,  0.15,  0.01)

  portafilter  MoveIt-only (NOT in barista.sdf — manipulated object):
    basket     CYL  r=0.029 h=0.045  at object pose origin (vertical Z)
    handle     BOX  0.035×0.130×0.035  offset −0.094 m in Y from basket centre
    object pose: (0.20, 0.00, 0.0225) — resting on counter, directly in front of arm

  Portafilter attach/detach workflow (used by barista_task_node):
    1. World object at rest pose   → arm approaches, closes gripper
    2. Attach to Gripper_1         → move_group treats it as part of the robot
    3. Carry to group head         → plan/execute with attached object
    4. Detach from Gripper_1       → re-add as world object at group_head_locked_pose
    5. Open gripper, retract       → portafilter stays locked to machine
"""

import threading
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive


# Objects cleaned up on every startup (stale from previous sessions or demos).
_STALE_IDS = [
    "obstacle_pole",
    "counter",
    "espresso_machine",
    "group_head",
    "grinder",
    "drip_tray",
    "portafilter",
]


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _box_primitive(sx: float, sy: float, sz: float) -> SolidPrimitive:
    p = SolidPrimitive()
    p.type = SolidPrimitive.BOX
    p.dimensions = [sx, sy, sz]
    return p


def _cylinder_primitive(height: float, radius: float) -> SolidPrimitive:
    """Cylinder with its axis along Z (MoveIt convention)."""
    p = SolidPrimitive()
    p.type = SolidPrimitive.CYLINDER
    p.dimensions = [height, radius]
    return p


def _centre_pose(x: float, y: float, z: float) -> Pose:
    pose = Pose()
    pose.position.x = x
    pose.position.y = y
    pose.position.z = z
    pose.orientation.w = 1.0
    return pose


def _make_object(
    obj_id: str,
    primitive: SolidPrimitive,
    pose: Pose,
    frame_id: str = "world",
) -> CollisionObject:
    obj = CollisionObject()
    obj.header.frame_id = frame_id
    obj.id = obj_id
    obj.operation = CollisionObject.ADD
    obj.primitives.append(primitive)
    obj.primitive_poses.append(pose)
    return obj


# ── Node ──────────────────────────────────────────────────────────────────────

class SceneObjectSpawner(Node):
    def __init__(self):
        super().__init__("scene_object_spawner")
        self._cli = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        # Run the two-step population in a background thread so we can use
        # simple blocking wait_for_service() + call_async() without any
        # timer/callback complexity.  The main thread spins the executor so
        # service responses are processed normally.
        threading.Thread(target=self._populate, daemon=True).start()

    # ── Blocking service call (runs from background thread) ───────────────────

    def _apply(self, scene: PlanningScene, label: str) -> bool:
        """Send /apply_planning_scene and block until the response arrives.

        Uses threading.Event so the background thread waits while the main
        thread's executor (rclpy.spin) processes the service response.
        Avoids the 'Executor is already spinning' error from calling
        spin_until_future_complete while another thread already spins the node.
        """
        while not self._cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for /apply_planning_scene …")

        req = ApplyPlanningScene.Request()
        req.scene = scene
        future = self._cli.call_async(req)

        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        done.wait(timeout=10.0)

        res = future.result()
        ok = bool(res and res.success)
        if ok:
            self.get_logger().info(f"✓ Planning scene applied: {label}")
        else:
            self.get_logger().warn(
                f"apply_planning_scene success=False for '{label}' (harmless on fresh start)"
            )
        return ok

    # ── Two-step population ───────────────────────────────────────────────────

    def _populate(self):
        """Background thread: wait 2 s, remove stale, wait 0.5 s, add objects."""
        time.sleep(2.0)
        self._apply(self._remove_scene(), f"remove stale {_STALE_IDS}")
        time.sleep(0.5)
        self._apply(self._add_scene(), "counter, espresso_machine, group_head, grinder, drip_tray, portafilter")

    @staticmethod
    def _remove_scene() -> PlanningScene:
        scene = PlanningScene()
        scene.is_diff = True
        for obj_id in _STALE_IDS:
            obj = CollisionObject()
            obj.header.frame_id = "world"
            obj.id = obj_id
            obj.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(obj)
        return scene

    def _add_scene(self) -> PlanningScene:
        scene = PlanningScene()
        scene.is_diff = True

        # ── Counter surface ───────────────────────────────────────────────────
        # 2800×1600×40 mm hardwood top (full barista bar section).
        scene.world.collision_objects.append(
            _make_object(
                "counter",
                _box_primitive(2.80, 1.60, 0.04),
                _centre_pose(0.60, 0.00, -0.02),
            )
        )

        # ── Espresso machine body ─────────────────────────────────────────────
        # 340×420×380 mm.  Front face at x=0.45 — 450 mm reach from arm base.
        scene.world.collision_objects.append(
            _make_object(
                "espresso_machine",
                _box_primitive(0.34, 0.42, 0.38),
                _centre_pose(0.62, 0.15, 0.26),
            )
        )

        # ── E61 group head collar ─────────────────────────────────────────────
        # Vertical cylinder (Z-axis), r=35 mm, h=50 mm, centre at (0.45, 0.15, 0.27).
        scene.world.collision_objects.append(
            _make_object(
                "group_head",
                _cylinder_primitive(0.050, 0.035),
                _centre_pose(0.45, 0.15, 0.27),
            )
        )

        # ── Coffee grinder ────────────────────────────────────────────────────
        # 200×250×400 mm.  Left of machine (−Y side).  Dose chute (top) at z=0.40.
        scene.world.collision_objects.append(
            _make_object(
                "grinder",
                _box_primitive(0.20, 0.25, 0.40),
                _centre_pose(0.55, -0.40, 0.20),
            )
        )

        # ── Drip tray ─────────────────────────────────────────────────────────
        # 150×90×20 mm stainless tray directly under the group head.
        scene.world.collision_objects.append(
            _make_object(
                "drip_tray",
                _box_primitive(0.15, 0.09, 0.02),
                _centre_pose(0.45, 0.15, 0.01),
            )
        )

        # ── Portafilter (MoveIt-only — not in barista.sdf) ────────────────────
        # Two-primitive compound shape: E61 58 mm basket + handle.
        # Object anchor = basket centre (0.20, 0.00, 0.0225 m above counter).
        pf = CollisionObject()
        pf.header.frame_id = "world"
        pf.id = "portafilter"
        pf.operation = CollisionObject.ADD
        pf.pose.position.x = 0.20
        pf.pose.position.y = 0.00
        pf.pose.position.z = 0.0225
        pf.pose.orientation.w = 1.0

        basket = _cylinder_primitive(0.045, 0.029)
        basket_pose = Pose()
        basket_pose.orientation.w = 1.0
        pf.primitives.append(basket)
        pf.primitive_poses.append(basket_pose)

        handle = _box_primitive(0.035, 0.130, 0.035)
        handle_pose = Pose()
        handle_pose.position.y = -0.094
        handle_pose.orientation.w = 1.0
        pf.primitives.append(handle)
        pf.primitive_poses.append(handle_pose)

        scene.world.collision_objects.append(pf)

        return scene


def main():
    rclpy.init()
    node = SceneObjectSpawner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
