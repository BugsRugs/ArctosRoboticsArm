#!/usr/bin/env python3
"""Populates the MoveIt planning scene with barista workspace collision objects.

Publishes in two steps (separated by a short timer) so that remove operations
are applied before the corresponding add operations arrive:
  Step 0  (t = 2.0 s)  — remove any stale objects from previous sessions
  Step 1  (t = 2.5 s)  — add all static scene objects

All static geometry matches barista.sdf exactly.  Frame: "world".

Scene layout (metres, world origin = arm base_link):
  counter          BOX  2.80×1.60×0.04  centre (0.60,  0.00, −0.02)  arm centred, 0.80m behind
  espresso_machine BOX  0.34×0.42×0.38  centre (0.62,  0.15,  0.26)  front face x=0.45
  group_head       CYL  r=0.035 h=0.050  centre (0.45,  0.15,  0.27)  vertical Z
  grinder          BOX  0.20×0.25×0.40  centre (0.55, −0.40,  0.20)  left, clear of arm
  drip_tray        BOX  0.15×0.09×0.02  centre (0.45,  0.15,  0.01)  under group head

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

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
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
        self._pub = self.create_publisher(PlanningScene, "/planning_scene", 10)
        self._step = 0
        # Step 0 fires after 2 s (move_group needs time to start accepting scene updates)
        self._timer = self.create_timer(2.0, self._tick)

    # ── Timer callbacks ───────────────────────────────────────────────────────

    def _tick(self):
        self._timer.cancel()
        if self._step == 0:
            self._remove_stale()
            self._step = 1
            self._timer = self.create_timer(0.5, self._tick)
        elif self._step == 1:
            self._add_scene_objects()

    def _remove_stale(self):
        scene = PlanningScene()
        scene.is_diff = True
        stamp = self.get_clock().now().to_msg()
        for obj_id in _STALE_IDS:
            obj = CollisionObject()
            obj.header.frame_id = "world"
            obj.header.stamp = stamp
            obj.id = obj_id
            obj.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(obj)
        self._pub.publish(scene)
        self.get_logger().info(f"Planning scene: removed stale objects {_STALE_IDS}")

    def _add_scene_objects(self):
        scene = PlanningScene()
        scene.is_diff = True

        # ── Counter surface ───────────────────────────────────────────────────
        # 2800×1600×40 mm hardwood top (full barista bar section).
        # Arm at (0,0) is 0.80 m from back edge, centred in Y (0.80 m each side).
        scene.world.collision_objects.append(
            _make_object(
                "counter",
                _box_primitive(2.80, 1.60, 0.04),
                _centre_pose(0.60, 0.00, -0.02),
            )
        )

        # ── Espresso machine body ─────────────────────────────────────────────
        # 340×420×380 mm.  Elevated 70 mm on a riser; bottom at z=0.07.
        # Front face at x=0.45 — 450 mm reach from arm base.
        scene.world.collision_objects.append(
            _make_object(
                "espresso_machine",
                _box_primitive(0.34, 0.42, 0.38),
                _centre_pose(0.62, 0.15, 0.26),
            )
        )

        # ── E61 group head collar ─────────────────────────────────────────────
        # Vertical cylinder (Z-axis), r=35 mm, h=50 mm.
        # Centre at machine front face (x=0.45), 270 mm above counter —
        # comfortable working height for the arm.
        # Named object used as portafilter attach/detach reference in barista_task_node.
        scene.world.collision_objects.append(
            _make_object(
                "group_head",
                _cylinder_primitive(0.050, 0.035),
                _centre_pose(0.45, 0.15, 0.27),
            )
        )

        # ── Coffee grinder ────────────────────────────────────────────────────
        # 200×250×400 mm.  Left of machine (−Y side), set back for arm clearance.
        # Bottom at z=0, dose chute (top) at z=0.40.
        scene.world.collision_objects.append(
            _make_object(
                "grinder",
                _box_primitive(0.20, 0.25, 0.40),
                _centre_pose(0.55, -0.40, 0.20),
            )
        )

        # ── Drip tray ─────────────────────────────────────────────────────────
        # 150×90×20 mm stainless tray directly under the group head.
        # Cup sits on tray top (z=0.02) during the pull shot step.
        scene.world.collision_objects.append(
            _make_object(
                "drip_tray",
                _box_primitive(0.15, 0.09, 0.02),
                _centre_pose(0.45, 0.15, 0.01),
            )
        )

        # ── Portafilter (MoveIt-only — not in barista.sdf) ────────────────────
        # Two-primitive compound shape: E61 58mm basket + handle.
        #
        # Object pose: basket centre at rest position on counter (directly in
        # front of the arm for easy pickup).  Primitives are in the object frame.
        #
        # Attach/detach API used by barista_task_node:
        #   pick up  → AttachedCollisionObject ADD, link=Gripper_1
        #   lock     → AttachedCollisionObject REMOVE + CollisionObject ADD at
        #              group_head_locked_pose
        pf = CollisionObject()
        pf.header.frame_id = "world"
        pf.id = "portafilter"
        pf.operation = CollisionObject.ADD

        # Object anchor = basket centre (0.20, 0.00, 0.0225 m above counter)
        pf.pose.position.x = 0.20
        pf.pose.position.y = 0.00
        pf.pose.position.z = 0.0225
        pf.pose.orientation.w = 1.0

        # Primitive 0 — basket: 58 mm diameter, 45 mm tall, vertical (Z-axis)
        basket = _cylinder_primitive(0.045, 0.029)
        basket_pose = Pose()
        basket_pose.orientation.w = 1.0          # at object origin
        pf.primitives.append(basket)
        pf.primitive_poses.append(basket_pose)

        # Primitive 1 — handle: 35 mm dia × 130 mm long, offset −94 mm in Y
        # (basket_radius 29 mm + handle_half_length 65 mm = 94 mm)
        # Pointing toward −Y (away from machine) for clean arm approach.
        handle = _box_primitive(0.035, 0.130, 0.035)
        handle_pose = Pose()
        handle_pose.position.y = -0.094
        handle_pose.orientation.w = 1.0
        pf.primitives.append(handle)
        pf.primitive_poses.append(handle_pose)

        scene.world.collision_objects.append(pf)

        self._pub.publish(scene)
        self.get_logger().info(
            "Planning scene populated: counter, espresso_machine, group_head, "
            "grinder, drip_tray, portafilter"
        )


def main():
    rclpy.init()
    node = SceneObjectSpawner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
