#!/usr/bin/env python3
"""Populates the MoveIt planning scene with barista workspace collision objects.

Publishes in two steps (separated by a short timer) so that remove operations
are applied before the corresponding add operations arrive:
  Step 0  (t = 2.0 s)  — remove any stale objects from previous sessions
  Step 1  (t = 2.5 s)  — add all static scene objects

All geometry matches barista.sdf exactly.  Frame: "world".

Scene layout (metres, world origin = arm base_link):
  counter         BOX  1.20×0.60×0.04  centre (0.30, 0.00, −0.02)
  espresso_machine BOX 0.34×0.42×0.38  centre (0.45, 0.15,  0.19)
  group_head      CYL  r=0.035 h=0.050  centre (0.24, 0.15,  0.12)  vertical Z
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
        # 1200×600×40 mm hardwood top.  Top face at z=0; arm base sits here.
        scene.world.collision_objects.append(
            _make_object(
                "counter",
                _box_primitive(1.20, 0.60, 0.04),
                _centre_pose(0.30, 0.00, -0.02),
            )
        )

        # ── Espresso machine body ─────────────────────────────────────────────
        # 340×420×380 mm.  Sits on counter (z=0).  Front face at x=0.24.
        scene.world.collision_objects.append(
            _make_object(
                "espresso_machine",
                _box_primitive(0.34, 0.42, 0.38),
                _centre_pose(0.45, 0.15, 0.19),
            )
        )

        # ── E61 group head collar ─────────────────────────────────────────────
        # Vertical cylinder (Z-axis), r=35 mm, h=50 mm.
        # Centre at machine front face (x=0.24), 120 mm above counter.
        # This named object serves as the reference frame for portafilter
        # attach/detach operations in barista_task_node.
        scene.world.collision_objects.append(
            _make_object(
                "group_head",
                _cylinder_primitive(0.050, 0.035),
                _centre_pose(0.24, 0.15, 0.12),
            )
        )

        self._pub.publish(scene)
        self.get_logger().info(
            "Planning scene populated: counter, espresso_machine, group_head"
        )


def main():
    rclpy.init()
    node = SceneObjectSpawner()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
