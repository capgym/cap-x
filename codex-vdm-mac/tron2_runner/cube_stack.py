"""Adapt the CaP-X Cube Stack objective to the TRON2 tabletop scene."""

from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import mujoco
import numpy as np

from capx.envs.simulators.tron2_cube_lift import (
    GRIPPER_OPEN_RAD,
    Tron2CubeLiftLowLevel,
    _DEFAULT_XML,
)


_GREEN_CUBE_XY_M = (0.56, 0.27)
_GREEN_HALF_WIDTH_M = 0.03
_SETTLE_SEC = 0.12
_MAX_SETTLED_LINEAR_SPEED_M_S = 0.04
_MAX_SETTLED_ANGULAR_SPEED_RAD_S = 0.6


def _write_stack_scene(directory: Path) -> Path:
    xml_dir = directory / "xml"
    xml_dir.mkdir()
    (directory / "meshes").symlink_to(_DEFAULT_XML.parent.parent / "meshes", target_is_directory=True)
    (xml_dir / "robot_grasper.xml").symlink_to(_DEFAULT_XML.with_name("robot_grasper.xml"))
    tree = ElementTree.parse(_DEFAULT_XML)
    world = tree.getroot().find("worldbody")
    table_surface = world.find("./body[@name='table']/site[@name='table_top_site']")
    table_height = float(table_surface.attrib["pos"].split()[2])
    green_x, green_y = _GREEN_CUBE_XY_M
    green = ElementTree.SubElement(
        world, "body", name="green_cube", pos=f"{green_x} {green_y} {table_height + _GREEN_HALF_WIDTH_M}",
    )
    ElementTree.SubElement(green, "freejoint", name="green_cube_joint")
    ElementTree.SubElement(
        green, "geom", name="green_cube_geom", type="box",
        size=" ".join([str(_GREEN_HALF_WIDTH_M)] * 3), mass="0.138",
        rgba="0.14 0.75 0.21 1", friction="1.5 0.01 0.001", condim="4",
    )
    path = xml_dir / "scene_table_stack.xml"
    tree.write(path, encoding="utf-8")
    return path


class Tron2CubeStackLowLevel(Tron2CubeLiftLowLevel):
    """Leave the red cube resting on the green cube with the left gripper open."""

    def __init__(self, **kwargs):
        with TemporaryDirectory(prefix="tron2-cube-stack-") as directory:
            scene = _write_stack_scene(Path(directory))
            super().__init__(xml_path=scene, **kwargs)
        self._stack_red_geom = self.model.geom("red_cube_geom").id
        self._stack_green_geom = self.model.geom("green_cube_geom").id
        self._stack_table_geom = self.model.geom("table_top").id
        self._stack_red_dof = int(self.model.jnt_dofadr[self._cube_jnt_id])
        self._stack_green_dof = int(self.model.joint("green_cube_joint").dofadr[0])
        self._stack_tracking = False
        self._stack_settled_since_s = None

    def _physics_step_hook(self, data):
        super()._physics_step_hook(data)
        self._sample_stack_locked(data)

    def _reset_cube(self, data):
        super()._reset_cube(data)
        joint = self.model.joint("green_cube_joint")
        qpos, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        data.qpos[qpos:qpos + 7] = self.model.qpos0[qpos:qpos + 7]
        data.qvel[dof:dof + 6] = 0

    def reset(self, *, seed=None, options=None):
        with self._physics_lock:
            self._stack_tracking = False
            self._stack_settled_since_s = None
        result = super().reset(seed=seed, options=options)
        with self._physics_lock:
            self._stack_tracking = True
        return result

    def _stack_contacts_locked(self, data):
        red, green, table = self._stack_red_geom, self._stack_green_geom, self._stack_table_geom
        red_supported = green_supported = False
        red_free = True
        for contact in data.contact:
            if contact.efc_address < 0:
                continue
            first, second = contact.geom1, contact.geom2
            if red in (first, second):
                if green in (first, second):
                    normal_z = contact.frame[2] if first == green else -contact.frame[2]
                    red_supported = red_supported or normal_z > 0.5
                else:
                    red_free = False
            if green in (first, second) and table in (first, second):
                green_supported = True
        return bool(red_supported and green_supported), red_free

    def _gripper_open_locked(self, data):
        measured_drive_rad = float(data.qpos[self._grip_drv_l[0]])
        return self._grip_l >= 0.90 * GRIPPER_OPEN_RAD and measured_drive_rad >= 0.85 * GRIPPER_OPEN_RAD

    def _stack_slow_locked(self, data):
        for dof in (self._stack_red_dof, self._stack_green_dof):
            if np.linalg.norm(data.qvel[dof:dof + 3]) > _MAX_SETTLED_LINEAR_SPEED_M_S:
                return False
            if np.linalg.norm(data.qvel[dof + 3:dof + 6]) > _MAX_SETTLED_ANGULAR_SPEED_RAD_S:
                return False
        return True

    def _sample_stack_locked(self, data):
        if not self._stack_tracking:
            return
        red = data.geom_xpos[self._stack_red_geom]
        green = data.geom_xpos[self._stack_green_geom]
        supported, free = (False, False)
        if red[2] > green[2] and self._gripper_open_locked(data):
            supported, free = self._stack_contacts_locked(data)
        if not (supported and free and self._stack_slow_locked(data)):
            self._stack_settled_since_s = None
        elif self._stack_settled_since_s is None:
            self._stack_settled_since_s = float(data.time)

    def _placed_locked(self, data):
        return (
            self._stack_settled_since_s is not None
            and float(data.time) - self._stack_settled_since_s >= _SETTLE_SEC
        )

    def placement_metrics_locked(self, data):
        """Return evaluator-only placement metrics under the physics lock."""
        red = data.geom_xpos[self._stack_red_geom]
        green = data.geom_xpos[self._stack_green_geom]
        supported, free = self._stack_contacts_locked(data)
        return {
            "placement_target_world_m": green.tolist(),
            "placement_error_mm": 1000 * float(np.linalg.norm(red[:2] - green[:2])),
            "placement_supported": supported,
            "placement_released": free and self._gripper_open_locked(data),
            "cube_placed": self._placed_locked(data),
        }

    def task_completed(self):
        with self._physics_lock:
            return self._placed_locked(self._motor_data)

    def compute_reward(self):
        return float(self.task_completed())
