"""Attach the TRON2 RGB-D/RGB rig to the simulator scene."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np


DEFAULT_RIG_PATH = Path(__file__).with_name("tron2_camera_rig.json")

# Camera-link axes are +X forward, +Y left, +Z up. MuJoCo's camera
# axes are +X right, +Y up, +Z back. Columns are expressed in the link.
_LINK_FROM_MJ_CAMERA = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
_WRIST_CAMERAS = {"wrist_left", "wrist_right"}


def _vector(config: dict, key: str, label: str) -> list[float]:
    values = config.get(key)
    if not isinstance(values, list) or len(values) != 3 or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in values
    ):
        raise ValueError(f"{label}.{key} requires three finite numbers")
    return values


def _rotation_rpy(rpy: list[float]) -> np.ndarray:
    """Return the URDF roll-pitch-yaw rotation Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, cp, cy = map(math.cos, rpy)
    sr, sp, sy = map(math.sin, rpy)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def load_camera_rig(
    scene_path: str | Path,
    rig_path: str | Path = DEFAULT_RIG_PATH,
) -> tuple[mujoco.MjModel, dict[str, tuple[str, ...]]]:
    """Compile the scene with robot-mounted cameras and return the policy modalities.

    Camera and housing poses in the rig are relative to their named parent body.
    Timing, renders and observation policy are managed by the caller.
    """
    path = Path(rig_path)
    rig = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rig, dict) or rig.get("version") != 1 or not isinstance(rig.get("cameras"), dict):
        raise ValueError(f"Invalid TRON2 camera rig version or camera mapping in {path}")
    near_clip = rig.get("near_clip_m")
    if near_clip is not None and (
        type(near_clip) not in (int, float) or not math.isfinite(near_clip) or near_clip <= 0
    ):
        raise ValueError("near_clip_m must be a finite positive distance")

    spec = mujoco.MjSpec.from_file(str(scene_path))
    policy_modalities = {}
    for name, camera in rig["cameras"].items():
        if not isinstance(camera, dict):
            raise ValueError(f"{name} requires a camera configuration")
        phase = camera.get("phase")
        if phase not in ("policy", "provisioned"):
            raise ValueError(f"{name}.phase must be policy or provisioned")
        modalities = camera.get("modalities")
        if modalities not in (["rgb"], ["rgb", "depth"]):
            raise ValueError(f"{name}.modalities must be ['rgb'] or ['rgb', 'depth']")
        parent = camera.get("parent_body")
        body = spec.body(parent) if isinstance(parent, str) else None
        if body is None or body.name == "world":
            raise ValueError(f"Unknown robot parent body {parent!r} for camera {name!r}")
        fovy = camera.get("fovy_deg")
        if type(fovy) not in (int, float) or not 0 < fovy < 180:
            raise ValueError(f"{name}.fovy_deg must be between 0 and 180 degrees")
        xyz = _vector(camera, "xyz_m", name)
        rotation = _rotation_rpy(_vector(camera, "rpy_rad", name)) @ _LINK_FROM_MJ_CAMERA

        existing = spec.camera(name)
        if existing is not None:
            if name != "chest_d435" or existing.parent.name != "world":
                raise ValueError(f"Camera {name!r} already exists in {scene_path}")
            spec.delete(existing)
        body.add_camera(name=name, pos=xyz, xyaxes=rotation[:, :2].T.ravel(), fovy=fovy)
        if phase == "policy":
            policy_modalities[name] = tuple(modalities)

        housing = camera.get("housing_box")
        if housing is not None:
            if name not in _WRIST_CAMERAS or not isinstance(housing, dict):
                raise ValueError(f"{name}.housing_box requires a wrist camera and box configuration")
            label = f"{name}.housing_box"
            center = _vector(housing, "center_m", label)
            halfsize = _vector(housing, "halfsize_m", label)
            if min(halfsize) <= 0:
                raise ValueError(f"{label}.halfsize_m must be positive along every axis")
            axes = _rotation_rpy(_vector(housing, "rpy_rad", label))[:, :2].T.ravel()
            body.add_geom(
                name=f"{name}_housing", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=center, xyaxes=axes, size=halfsize, density=0.0,
                contype=1, conaffinity=1, group=3, rgba=[0.2, 0.2, 0.2, 0.0],
            )

    model = spec.compile()
    if near_clip is not None:
        # MuJoCo expresses camera clipping as a fraction of the scene extent.
        model.vis.map.znear = near_clip / model.stat.extent
    return model, policy_modalities
