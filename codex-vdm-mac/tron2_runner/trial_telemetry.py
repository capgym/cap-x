"""Measure contact and cube motion without adding a policy input or changing control."""

from functools import wraps
import json
import math
import os
import time

import mujoco
import numpy as np


class _TableContactMeasurements:
    """Accumulate the positive normal load per left-arm link on each sampled step."""

    def __init__(self, model):
        self.model = model
        body_type = mujoco.mjtObj.mjOBJ_BODY
        self.table_id = mujoco.mj_name2id(model, body_type, "table")
        arm_root_id = mujoco.mj_name2id(model, body_type, "proximal_pitch_L_Link")
        self.available = self.table_id >= 0 and arm_root_id >= 0
        self.arm_bodies = set()
        if self.available:
            self.arm_bodies.add(arm_root_id)
            for body in range(arm_root_id + 1, model.nbody):
                if model.body_parentid[body] in self.arm_bodies:
                    self.arm_bodies.add(body)
        self.force = np.empty(6)
        self.summary: dict[int, tuple[float, int]] = {}

    def sample(self, data):
        if not self.available:
            return False

        body_loads: dict[int, float] = {}
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0 or contact.geom1 < 0 or contact.geom2 < 0:
                continue
            first, second = self.model.geom_bodyid[contact.geom]
            if first != self.table_id and second != self.table_id:
                continue
            arm_body = second if first == self.table_id else first
            if arm_body not in self.arm_bodies:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.force)
            normal_force_n = float(self.force[0])
            if normal_force_n > 0.0:
                body_loads[arm_body] = body_loads.get(arm_body, 0.0) + normal_force_n

        for body, load in body_loads.items():
            peak_load, loaded_steps = self.summary.get(body, (0.0, 0))
            self.summary[body] = max(peak_load, load), loaded_steps + 1
        return bool(body_loads)


def record_trial(run):
    @wraps(run)
    def wrapped(env, trial, seed, launch, config, multi_turn_prompt, output):
        low = env.low_level_env
        measurements = _TableContactMeasurements(low.model)
        first_xyz = None
        close_time = None
        max_square_displacement = 0.0
        samples = contact_samples = 0
        reset = low.reset
        set_gripper = low.set_gripper
        step_hook = low._physics_step_hook
        task = os.environ.get("CAPX_TRON2_TASK", "cube-lift")

        def record_reset(*args, **kwargs):
            nonlocal first_xyz
            result = reset(*args, **kwargs)
            with low._physics_lock:
                first_xyz = low._cube_init_world.tolist()
            return result

        def record_gripper(side, open_fraction, *args, **kwargs):
            nonlocal close_time
            if side == "left" and open_fraction < 0.5:
                with low._physics_lock:
                    if close_time is None:
                        close_time = float(low._motor_data.time)
            return set_gripper(side, open_fraction, *args, **kwargs)

        def record_sample(data):
            nonlocal max_square_displacement, samples, contact_samples
            step_hook(data)
            if first_xyz is None:
                return
            samples += 1
            contact_samples += int(measurements.sample(data))
            if close_time is None:
                x, y, z = data.xpos[low._cube_id]
                squared = (x - first_xyz[0]) ** 2 + (y - first_xyz[1]) ** 2 + (z - first_xyz[2]) ** 2
                max_square_displacement = max(max_square_displacement, squared)

        with low._physics_lock:
            low.reset = record_reset
            low.set_gripper = record_gripper
            low._physics_step_hook = record_sample
        started = time.monotonic()
        try:
            row = run(env, trial, seed, launch, config, multi_turn_prompt, output)
        finally:
            with low._physics_lock:
                low.reset = reset
                low.set_gripper = set_gripper
                low._physics_step_hook = step_hook
                cube_xyz = low._motor_data.xpos[low._cube_id].tolist()
                loads = measurements.summary.copy()
                placement = (
                    low.placement_metrics_locked(low._motor_data)
                    if task == "cube-stack" and first_xyz is not None else {}
                )

        dt = float(low.model.opt.timestep)
        stats = {
            "task": task,
            "prompt_variant": os.environ["CAPX_PROMPT_VARIANT"],
            "episode_wall_sec": time.monotonic() - started,
            "initial_cube_world_m": first_xyz,
            "final_cube_world_m": cube_xyz if first_xyz is not None else None,
            "final_lift_cm": 100 * (cube_xyz[2] - first_xyz[2]) if first_xyz is not None else None,
            "table_contact_measurement_available": measurements.available,
            "table_peak_normal_n": max((peak for peak, _ in loads.values()), default=0.0),
            "table_contact_duration_sim_s": contact_samples * dt,
            "table_links": {
                low.model.body(body).name: {"peak_normal_n": peak, "loaded_sim_s": count * dt}
                for body, (peak, count) in loads.items()
            },
            "first_close_sim_s": close_time,
            "max_cube_displacement_preclose_mm": 1000 * math.sqrt(max_square_displacement),
            "physics_samples": samples,
            **placement,
        }
        (output / "physical_metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        row.update(stats)
        return row

    return wrapped
