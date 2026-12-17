"""Exercise real RGB-D rendering with the Robosuite extra and MUJOCO_GL=egl."""

import numpy as np
import pytest

pytest.importorskip("robosuite")

from capx.envs.simulators.robosuite_cube_lift import FrankaRobosuiteCubeLiftLowLevel
from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel
from capx.envs.simulators.robosuite_cubes_restack import FrankaRobosuiteCubesRestackLowLevel
from capx.envs.simulators.robosuite_spill_wipe import FrankaRobosuiteSpillWipeLowLevel


@pytest.mark.parametrize("env_type", [
    FrankaRobosuiteCubeLiftLowLevel,
    FrankaRobosuiteCubesLowLevel,
    FrankaRobosuiteCubesRestackLowLevel,
    FrankaRobosuiteSpillWipeLowLevel,
])
@pytest.mark.parametrize("record", [False, True])
def test_rgbd_matches_current_scene_after_motion(env_type, record):
    env = env_type(privileged=True, enable_render=True)
    try:
        env.reset(seed=1)
        env.enable_video_capture(record)
        camera = env.save_camera_name
        keys = [f"{camera}_image", f"{camera}_depth"]
        initial = env.get_observation()
        before = {key: initial[key].copy() for key in keys}

        target = env._current_joints.copy()
        target[0] += 0.3
        for _ in range(12):
            env.move_to_joints_non_blocking(target)

        obs = env.get_observation()
        after = {key: obs[key].copy() for key in keys}
        current = env.robosuite_env._get_observations(force_update=True)
        for key in keys:
            assert not np.array_equal(before[key], current[key])
            np.testing.assert_array_equal(after[key], current[key])
        if record:
            frames = env.get_video_frames()
            assert len(frames) > 1
            assert not np.array_equal(frames[0], frames[-1])
        else:
            assert env.get_video_frame_count() == 0
    finally:
        env.robosuite_env.close()
