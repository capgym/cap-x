from types import SimpleNamespace

import numpy as np
import pytest

from capx.envs.tasks.base import CodeExecEnvConfig, CodeExecutionEnvBase
from capx.integrations.franka import control_reduced, handover_reduced


@pytest.fixture
def raw_observation():
    camera = {
        "images": {
            "rgb": np.zeros((3, 4, 3), dtype=np.uint8),
            "depth": np.ones((3, 4, 1), dtype=np.float32),
            "segmentation": np.zeros((3, 4), dtype=np.int32),
        },
        "intrinsics": np.eye(3),
        "pose_mat": np.eye(4),
        "pose": np.zeros(7),
        "object_labels": {1: "red cube"},
    }
    return {
        "robot0_robotview": camera,
        "agentview": camera,
        "robot0_cartesian_pos": np.zeros(7),
        "robot1_cartesian_pos": np.zeros(7),
        "cube_poses": {"primary": np.zeros(7)},
        "cubeA_pos": np.zeros(3),
        "object-state": np.zeros(14),
        "pot_poses": {"pot": np.zeros(7)},
        "nut_poses": {"square_nut": np.zeros(7)},
        "hammer_poses": {"hammer": np.zeros(7)},
    }


@pytest.mark.parametrize("api_name,depth_shape", [
    ("FrankaControlApiReduced", (3, 4)),
    ("FrankaControlApiReducedExampleless", (3, 4)),
    ("FrankaControlApiReducedSkillLibrary", (3, 4)),
    ("FrankaTwoArmLiftApiReduced", (3, 4)),
    ("FrankaHandoverApiReduced", (3, 4, 1)),
    ("FrankaHandoverApiReducedExampleless", (3, 4, 1)),
])
def test_generated_code_only_receives_public_observation(
    monkeypatch, raw_observation, api_name, depth_shape
):
    low_level = SimpleNamespace(
        get_observation=lambda: raw_observation.copy(),
        reset=lambda **kwargs: (raw_observation.copy(), {}),
    )
    monkeypatch.setattr(CodeExecutionEnvBase, "_build_low_level", lambda *args: low_level)
    for module in (control_reduced, handover_reduced):
        monkeypatch.setattr(module, "init_owlvit", lambda **kwargs: None)
        monkeypatch.setattr(module, "init_sam2", lambda **kwargs: None)
    env = CodeExecutionEnvBase(CodeExecEnvConfig(low_level="fixture", apis=[api_name]))
    env.reset(seed=1)

    result = env._exec_user_code(
        "assert 'env' not in globals() and 'APIS' not in globals()\n"
        "RESULT = (get_observation(), obs, INPUTS)"
    )
    assert result["ok"], result["stderr"]
    tool_obs, current_obs, initial_obs = result["result"]
    public_keys = {"robot0_robotview", "agentview", "robot0_cartesian_pos", "robot1_cartesian_pos"}
    assert set(tool_obs) == public_keys
    for observation in (current_obs, initial_obs):
        assert set(observation) == public_keys | {"full_prompt"}
    for observation in (tool_obs, current_obs, initial_obs):
        for name in ("robot0_robotview", "agentview"):
            camera = observation[name]
            assert set(camera) == {"images", "intrinsics", "pose_mat", "pose"}
            assert set(camera["images"]) == {"rgb", "depth"}
            assert camera["images"]["depth"].shape == depth_shape
            np.testing.assert_array_equal(camera["images"]["rgb"], raw_observation[name]["images"]["rgb"])
            np.testing.assert_array_equal(camera["pose_mat"], raw_observation[name]["pose_mat"])

    assert "cube_poses" in low_level.get_observation()
    assert raw_observation["agentview"]["images"]["depth"].shape == (3, 4, 1)


def test_privileged_execution_retains_ground_truth(monkeypatch, raw_observation):
    low_level = SimpleNamespace(
        get_observation=lambda: raw_observation.copy(),
        reset=lambda **kwargs: (raw_observation.copy(), {}),
    )
    monkeypatch.setattr(CodeExecutionEnvBase, "_build_low_level", lambda *args: low_level)
    env = CodeExecutionEnvBase(CodeExecEnvConfig(
        low_level="fixture", apis=["FrankaControlPrivilegedApi"], privileged=True,
    ))
    env.reset(seed=1)

    result = env._exec_user_code(
        "RESULT = (obs['cube_poses'], INPUTS['cube_poses'], get_object_pose('red cube'))"
    )

    assert result["ok"], result["stderr"]
    current, initial, pose = result["result"]
    np.testing.assert_array_equal(current["primary"], initial["primary"])
    np.testing.assert_array_equal(pose[0], current["primary"][:3])
