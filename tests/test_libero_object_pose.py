"""Regression tests for numbered LIBERO object names without loading a scene."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("libero")

from capx.envs.simulators.libero import FrankaLiberoEnv
from capx.integrations.franka.libero_privileged import FrankaLiberoPrivilegedApi


@pytest.fixture
def api() -> FrankaLiberoPrivilegedApi:
    """Expose two butter instances and an identity robot frame to the real pose methods."""
    names = ["robot0_base", "butter_1_main", "butter_2_main"]
    xyz = np.array([[0.0, 0.0, 0.0], [0.6, 0.2, 0.0], [0.5, 0.1, 0.0]])
    wxyz = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    model = SimpleNamespace(
        nbody=len(names), body_id2name=names.__getitem__, body_name2id=names.index
    )
    sim = SimpleNamespace(model=model, data=SimpleNamespace(xpos=xyz, xquat=wxyz))
    env = object.__new__(FrankaLiberoEnv)
    env.handle = SimpleNamespace(env=SimpleNamespace(sim=sim))
    env.base_link_idx = 0
    env._current_obs = {
        "butter_1_pos": xyz[1],
        "butter_1_quat": wxyz[1, [1, 2, 3, 0]],
        "butter_2_pos": xyz[2],
        "butter_2_quat": wxyz[2, [1, 2, 3, 0]],
    }
    public = object.__new__(FrankaLiberoPrivilegedApi)
    public._env = env
    return public


def test_listed_instance_round_trips(api: FrankaLiberoPrivilegedApi) -> None:
    """A numbered key must keep its own position and orientation."""
    listed = api.get_all_object_poses()["butter_2"]
    position, rotation = api.get_object_pose("butter_2")
    np.testing.assert_allclose(position, listed[0])
    np.testing.assert_allclose(rotation, listed[1])


def test_grasp_uses_named_instance(api: FrankaLiberoPrivilegedApi) -> None:
    """The grasp sampler uses the requested center and its usual downward orientation."""
    position, rotation = api.sample_grasp_pose("butter_2")
    np.testing.assert_allclose(position, [0.5, 0.1, 0.0])
    np.testing.assert_allclose(rotation, [0, 1, 0, 0])


@pytest.mark.parametrize("label", ["butter", "butter_1", "butt"])
def test_first_instance_and_partial_names(api: FrankaLiberoPrivilegedApi, label: str) -> None:
    """Preserve unnumbered, first-instance and partial-name lookup."""
    position, _ = api.get_object_pose(label)
    np.testing.assert_allclose(position, [0.6, 0.2, 0.0])


def test_unknown_name(api: FrankaLiberoPrivilegedApi) -> None:
    """A missing object still raises the original lookup error."""
    with pytest.raises(KeyError):
        api.get_object_pose("missing")
