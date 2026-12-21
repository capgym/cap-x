from types import SimpleNamespace

from capx.envs.tasks.base import CodeExecEnvConfig
from capx.envs.tasks.franka.franka_libero_env import FrankaLiberoCodeEnv
from capx.utils.launch_utils import _build_multi_turn_decision_prompt


def test_libero_goal_survives_steps_without_changing_the_next_trial():
    handle = SimpleNamespace(task_language="place the bowl on the plate")
    simulator = SimpleNamespace(
        handle=handle,
        reset=lambda **kwargs: ({}, {}),
        get_observation=dict,
        compute_reward=lambda: 0.0,
    )
    config = CodeExecEnvConfig(
        low_level=simulator, apis=[], prompt="Goal: {libero_environment_goal}"
    )
    env = FrankaLiberoCodeEnv(config)

    initial, _ = env.reset()
    for _ in range(2):
        obs, *_ = env.step("pass")
        follow_up = _build_multi_turn_decision_prompt(obs, "Executed: pass")
        assert follow_up[-1]["content"][0]["text"].startswith("Goal: place the bowl on the plate")

    handle.task_language = "open the drawer"
    next_trial, _ = env.reset()
    assert next_trial["full_prompt"][-1]["content"][0]["text"].startswith("Goal: open the drawer")
    assert initial["full_prompt"][-1]["content"][0]["text"].startswith("Goal: place the bowl")
