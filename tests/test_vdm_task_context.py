from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from capx.envs import trial
from capx.utils.launch_utils import _get_vdm_task_context


@pytest.mark.parametrize(
    "code_instruction",
    [
        "Write ONLY executable Python code (no code fences). Import numpy if needed.",
        "You may write python code comments for reasoning but ONLY write the "
        "executable Python code and do not write it in code fences.",
    ],
)
def test_vdm_context_keeps_task_and_api_reference(code_instruction):
    task = "Goal: stack the red cube on the green cube.\nRelease it gently."
    api_reference = "\nAPIs:\nopen_gripper(): release the held object.\n"
    prompt = f"{task}\n{code_instruction}{api_reference}"

    assert _get_vdm_task_context(prompt) == f"{task}\n{api_reference}"


def test_vdm_context_keeps_custom_prompt_without_code_instruction():
    prompt = "Stack the cubes.\n\nOnly move the red cube."
    assert _get_vdm_task_context(prompt) == prompt


def test_cli_uses_filtered_context_without_changing_the_code_prompt(monkeypatch):
    task = "Goal: open the drawer."
    prompt = f"{task}\nWrite ONLY executable Python code (no code fences)."
    obs = {"full_prompt": [{"role": "user", "content": [{"type": "text", "text": prompt}]}]}
    env = SimpleNamespace(render=lambda: None)
    model = next(iter(trial.VLM_MODELS))
    args = SimpleNamespace(model=model, debug=False)
    query = Mock(side_effect=[
        {"content": "The drawer is closed."},
        {"content": "The drawer is now open."},
    ])
    monkeypatch.setattr(trial, "_get_visual_feedback", lambda env: ("initial-frame", None))
    monkeypatch.setattr(trial, "_query_model", query)

    _, frames, context = trial._capture_initial_visual_feedback(
        env, obs, {"use_visual_feedback": False, "use_img_differencing": True}, args, args,
    )
    trial._get_visual_differencing_feedback(args, context, [*frames, "current-frame"])
    assert query.call_count == 2
    for call in query.call_args_list:
        vdm_prompt = call.args[1]
        assert vdm_prompt[-1]["content"][0]["text"].strip() == task

    code_prompt = obs["full_prompt"][0]["content"][0]["text"]
    assert code_prompt == (
        f"{prompt}\n\nThe initial state of the environment is described as follows:\n"
        "The drawer is closed."
    )


def test_builtin_cube_stack_prompt_keeps_goal_and_rules():
    from capx.envs.tasks.franka.franka_pick_place import PROMPT

    context = _get_vdm_task_context(PROMPT)
    assert "only executable python" not in context.lower()
    assert "Goal:" in context
    assert "place_z =" in context
    assert _get_vdm_task_context(context) == context


def test_api_reference_is_not_filtered_like_task_instructions():
    reference = "\nAPIs:\nWrite ONLY executable Python code in the callback.\n"
    prompt = "Lift the cube.\nWrite ONLY executable Python code." + reference
    assert _get_vdm_task_context(prompt) == "Lift the cube.\n" + reference
