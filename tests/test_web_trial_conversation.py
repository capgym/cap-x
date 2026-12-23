from copy import deepcopy

from capx.web.async_trial_runner import _build_web_followup


def test_followups_retain_resolved_goal_prior_feedback_and_assistant_reply():
    initial = [
        {"role": "system", "content": "Control the robot."},
        {"role": "user", "content": [{"type": "text", "text": "Goal: open the microwave."}]},
        {"role": "assistant", "content": "close_gripper()"},
    ]
    first_turn = _build_web_followup(initial, "User feedback: use the handle.", None, "The door is closed.")
    first_snapshot = deepcopy(first_turn)
    history = [*first_turn, {"role": "assistant", "content": "REGENERATE\nopen_gripper()"}]
    second_turn = _build_web_followup(history, "Execution stdout: no errors.", "frame", "The door is open.")

    assert first_turn == first_snapshot
    assert second_turn[:-1] == history
    assert [message["role"] for message in second_turn] == [
        "system", "user", "assistant", "user", "assistant", "user",
    ]
    assert "Goal: open the microwave." in str(second_turn)
    assert "use the handle" in str(second_turn)
    assert "The door is closed." in str(second_turn)
    assert "The door is open." in str(second_turn[-1])
    assert "frame" in str(second_turn[-1])
