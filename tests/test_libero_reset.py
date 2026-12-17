from unittest.mock import Mock, call

import pytest

from capx.integrations.libero import LiberoHandle


@pytest.mark.parametrize("trial, expected", [(None, "a"), (1, "a"), (2, "b"), (3, "a")])
def test_reset_applies_trial_state_once_after_reset(trial, expected):
    env = Mock()
    handle = LiberoHandle(env, "suite", 0, "goal", ["a", "b"])
    for _ in range(2):
        env.reset_mock()
        obs, info = handle.reset(seed=trial, trial_id=trial)
        assert env.mock_calls == [call.seed(trial), call.reset(), call.set_init_state(expected)]
        assert obs is env.set_init_state.return_value
        assert info == {}


@pytest.mark.parametrize("states", [None, []])
def test_reset_without_saved_states(states):
    env = Mock()
    handle = LiberoHandle(env, "suite", 0, "goal", states)
    obs, _ = handle.reset(seed=1, trial_id=1)
    assert obs is env.reset.return_value
    env.set_init_state.assert_not_called()
