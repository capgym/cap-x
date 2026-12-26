from functools import partial
from pathlib import Path

import pytest

from capx.utils.parallel_eval import run_parallel_with_setup


def _setup(failure_marker: Path | None = None) -> None:
    if failure_marker is not None:
        # Only the first worker to create the file fails.
        try:
            failure_marker.touch(exist_ok=False)
        except FileExistsError:
            return
    raise RuntimeError("scene unavailable")


def _trial(state: None, trial_id: int) -> int:
    if trial_id == 48:
        raise ValueError("trial failed")
    return trial_id


@pytest.mark.timeout(30)
def test_setup_failure_does_not_consume_a_trial(tmp_path):
    results = run_parallel_with_setup(
        range(47, 54),
        num_workers=2,
        setup_fn=partial(_setup, tmp_path / "failed"),
        trial_fn=_trial,
    )

    # The trial that raised is excluded, but every other result must arrive.
    assert sorted(results) == [47, 49, 50, 51, 52, 53]


@pytest.mark.timeout(30)
def test_all_workers_fail_during_setup():
    with pytest.raises(RuntimeError, match="scene unavailable"):
        run_parallel_with_setup([52, 53], num_workers=2, setup_fn=_setup, trial_fn=_trial)
