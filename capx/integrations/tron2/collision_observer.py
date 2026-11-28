"""Feed the original TRON2 collision observer from simulated motor feedback."""

from __future__ import annotations

import math
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np

_RATE_HZ = 300
_MAX_PENDING = 16
_MAX_AGE_S = _MAX_PENDING / _RATE_HZ
_INPUT_HEADER = ",".join(["time_s", *(f"{name}{i}" for name in ("q", "v", "tau") for i in range(16))])
_OUTPUT_HEADER = "time_s,state,edge,hit_left,hit_right,left_force_n,right_force_n"


@dataclass(frozen=True)
class MotorFeedback:
    sequence: int
    sim_time_s: float
    wall_monotonic_s: float
    q: np.ndarray
    v: np.ndarray
    tau: np.ndarray


@dataclass(frozen=True)
class CollisionObservation:
    feedback: MotorFeedback
    state: int
    edge: int
    hit_left: bool
    hit_right: bool
    left_force_n: float
    right_force_n: float


class OfficialCollisionObserver:
    """Run the isolated firmware process without blocking the physics owner."""

    def __init__(self, command: list[str], log_path: str | Path) -> None:
        self._command = tuple(command)
        self._log_path = Path(log_path)
        self._queue: Queue[MotorFeedback] = Queue(maxsize=_MAX_PENDING)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stream_started = threading.Event()
        self._process: subprocess.Popen[str] | None = None
        self._worker: threading.Thread | None = None
        self._feedback: MotorFeedback | None = None
        self._observation: CollisionObservation | None = None
        self._error: str | None = None

    def start(self) -> None:
        if self._process is not None or self._stop.is_set():
            raise RuntimeError("The TRON2 collision observer can only be started once")
        with self._log_path.open("w") as log:
            self._process = subprocess.Popen(
                self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log, text=True, bufsize=1,
            )
        self._worker = threading.Thread(target=self._run, args=(self._process,), daemon=True)
        self._worker.start()
        if not self._stream_started.wait(timeout=5):
            self.close()
            raise TimeoutError("The TRON2 collision observer did not open its stream")
        if (error := self.snapshot()[2]) is not None:
            self.close()
            raise RuntimeError(error)

    def submit(
        self, sim_time_s: float, q: np.ndarray, v: np.ndarray, tau: np.ndarray, sequence: int,
    ) -> None:
        # The motor simulator passes independent arrays from advanced indexing.
        feedback = MotorFeedback(sequence, sim_time_s, time.monotonic(), q, v, tau)
        with self._lock:
            self._feedback = feedback
            if self._error is not None:
                return
            try:
                self._queue.put_nowait(feedback)
            except Full:
                self._error = "The TRON2 collision observer fell behind motor feedback"

    def snapshot(self) -> tuple[MotorFeedback | None, CollisionObservation | None, str | None]:
        with self._lock:
            observation = self._observation
            error = self._error
            if error is None and observation is not None:
                if time.monotonic() - observation.feedback.wall_monotonic_s > _MAX_AGE_S:
                    error = "The TRON2 collision observer feedback is stale"
            return self._feedback, observation, error

    def _run(self, process: subprocess.Popen[str]) -> None:
        assert process.stdin is not None and process.stdout is not None
        previous = None
        first = None
        try:
            process.stdin.write(_INPUT_HEADER + "\n")
            process.stdin.flush()
            if process.stdout.readline().strip() != _OUTPUT_HEADER:
                raise RuntimeError("The TRON2 collision observer did not start its stream")
            self._stream_started.set()
            while not self._stop.is_set():
                try:
                    feedback = self._queue.get(timeout=0.05)
                except Empty:
                    if process.poll() is not None:
                        raise RuntimeError("The TRON2 collision observer exited")
                    continue
                if previous is not None and feedback.sequence != previous + 1:
                    raise RuntimeError("The TRON2 collision observer input dropped a sample")
                if first is None:
                    first = feedback.sequence
                # Match the nominal controller step, independent of 1 ms physics
                # quantization. Retain the actual physics time for measurements.
                sample_time = (feedback.sequence - first) / _RATE_HZ
                fields = (sample_time, *feedback.q, *feedback.v, *feedback.tau)
                process.stdin.write(",".join(map(str, fields)) + "\n")
                process.stdin.flush()
                row = process.stdout.readline().strip().split(",")
                if len(row) != 7 or not math.isclose(float(row[0]), sample_time, abs_tol=1e-8, rel_tol=0):
                    raise RuntimeError("The TRON2 collision observer returned an invalid sample")
                state, edge, left, right = map(int, row[1:5])
                forces = tuple(map(float, row[5:]))
                if left not in (0, 1) or right not in (0, 1) or not all(map(math.isfinite, forces)):
                    raise RuntimeError("The TRON2 collision observer returned an invalid status")
                observation = CollisionObservation(feedback, state, edge, bool(left), bool(right), *forces)
                with self._lock:
                    self._observation = observation
                previous = feedback.sequence
        except (OSError, ValueError, RuntimeError) as error:
            if not self._stop.is_set():
                with self._lock:
                    self._error = str(error) or type(error).__name__
            self._stream_started.set()

    def close(self) -> None:
        self._stop.set()
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
        if self._worker is not None:
            self._worker.join(timeout=1)
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                pipe.close()
        self._process = None
