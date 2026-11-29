"""Run one isolated Route 2 episode and forward its dashboard events over SSH."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys


PREFIX = "CAPX_EVENT\t"
CODEX_VDM_MODEL = "openai/codex-cli-vdm"
ACTION_LOG_MARKERS = ("[TRON2", "Code block", "budget_exhausted", "Traceback")
GPU_POLL_INTERVAL_S = 2.0


def complete_lines(stream):
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            stream.seek(start)
            return
        yield line


def forward(events, log):
    for line in complete_lines(events):
        print(line, end="", flush=True)
    if log is not None:
        for line in complete_lines(log):
            if line.startswith(ACTION_LOG_MARKERS):
                event = {"type": "note", "model": "sim", "title": "TRON2", "text": line.rstrip()}
                print(PREFIX + json.dumps(event), flush=True)


def check_connection(timeout_s):
    # The launcher keeps stdin open for the whole attempt and closes it to cancel.
    if select.select([sys.stdin], [], [], timeout_s)[0] and not os.read(sys.stdin.fileno(), 4096):
        raise KeyboardInterrupt


def nvidia_smi(*options):
    try:
        result = subprocess.run(
            ["nvidia-smi", *options, "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
    except FileNotFoundError as error:
        raise RuntimeError("nvidia-smi is unavailable on the simulation host.") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("nvidia-smi timed out while checking simulation GPUs.") from error
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or f"exit status {error.returncode}").strip()
        raise RuntimeError(f"nvidia-smi failed while checking simulation GPUs: {detail}") from error
    return result.stdout.strip()


def idle_gpu_indices(*options):
    rows = nvidia_smi(*options, "--query-gpu=index,memory.used,utilization.gpu").splitlines()
    if not rows:
        raise RuntimeError("nvidia-smi found no simulation GPUs.")
    try:
        stats = [tuple(map(int, row.split(","))) for row in rows]
        return [gpu for gpu, memory, utilization in stats if memory <= 256 and utilization == 0]
    except ValueError as error:
        raise RuntimeError("nvidia-smi returned invalid simulation GPU usage statistics.") from error


@contextmanager
def reserve_gpu(selection, runtime, *, wait_for_gpu=False):
    announced = False
    requested = None if selection == "auto" else int(selection)
    while True:
        if wait_for_gpu:
            check_connection(0)
        for gpu in idle_gpu_indices():
            if requested is not None and gpu != requested:
                continue
            with (runtime / f".simulation-gpu-{gpu}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if wait_for_gpu:
                    options = ("-i", str(gpu))
                    # Recheck the card under the lease just before starting the trial.
                    # An inactive compute process can report zero GPU utilization.
                    if not idle_gpu_indices(*options) or nvidia_smi(*options, "--query-compute-apps=pid"):
                        continue
                    check_connection(0)
                yield str(gpu)
                return
        if not wait_for_gpu:
            raise RuntimeError("No idle simulation GPU matches the selection. Resume this run when a card is free.")
        if not announced:
            print("Waiting for an idle simulation GPU.", flush=True)
            announced = True
        check_connection(GPU_POLL_INTERVAL_S)


def read_vdm_token():
    line = sys.stdin.buffer.readline()
    if not line:
        raise KeyboardInterrupt
    return line.decode().rstrip("\n")


def terminate(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run(args):
    attempt = args.attempt
    attempt.mkdir(parents=True)
    status = {"exit_code": 1, "interrupted": False}
    process = None
    log = None
    leases = ExitStack()
    try:
        needs_vdm_token = args.tier == "M3" and args.vdm_model == CODEX_VDM_MODEL
        vdm_token = read_vdm_token() if needs_vdm_token else None
        gpu = leases.enter_context(reserve_gpu(args.gpu, args.runtime, wait_for_gpu=args.wait_for_gpu))
        status["gpu"] = gpu
        runner = Path(__file__).resolve().parent
        event_path = attempt / "dashboard-events.log"
        event_path.touch()
        output = attempt / "data"
        tabletop = output / "tabletop.log"
        env = dict(os.environ)
        env.pop("TRON2_MODEL_API_KEY", None)
        env.pop("TRON2_VDM_API_KEY", None)
        env.pop("CAPX_TRON2_CGN_CANDIDATES", None)
        if vdm_token is not None:
            env["TRON2_VDM_API_KEY"] = vdm_token
        env.update(
            TRON2_DASHBOARD_EVENTS=str(event_path),
            TRON2_PYTHON=str(runner / "run_python"), TRON2_SDK_DIR=str(args.runtime / "sdk"),
            CAPX_PROMPT_VARIANT=args.variant, CAPX_THINKING_CODE_MODEL=args.model, CAPX_THINKING_MODE="thinking_on",
            CAPX_TRON2_TASK=args.task,
            CAPX_THINKING_REQUEST_TIMEOUT_S="540", CAPX_THINKING_TRIAL_TIMEOUT_S="3600",
            CAPX_TRON2_LEFT_MOTION="servoj", HF_HUB_OFFLINE="1", IMAGEIO_FFMPEG_NO_PREVENT_SIGINT="1",
            CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu,
            OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
            NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
        )
        url = "http://127.0.0.1:{}/v1/chat/completions"
        command = [
            "bash", "scripts/run_tron2_route2.sh", str(args.vendor), str(args.runtime / "opt"), str(output),
            "--tier", args.tier, "--model", args.model, "--server-url", url.format(args.model_port),
            "--first-seed", str(args.seed), "--trials", "1", "--max-code-blocks", str(args.blocks),
            "--max-tokens", "8192", "--temperature", "0", "--cube-xy-jitter-m", str(args.jitter),
        ]
        if args.tier == "M2":
            command.append("--model-is-vlm")
        if args.tier == "M3":
            command.extend([
                "--vdm-model", args.vdm_model, "--vdm-model-is-vlm", "--vdm-server-url", url.format(args.vdm_port),
            ])
        if args.reuse_verified_vision:
            command.append("--reuse-verified-vision")
        print("Simulation GPU {} | {} {} seed {}".format(gpu, args.variant, args.tier, args.seed), flush=True)
        with event_path.open(encoding="utf-8") as events, (attempt / "launcher.log").open("w") as launcher_log:
            process = subprocess.Popen(
                command, cwd=args.repo, env=env, stdin=subprocess.DEVNULL,
                stdout=launcher_log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            while process.poll() is None:
                if log is None and tabletop.is_file():
                    log = tabletop.open(encoding="utf-8", errors="replace")
                forward(events, log)
                check_connection(0.25)
            forward(events, log)
            status["exit_code"] = process.returncode
    except KeyboardInterrupt:
        status.update(exit_code=130, interrupted=True)
    except BrokenPipeError:
        status.update(exit_code=130, interrupted=True)
    except Exception as error:
        status["error"] = str(error)
        print(str(error), file=sys.stderr, flush=True)
    finally:
        try:
            if process is not None and process.poll() is None:
                terminate(process)
            if log is not None:
                log.close()
            temporary = attempt / "launch_status.tmp"
            temporary.write_text(json.dumps(status) + "\n")
            temporary.replace(attempt / "launch_status.json")
        finally:
            leases.close()
    return status["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attempt", "repo", "vendor", "runtime"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("variant", "tier", "model", "gpu"):
        parser.add_argument("--" + name, required=True)
    for name in ("model-port", "vdm-port", "seed", "blocks"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--jitter", type=float, required=True)
    parser.add_argument("--task", choices=("cube-lift", "cube-stack"), default="cube-lift")
    parser.add_argument("--vdm-model", default=CODEX_VDM_MODEL)
    parser.add_argument("--reuse-verified-vision", action="store_true")
    parser.add_argument("--wait-for-gpu", action="store_true", help="Wait for an idle GPU with --gpu auto.")
    args = parser.parse_args()
    if args.wait_for_gpu and args.gpu != "auto":
        parser.error("--wait-for-gpu requires --gpu auto.")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    args.attempt.parent.mkdir(parents=True, exist_ok=True)
    with (args.attempt.parent / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The previous attempt is still stopping on 4090w. Resume this run shortly.", file=sys.stderr)
            return 1
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
