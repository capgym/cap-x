#!/usr/bin/env python3
"""Launch and resume recorded TRON2 evaluations from the Mac."""

import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
from threading import Event, Lock
import time
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener

from tron2_paths import TRON2_REPO


HERE = Path(__file__).resolve().parent
RUNNER = HERE / "tron2_runner"
RUNS = TRON2_REPO / "outputs" / "tron2_dashboard_runs"
MODEL = "Qwen/Qwen3.8-27B"
VDM_MODEL = "openai/codex-cli-vdm"
BUNDLED_CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
EVENT_PREFIX = "CAPX_EVENT\t"
TIERS = ("M1", "M2", "M3")
CONDITIONS = TIERS + tuple(f"{variant}:{tier}" for variant in ("v1", "v2") for tier in TIERS)
TASKS = ("cube-lift", "cube-stack")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
HTTP = build_opener(ProxyHandler({}))


def save_bytes(path, data):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_manifest(root, manifest):
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    save_bytes(root / "manifest.json", text.encode())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class SSH:
    def __init__(self, host, control):
        self.host = host
        self.options = ["ssh", "-S", str(control), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]

    def __enter__(self):
        subprocess.run(self.options + [
            "-fNTM", "-o", "ControlPersist=no", "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3", self.host,
        ], check=True)
        return self

    def __exit__(self, *_):
        subprocess.run(self.options + ["-O", "exit", self.host], capture_output=True)

    def command(self, args):
        return self.options + ["-T", self.host, shlex.join(map(str, args))]

    def run(self, *args, **options):
        return subprocess.run(self.command(args), check=True, **options)

    def forward(self, option, address):
        result = subprocess.run(self.options + [
            "-O", "forward", "-o", "ExitOnForwardFailure=yes", option, address, self.host,
        ], check=True, text=True, stdout=subprocess.PIPE)
        return result.stdout.strip()


def loopback_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def from_http(url):
    with HTTP.open(url, timeout=3) as response:
        return json.load(response)


def stop_local(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=6)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def episode_url(port, root, episode):
    run = f"tron2:{root.name}:{episode['id']}"
    return f"http://127.0.0.1:{port}/?run=" + quote(run, safe=":")


def dashboard(root, port, first_episode):
    identity = f"tron2:{root.name}:{first_episode['id']}"
    url = f"http://127.0.0.1:{port}/api/runs"
    try:
        entries = from_http(url)
    except (ConnectionError, URLError, TimeoutError, ValueError):
        entries = None
    if isinstance(entries, list) and any(entry.get("id") == identity for entry in entries):
        return
    if entries is not None:
        raise RuntimeError(f"Port {port} is serving another dashboard version. Use --dashboard-port {port + 1}.")
    with (root / "dashboard.log").open("ab") as log:
        process = subprocess.Popen([
            sys.executable, str(HERE / "dashboard.py"), "serve", "--port", str(port),
        ], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(30):
        if process.poll() is not None:
            break
        try:
            if any(row.get("id") == identity for row in from_http(url)):
                return
        except (ConnectionError, URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.1)
    stop_local(process)
    raise RuntimeError(f"Dashboard could not register this run. See {root / 'dashboard.log'}.")


def find_vdm_cli():
    configured = os.environ.get("CODEX_BIN")
    if configured:
        cli = shutil.which(os.path.expanduser(configured))
        if not cli:
            raise RuntimeError(f"CODEX_BIN is not executable: {configured}")
    else:
        cli = shutil.which("codex") or shutil.which(BUNDLED_CODEX)
    if not cli:
        raise RuntimeError("Codex CLI was not found. Add it to PATH or set CODEX_BIN.")
    account = subprocess.run([cli, "login", "status"], capture_output=True, text=True, timeout=10)
    if account.returncode != 0 or "Logged in using ChatGPT" not in account.stdout + account.stderr:
        raise RuntimeError("Run codex login on the Mac before running M3.")
    return cli


def open_vdm(stack, sim, root, cli):
    local = loopback_port()
    token = secrets.token_urlsafe(32)
    env = dict(os.environ)
    env.setdefault("CAPX_CODEX_VDM_TIMEOUT", "180")
    with (root / "vdm.log").open("ab") as log:
        process = subprocess.Popen([
            sys.executable, str(HERE / "codex_vdm_server.py"), cli, str(local),
        ], stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    stack.callback(stop_local, process)
    process.stdin.write((token + "\n").encode())
    process.stdin.close()
    for _ in range(40):
        if process.poll() is not None:
            break
        try:
            if from_http(f"http://127.0.0.1:{local}/health")["model"] == VDM_MODEL:
                remote_port = sim.forward("-R", f"127.0.0.1:0:127.0.0.1:{local}")
                return int(remote_port), token
        except (ConnectionError, URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Mac VDM bridge failed to start. See {root / 'vdm.log'}.")


def stop_owned_a800(a800, owned):
    with (RUNNER / "stop_a800.py").open("rb") as script:
        result = subprocess.run(a800.command(["python3", "-", *owned]), stdin=script)
    if result.returncode:
        print(f"A800 cleanup returned {result.returncode}. Owned run directory {owned[0]}", file=sys.stderr)


def open_model(stack, sim, a800, args, root, *, image_limit, with_vdm):
    port = args.a800_port
    if port is None:
        print(f"Starting an owned A800 Graph + MTP endpoint with an image limit of {image_limit}.", flush=True)
        command = ["bash", "-s", "--", args.a800_gpu, args.a800_base or "", image_limit]
        with (RUNNER / "start_a800.sh").open("rb") as script:
            result = a800.run(*command, stdin=script, stdout=subprocess.PIPE)
        owned = re.search(rb"^RUN_DIR=([^\r\n]+) PID=(\d+) PORT=(\d+) GPU=(\d+)$", result.stdout, re.MULTILINE)
        if not owned:
            raise RuntimeError("A800 starter did not return ownership information.")
        metadata = [value.decode() for value in owned.groups()]
        stack.callback(stop_owned_a800, a800, metadata)
        service = dict(zip(("run_dir", "pid", "port", "gpu"), metadata))
        service["image_limit"] = image_limit
        save_bytes(root / "a800.json", json.dumps(service).encode())
        port = int(metadata[2])
    local = loopback_port()
    a800.forward("-L", f"127.0.0.1:{local}:127.0.0.1:{port}")
    for _ in range(100):
        try:
            if MODEL in {item["id"] for item in from_http(f"http://127.0.0.1:{local}/v1/models")["data"]}:
                break
        except (ConnectionError, URLError, TimeoutError, ValueError):
            pass
        time.sleep(2)
    else:
        raise RuntimeError(f"Qwen endpoint did not become ready on A800 loopback port {port}.")
    coding_port = int(sim.forward("-R", f"127.0.0.1:0:127.0.0.1:{local}"))
    vdm_port = 0
    if with_vdm:
        # OpenSSH reuses an identical dynamic forward. A second loopback
        # spelling keeps the VDM listener distinct and targets the same tunnel.
        vdm_port = int(sim.forward("-R", f"localhost:0:127.0.0.1:{local}"))
        if vdm_port == coding_port:
            raise RuntimeError("Coding and VDM require separate 4090w loopback ports.")
    return coding_port, vdm_port


def prepare_remote_run(sim, root, manifest):
    repo = manifest["settings"]["repo"]
    revision = ["rev-parse", "--verify", "HEAD"]
    local = subprocess.check_output(["git", "-C", TRON2_REPO, *revision], text=True).strip()
    remote = sim.run("git", "-C", repo, *revision, capture_output=True, text=True).stdout.strip()
    if local != remote:
        raise RuntimeError(
            f"Update {repo} on {sim.host} to the Mac TRON2 revision before running. "
            f"Mac {local[:12]}, simulation host {remote[:12]}."
        )
    changes = sim.run(
        "git", "-C", repo, "status", "--porcelain", "--untracked-files=normal", capture_output=True, text=True,
    ).stdout.splitlines()
    if "remote_root" not in manifest:
        result = sim.run("mktemp", "-d", manifest["settings"]["runtime"] + "/mac-tron2.XXXXXXXX", capture_output=True, text=True)
        manifest["remote_root"] = result.stdout.strip()
        save_manifest(root, manifest)
    return {"repo": repo, "git_head": remote, "working_tree_changes": changes}


def verify_vision(sim, manifest, endpoint, token=None, *, image_count=1):
    repo = PurePosixPath(manifest["settings"]["repo"])
    port, model = endpoint
    probe = (
        "import sys\n"
        "from scripts.run_tron2_model import _check_vision_endpoint\n"
        "_check_vision_endpoint(sys.argv[1], sys.argv[2], sys.stdin.readline().strip(), True, "
        "image_count=int(sys.argv[3]))\n"
    )
    print(f"Checking {model} on loopback port {port} with {image_count} image(s).", flush=True)
    sim.run("env", f"PYTHONPATH={repo}", "NO_PROXY=127.0.0.1,localhost", "no_proxy=127.0.0.1,localhost",
            repo / ".venv/bin/python", "-c", probe, model, f"http://127.0.0.1:{port}/v1/chat/completions",
            image_count, input=token + "\n" if token else "", text=True)


def record_event(attempt, index, event, prefix=""):
    if event["type"] == "frame":
        image = base64.b64decode(event["jpeg"], validate=True)
        if image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9"):
            save_bytes(attempt / "latest.jpg", image)
        return index
    payload = json.dumps(event, ensure_ascii=False).encode()
    save_bytes(attempt / "events" / f"{index:08d}.json", payload)
    if event["type"] in ("request", "reply"):
        print(f"{prefix}  {event.get('model')} {event['type']} {event.get('status', '')}".rstrip(), flush=True)
    return index + 1


def download(sim, remote, attempt):
    check = subprocess.run(sim.command(["test", "-d", remote]), capture_output=True)
    if check.returncode == 1:
        return
    check.check_returncode()
    with tempfile.TemporaryFile() as archive:
        sim.run("tar", "-cf", "-", "-C", remote, ".", stdout=archive)
        archive.seek(0)
        with tempfile.TemporaryDirectory(dir=attempt) as directory:
            staging = Path(directory)
            with tarfile.open(fileobj=archive, mode="r:") as tar:
                tar.extractall(staging, filter="data")
            data = staging / "data"
            if data.is_dir():
                # Rename complete artifacts so the dashboard reads only stable files.
                for path in ("controller.log", "joystick.log", "tabletop.log", "evaluation"):
                    source = data / path
                    target = attempt / path
                    if source.is_dir() and target.is_dir():
                        shutil.copytree(source, target, dirs_exist_ok=True)
                    elif source.exists():
                        source.replace(target)
            for name in ("launcher.log", "launch_status.json", "dashboard-events.log"):
                if (staging / name).is_file():
                    (staging / name).replace(attempt / name)


def completed(attempt):
    try:
        status = read_json(attempt / "launch_status.json")
        result = read_json(attempt / "evaluation" / "results.json")
        row, = result["trials"]
        if status["exit_code"] or row["error"] or row["video_error"] or row["video_frames"] < 1:
            return None
        path = (attempt / "evaluation" / row["video"]).resolve()
        if path.is_relative_to(attempt.resolve()) and path.is_file() and path.stat().st_size > 0:
            return row
    except (OSError, TypeError, KeyError, ValueError):
        pass
    return None


def episode_lines(stream, stop):
    if stop is None:
        yield from stream
        return
    pending = b""
    while not stop.is_set():
        if not select.select([stream], [], [], 0.25)[0]:
            continue
        chunk = os.read(stream.fileno(), 65536)
        if not chunk:
            if pending:
                yield pending
            return
        *lines, pending = (pending + chunk).split(b"\n")
        for line in lines:
            yield line + b"\n"


def update_episode(root, manifest, lock, episode, **values):
    with lock:
        episode.update(values)
        save_manifest(root, manifest)


def run_episode(sim, root, manifest, episode, model_port, vdm_port, token, gpu, *, vdm_model, source_provenance,
                reuse_verified_vision, manifest_lock, wait_for_gpu=False, stop=None):
    old = episode.get("active_attempt")
    if old:
        remote_old = PurePosixPath(manifest["remote_root"]) / old
        download(sim, remote_old, root / old)
        if completed(root / old):
            update_episode(root, manifest, manifest_lock, episode, state="complete")
            return ()

    if stop is not None and stop.is_set():
        return ()

    attempts = root / "episodes" / episode["id"]
    attempts.mkdir(parents=True, exist_ok=True)
    index = max((int(path.name.split("-")[1]) for path in attempts.glob("attempt-[0-9]*") if path.is_dir()), default=0) + 1
    attempt = attempts / f"attempt-{index:03d}"
    (attempt / "events").mkdir(parents=True)
    save_bytes(attempt / "source_provenance.json", (json.dumps(source_provenance, indent=2) + "\n").encode())
    relative = attempt.relative_to(root).as_posix()
    update_episode(root, manifest, manifest_lock, episode, state="running", active_attempt=relative)
    settings = manifest["settings"]
    remote = PurePosixPath(manifest["remote_root"]) / relative
    entry = PurePosixPath(settings["repo"]) / "codex-vdm-mac" / "tron2_runner" / "remote_episode.py"
    command = [
        "python3", entry, "--attempt", remote, "--repo", settings["repo"], "--vendor", settings["vendor"],
        "--runtime", settings["runtime"], "--variant", episode["variant"], "--tier", episode["tier"],
        "--seed", episode["seed"], "--blocks", settings["blocks"], "--jitter", settings["jitter"],
        "--model", MODEL, "--model-port", model_port, "--vdm-port", vdm_port, "--gpu", gpu,
        "--task", settings.get("task", "cube-lift"),
    ]
    if episode["tier"] == "M3":
        command.extend(["--vdm-model", vdm_model])
    if reuse_verified_vision:
        command.append("--reuse-verified-vision")
    if wait_for_gpu:
        command.append("--wait-for-gpu")
    print(f"{episode['id']} · attempt {index}", flush=True)
    process = subprocess.Popen(sim.command(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               start_new_session=True)
    prefix = f"[{episode['id']}] " if stop is not None else ""
    interrupted = False
    count = 0
    try:
        if episode["tier"] == "M3" and token:
            process.stdin.write((token + "\n").encode())
            process.stdin.flush()
        for raw in episode_lines(process.stdout, stop):
            line = raw.decode("utf-8", errors="replace")
            if line.startswith(EVENT_PREFIX):
                count = record_event(attempt, count, json.loads(line[len(EVENT_PREFIX):]), prefix)
            else:
                print(prefix + line, end="", flush=True)
        interrupted = stop is not None and stop.is_set()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        # EOF tells the remote supervisor to stop its owned namespace and flush status.
        process.stdin.close()
        process.stdin = None
        try:
            remaining, _ = process.communicate(timeout=12)
            if not interrupted:
                for line in remaining.decode("utf-8", errors="replace").splitlines():
                    if line.startswith(EVENT_PREFIX):
                        count = record_event(attempt, count, json.loads(line[len(EVENT_PREFIX):]), prefix)
        except subprocess.TimeoutExpired:
            stop_local(process)
        update_episode(root, manifest, manifest_lock, episode, state="interrupted" if interrupted else "error")
        download(sim, remote, attempt)
        if completed(attempt):
            update_episode(root, manifest, manifest_lock, episode, state="complete")
    if interrupted and stop is None:
        raise KeyboardInterrupt
    try:
        return tuple(read_json(attempt / "evaluation" / "results.json")["verified_vision_endpoints"])
    except (OSError, TypeError, KeyError, ValueError):
        return ()


def write_report(root, manifest):
    stack = manifest["settings"].get("task") == "cube-stack"
    success, metric = ("堆叠", "目标中心误差 mm") if stack else ("抬升", "最终抬升 cm")
    lines = ["# TRON2 批次结果", "", f"| Episode | 状态 | {success} | {metric} | 桌面峰值 N | 录像 |",
             "| --- | --- | --- | ---: | ---: | --- |"]
    for episode in manifest["episodes"]:
        active = episode.get("active_attempt")
        row = completed(root / active) if active and episode["state"] == "complete" else None
        if row:
            video = f"{active}/evaluation/{row['video']}"
            ok = row.get("cube_placed", row["task_completed"]) if stack else row["task_completed"]
            value = row.get("placement_error_mm" if stack else "final_lift_cm")
            formatted = "—" if value is None else f"{value:.2f}"
            lines.append(f"| {episode['id']} | complete | {'是' if ok else '否'} | {formatted} | {row['table_peak_normal_n']:.2f} | [录像]({video}) |")
        else:
            lines.append(f"| {episode['id']} | {episode['state']} | — | — | — | — |")
    save_bytes(root / "recordings.md", ("\n".join(lines) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    identifier = parser.add_mutually_exclusive_group()
    identifier.add_argument("--run-id")
    identifier.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS,
                        help="M1, M2 and M3 are shorthand for their v2 conditions.")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-code-blocks", type=int)
    parser.add_argument("--task", choices=TASKS, help="Evaluation task for a new run. Defaults to cube-lift.")
    parser.add_argument("--vdm-backend", choices=("codex", "qwen"),
                        help="M3 visual differencing backend for a new run. Defaults to codex.")
    simulation_gpus = parser.add_mutually_exclusive_group()
    simulation_gpus.add_argument("--workers", type=int, metavar="N",
                                 help="Run up to N episodes on automatically selected idle 4090w GPUs. Defaults to 1.")
    simulation_gpus.add_argument("--sim-gpu", help="Run serially on this GPU or auto-select one.")
    simulation_gpus.add_argument("--sim-gpus", nargs=2, type=int, metavar=("GPU1", "GPU2"),
                                 help="Run up to two episodes concurrently on these distinct 4090w GPUs.")
    parser.add_argument("--a800-gpu", default="auto")
    parser.add_argument("--a800-port", type=int, help="Attach to a running A800 loopback endpoint instead of starting one.")
    parser.add_argument("--dashboard-port", type=int, default=8120)
    parser.add_argument("--a800-host", default="A800")
    parser.add_argument("--sim-host", default="4090w")
    parser.add_argument("--sim-base", type=PurePosixPath, default=os.environ.get("CAPX_TRON2_SIM_BASE") or None,
                        help="Absolute simulation host workspace path (or CAPX_TRON2_SIM_BASE).")
    parser.add_argument("--a800-base", type=PurePosixPath, default=os.environ.get("CAPX_A800_BASE") or None,
                        help="Absolute inference host workspace path (or CAPX_A800_BASE). Defaults to its home directory.")
    args = parser.parse_args()
    budgets = args.max_code_blocks if args.max_code_blocks is not None else 4
    seeds = args.seeds if args.seeds is not None else [4]
    if budgets < 1 or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Use positive code block budgets and distinct nonnegative seeds.")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers requires a positive number of parallel episodes.")
    if args.resume and any(value is not None for value in (
        args.conditions, args.seeds, args.max_code_blocks, args.task, args.vdm_backend,
    )):
        parser.error("A resumed run uses its saved task, conditions, seeds, code budget, and VDM backend.")
    for value in (args.sim_gpu, args.a800_gpu):
        if value not in (None, "auto") and not value.isdecimal():
            parser.error("GPU values must be auto or a nonnegative integer.")
    if args.sim_gpus is not None and (min(args.sim_gpus) < 0 or len(set(args.sim_gpus)) != 2):
        parser.error("--sim-gpus requires two distinct nonnegative GPU indices.")
    for port in (args.dashboard_port, args.a800_port):
        if port is not None and not 1 <= port <= 65535:
            parser.error("Ports must be between 1 and 65535.")
    for host in (args.sim_host, args.a800_host):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", host):
            parser.error("Hosts must be SSH aliases or user@host.")
    for option, path in (("--sim-base", args.sim_base), ("--a800-base", args.a800_base)):
        if path is not None and not path.is_absolute():
            parser.error(f"{option} must be an absolute path on its remote host.")
    if args.resume is None and args.sim_base is None:
        parser.error("Set --sim-base or CAPX_TRON2_SIM_BASE for a new run.")
    identifier = args.resume or args.run_id or (datetime.now().strftime("tron2_%Y%m%d_%H%M%S_") + secrets.token_hex(3))
    if not RUN_ID.fullmatch(identifier):
        parser.error("Use a run ID containing letters, numbers, dashes or underscores.")
    root = RUNS / identifier
    if not args.resume:
        root.mkdir(mode=0o700, parents=True)
        base = args.sim_base
        manifest = {"run_id": identifier, "settings": {
            "repo": str(base / "tron2-sim"), "vendor": str(base / "tron2_manipulation_controller"),
            "runtime": str(base / "tron2-route2-runtime"), "blocks": budgets, "jitter": 0.02,
            "sim_host": args.sim_host, "a800_host": args.a800_host,
            "a800_base": str(args.a800_base) if args.a800_base is not None else None,
            "task": args.task or "cube-lift", "vdm_backend": args.vdm_backend or "codex",
            "workers": args.workers, "sim_gpu": args.sim_gpu, "sim_gpus": args.sim_gpus,
        }, "episodes": []}
        conditions = (f"v2:{condition}" if condition in TIERS else condition
                      for condition in args.conditions or ["v1:M3"])
        for condition in dict.fromkeys(conditions):
            variant, tier = condition.split(":")
            for seed in seeds:
                manifest["episodes"].append({
                    "id": f"{variant}-{tier}-seed-{seed:03d}", "tier": tier, "variant": variant,
                    "seed": seed, "state": "pending", "active_attempt": None,
                })
        save_manifest(root, manifest)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run {identifier} is already active.") from error
        manifest = read_json(root / "manifest.json")
        if args.a800_base is None and (saved_base := manifest["settings"].get("a800_base")):
            args.a800_base = PurePosixPath(saved_base)
        if args.workers is None and args.sim_gpu is None and args.sim_gpus is None:
            settings = manifest["settings"]
            args.workers = settings.get("workers")
            args.sim_gpu = settings.get("sim_gpu")
            args.sim_gpus = settings.get("sim_gpus")
        args.sim_gpu = args.sim_gpu or "auto"
        run(root, manifest, args)
    return int(any(episode["state"] != "complete" for episode in manifest["episodes"]))


def run_parallel(pending, gpus, launch, report):
    queue = iter(pending)
    stop = Event()
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        active = {}

        def launch_next(gpu):
            episode = next(queue, None)
            if episode is not None:
                future = pool.submit(launch, episode, gpu, stop)
                active[future] = (episode, gpu)

        try:
            for gpu in gpus:
                launch_next(gpu)
            while active:
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    episode, gpu = active.pop(future)
                    future.result()
                    report(episode)
                    launch_next(gpu)
        except BaseException:
            stop.set()
            raise


def run(root, manifest, args):
    episodes = manifest["episodes"]
    pending = []
    for episode in episodes:
        if episode.get("active_attempt") and completed(root / episode["active_attempt"]):
            episode["state"] = "complete"
        else:
            pending.append(episode)
    save_manifest(root, manifest)
    seen = pending[0] if pending else episodes[0]
    dashboard(root, args.dashboard_port, seen)
    print(f"Run {root.name}\nDashboard {episode_url(args.dashboard_port, root, seen)}", flush=True)
    if not pending:
        write_report(root, manifest)
        print("All episodes have archived results and videos. No remote work started.", flush=True)
        return
    workers = args.workers or 1
    parallel_gpus = args.sim_gpus or (["auto"] * min(workers, len(pending)) if workers > 1 else [])
    try:
        tiers = {row["tier"] for row in pending}
        vdm_backend = manifest["settings"].get("vdm_backend", "codex")
        qwen_vdm = vdm_backend == "qwen"
        vdm_model = MODEL if qwen_vdm else VDM_MODEL
        shared_vision_tiers = {"M2", "M3"} if qwen_vdm else {"M2"}
        image_limit = 4 if tiers & shared_vision_tiers else 2
        cli = find_vdm_cli() if "M3" in tiers and not qwen_vdm else None
        with ExitStack() as stack:
            control = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="capx-tron2-", dir="/tmp")))
            sim = stack.enter_context(SSH(manifest["settings"]["sim_host"], control / "sim"))
            source_provenance = prepare_remote_run(sim, root, manifest)
            vdm_port, token = open_vdm(stack, sim, root, cli) if cli else (0, None)
            a800 = stack.enter_context(SSH(manifest["settings"]["a800_host"], control / "a800"))
            model_port, shared_vdm_port = open_model(
                stack, sim, a800, args, root, image_limit=image_limit, with_vdm=qwen_vdm and "M3" in tiers,
            )
            if shared_vdm_port:
                vdm_port = shared_vdm_port
            vision_endpoints = {
                "M2": ((model_port, MODEL), "coding"),
                "M3": ((vdm_port, vdm_model), "visual_differencing"),
            }
            verified_vision = set()
            manifest_lock = Lock()

            def launch(episode, gpu, stop=None):
                endpoint, _ = vision_endpoints.get(episode["tier"], (None, None))
                return run_episode(sim, root, manifest, episode, model_port, vdm_port, token, gpu,
                                   vdm_model=vdm_model, source_provenance=source_provenance,
                                   reuse_verified_vision=endpoint in verified_vision,
                                   manifest_lock=manifest_lock, wait_for_gpu=args.workers is not None, stop=stop)

            def report(episode):
                with manifest_lock:
                    write_report(root, manifest)
                print(f"  {episode['state']} · {episode_url(args.dashboard_port, root, episode)}", flush=True)

            preflight_tiers = tiers if parallel_gpus else tiers & shared_vision_tiers
            for tier, (endpoint, _) in vision_endpoints.items():
                if tier in preflight_tiers:
                    verify_vision(sim, manifest, endpoint, token if tier == "M3" else None,
                                  image_count=image_limit if tier in shared_vision_tiers else 1)
                    verified_vision.add(endpoint)
            if parallel_gpus:
                run_parallel(pending, parallel_gpus, launch, report)
            else:
                for episode in pending:
                    endpoint, role = vision_endpoints.get(episode["tier"], (None, None))
                    if role in launch(episode, args.sim_gpu):
                        verified_vision.add(endpoint)
                    report(episode)
    finally:
        write_report(root, manifest)
        print(f"Results {root / 'recordings.md'}", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Run again with --resume and the same run ID.", file=sys.stderr)
        raise SystemExit(130)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
