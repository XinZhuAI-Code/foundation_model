"""等待分配的 GPU，并依次运行自检、实炮短测和 TensorBoard 训练。"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from time import sleep, time
from urllib.error import URLError
from urllib.request import urlopen

from .config import PRESETS, SEED


def receipt(destination, /, **state):
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps({"timestamp": time(), **state}, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, destination)


def _idle(gpu_count=8):
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"], text=True)
    activity = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    return len([row for row in gpus.splitlines() if row.strip().isdigit()]) == gpu_count and not any(
        row.strip().isdigit() for row in activity.splitlines())


def _gpu_inventory():
    fields = ["nvidia-smi", "--format=csv,noheader,nounits"]
    devices = subprocess.check_output([*fields, "--query-gpu=uuid"], text=True).split()
    busy = set(subprocess.check_output([*fields, "--query-compute-apps=gpu_uuid"], text=True).split())
    return devices, [device for device in devices if device not in busy]


def _training_devices(args):
    if args.start_with_seven:
        while True:
            inventory, available = _gpu_inventory()
            if len(inventory) != 8:
                raise ValueError("Seven-to-eight-card training requires an eight-GPU node")
            if len(available) >= 7:
                return available, next((device for device in inventory if device not in available), None)
            sleep(30)
    while not _idle(args.gpu_count):
        sleep(30)
    return list(map(str, range(args.gpu_count))), None


def _port():
    for port in range(6006, 6026):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise OSError("No loopback TensorBoard port was available")


def _tensorboard(root):
    metadata = root / "tensorboard.json"
    if metadata.is_file():
        port = json.loads(metadata.read_text())["port"]
        try:
            with urlopen(f"http://127.0.0.1:{port}/data/logdir", timeout=5) as response:
                if json.load(response).get("logdir") == str(root):
                    return port
        except (URLError, TimeoutError, ValueError):
            pass
    port = _port()
    with (root / "tensorboard.log").open("ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", str(root),
                                 "--host", "127.0.0.1", "--port", str(port)], stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(20):
        if proc.poll() is not None:
            raise RuntimeError(f"TensorBoard exited with {proc.returncode}")
        try:
            with urlopen(f"http://127.0.0.1:{port}/data/logdir", timeout=2) as response:
                if json.load(response).get("logdir") == str(root):
                    receipt(metadata, pid=proc.pid, port=port, logdir=str(root))
                    return port
        except (URLError, TimeoutError, ValueError):
            sleep(1)
    proc.terminate()
    raise TimeoutError("TensorBoard loopback startup timed out")


@contextmanager
def gpu_monitor(directory, devices):
    directory.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parents[1] / "tools" / "a100_training_monitor.py"
    with (directory / "gpu-monitor.log").open("ab") as log:
        proc = subprocess.Popen([sys.executable, str(script), "gpu", "--run-dir", str(directory),
                                 "--devices", devices, "--interval", "5", "--tensorboard"],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)


def _check_events(directory):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    train_tags = EventAccumulator(str(directory / "tb/training")).Reload().Tags()["scalars"]
    gpu_tags = EventAccumulator(str(directory / "tb/gpu")).Reload().Tags()["scalars"]
    if "train/loss" not in train_tags or not any(tag.startswith("gpu/") and tag.endswith("/utilization_pct") for tag in gpu_tags):
        raise ValueError(f"Expected training and GPU TensorBoard scalars in {directory}")


def _run(directory, command, env, *, spare=None, request=None):
    with (directory / "console.log").open("ab", buffering=0) as log, gpu_monitor(directory, env["CUDA_VISIBLE_DEVICES"]):
        with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as proc:
            if spare is not None:
                while proc.poll() is None and not request.exists():
                    if spare in _gpu_inventory()[1]:
                        receipt(request, requested_world=8, device=spare)
                        break
                    sleep(15)
            return proc.wait()


def _tail(path, limit=32768):
    with path.open("rb") as stream:
        stream.seek(max(path.stat().st_size - limit, 0))
        return stream.read().decode(errors="replace")


def launch(args, journal):
    import fcntl

    cfg = PRESETS[args.preset]
    base = args.run_root / f"{cfg.name}-seed{args.seed}"
    root = args.run_root
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1"}
    while not args.prepared.is_file():
        receipt(journal, status="waiting_for_data", prepared=str(args.prepared))
        failed = args.prepared.with_suffix(".log")
        if not failed.is_file() and args.prepared.name == "prepared.npz":
            failed = args.prepared.parent / "prepare.log"
        if failed.is_file() and "Traceback (most recent call last)" in _tail(failed):
            raise RuntimeError(f"Data preparation reported a failure: {failed}")
        sleep(20)
    with (Path.home() / ".teem-mast-gpu.lock").open("a") as lock:
        receipt(journal, status="waiting_for_gpus", gpu_count=args.gpu_count)
        fcntl.flock(lock, fcntl.LOCK_EX)
        devices, _ = _training_devices(args)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        port = _tensorboard(root)
        receipt(journal, status="self_check", gpu_count=len(devices), tensorboard_port=port)
        with (base / "self-check.log").open("ab") as log:
            subprocess.run([sys.executable, "-B", "-m", "training.self_check", "--preset", cfg.name, "--quick"],
                           env=env, check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        workers = 2 if shutil.disk_usage("/dev/shm").total >= 512 * 1024**2 else 0

        def command(world):
            return [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
                    "-m", "training.train", "--preset", cfg.name, "--view-root", str(args.view_root),
                    "--prepared", str(args.prepared), "--seed", str(args.seed), "--stop-fraction", str(args.stop_fraction),
                    "--workers", str(workers)]

        microbatch, activation_checkpointing = cfg.microbatch, False
        trial_config = base / "accepted-short-test.json"
        if trial_config.is_file():
            prior = json.loads(trial_config.read_text())
            microbatch, activation_checkpointing = prior["microbatch"], prior["activation_checkpointing"]
        else:
            attempt = 0
            while True:
                attempt += 1
                trial = base / f"short-{attempt:02d}"
                while trial.exists():
                    attempt += 1
                    trial = base / f"short-{attempt:02d}"
                trial.mkdir(parents=True)
                options = ["--microbatch", str(microbatch)]
                if activation_checkpointing:
                    options.append("--checkpoint-encoder")
                receipt(journal, status="short_test", path=str(trial), microbatch=microbatch, gpu_count=len(devices),
                        tensorboard_port=port)
                result = _run(trial, [*command(len(devices)), *options, "--run-dir", str(trial), "--short-test"], env)
                if result == 0:
                    summary = json.loads((trial / "short-test.json").read_text())
                    if summary["measurement_steps"] != 200:
                        raise ValueError("Real-data validation must complete all 200 measured updates")
                    _check_events(trial)
                    receipt(trial_config, **summary, microbatch=microbatch, activation_checkpointing=activation_checkpointing,
                            path=str(trial), seconds_per_epoch_estimate=summary["epoch_updates"] * summary["step_p50_s"])
                    break
                if "out of memory" not in _tail(trial / "console.log").lower():
                    raise RuntimeError(f"Short test exited {result}: {trial / 'console.log'}")
                if microbatch > 1:
                    microbatch //= 2
                elif not activation_checkpointing:
                    activation_checkpointing = True
                else:
                    raise RuntimeError(f"{len(devices)}-rank DDP remains out of memory: {trial}")
        run = base / "train"
        run.mkdir(parents=True, exist_ok=True)
        options = ["--microbatch", str(microbatch)]
        if activation_checkpointing:
            options.append("--checkpoint-encoder")
        request = run / "scale-up-request.json"
        ready = run / "scale-up-ready.json"
        checkpoint = run / "latest.pt"
        while True:
            devices, spare = _training_devices(args)
            world = len(devices)
            env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
            stage = [*command(world), *options, "--run-dir", str(run)]
            if checkpoint.is_file():
                stage.extend(("--resume", str(checkpoint)))
                if args.start_with_seven and world == 8:
                    stage.append("--grow-from-seven")
            request.unlink(missing_ok=True)
            if spare is not None:
                stage.extend(("--scale-up-request", str(request)))
            receipt(journal, status="training", path=str(run), microbatch=microbatch, tensorboard_port=port, gpu_count=world)
            result = _run(run, stage, env, spare=spare, request=request)
            if result != 0:
                raise RuntimeError(f"Training exited {result}: {run / 'console.log'}")
            if spare is None or not ready.is_file():
                break
            progress = json.loads(ready.read_text())
            if not checkpoint.is_file():
                raise RuntimeError("Scale-up checkpoint is missing")
            os.replace(ready, run / f"scale-up-step-{progress['steps']}.json")
            receipt(journal, status="scaling_up", step=progress["steps"], tensorboard_port=port, gpu_count=world)
        _check_events(run)
        receipt(journal, status="complete", path=str(run), tensorboard_port=port)


def main():
    import fcntl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=PRESETS, required=True)
    for key in ("view-root", "prepared", "run-root"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--gpu-count", type=int, choices=(4, 8), default=8)
    p.add_argument("--start-with-seven", action="store_true")
    p.add_argument("--stop-fraction", type=float, choices=(0.5, 1.0), required=True)
    args = p.parse_args()
    if args.start_with_seven and args.gpu_count != 8:
        p.error("--start-with-seven requires the eight-card target")
    base = args.run_root / f"{args.preset}-seed{args.seed}"
    base.mkdir(parents=True, exist_ok=True)
    journal = base / "launch.json"
    with (base / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run = base / "train"
        if ((run / f"epoch-{args.stop_fraction:.2f}.pt").is_file() and (run / "latest.pt").is_file()
                and journal.is_file() and json.loads(journal.read_text())["status"] == "complete"):
            return
        try:
            launch(args, journal)
        except Exception as exc:
            receipt(journal, status="failed", error=str(exc))
            raise


if __name__ == "__main__":
    main()
