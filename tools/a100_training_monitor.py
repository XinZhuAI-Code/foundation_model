"""记录训练标量和 nvidia-smi 采样，可选同步写入 TensorBoard。"""

import argparse
from contextlib import ExitStack, contextmanager
import csv
import json
import math
import os
from pathlib import Path
import signal
import subprocess
from threading import Event
from time import monotonic, time


GPU_FIELDS = {
    "utilization.gpu": "utilization_pct",
    "utilization.memory": "memory_activity_pct",
    "memory.used": "memory_used_mib",
    "memory.total": "memory_total_mib",
    "temperature.gpu": "temperature_c",
    "power.draw": "power_w",
    "clocks.sm": "sm_clock_mhz",
}


@contextmanager
def record_scalars(run_dir, *, stream="training", tensorboard=False):
    """返回 log(step, metrics)，训练流仅由全局 rank 0 写入。"""
    if stream not in {"training", "gpu"}:
        raise ValueError(f"未知监控流: {stream}")
    if stream == "training" and int(os.environ.get("RANK", "0")) != 0:
        yield lambda step, metrics: None
        return

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    filename = "metrics.jsonl" if stream == "training" else "gpu.jsonl"

    with ExitStack() as resources:
        writer = None
        if tensorboard:
            from tensorboard.compat.proto.event_pb2 import Event as TBEvent
            from tensorboard.compat.proto.summary_pb2 import Summary
            from tensorboard.summary.writer.event_file_writer import EventFileWriter

            writer = EventFileWriter(str(run_dir / "tb" / stream), flush_secs=15)
            resources.callback(writer.close)

        log_file = resources.enter_context((run_dir / filename).open("a", encoding="utf-8", buffering=1))

        def log(step, metrics):
            wall_time = time()
            values = {name: float(value) if value is not None else None for name, value in metrics.items()}
            nonfinite = [name for name, value in values.items() if value is not None and not math.isfinite(value)]
            for name in nonfinite:
                values[name] = None
            values[f"health/{stream}_nonfinite_count"] = len(nonfinite)
            record = {"wall_time": wall_time, "step": int(step), "metrics": values, "nonfinite": nonfinite}
            log_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if writer is not None:
                scalars = [Summary.Value(tag=name, simple_value=value)
                           for name, value in values.items() if value is not None]
                writer.add_event(TBEvent(wall_time=wall_time, step=int(step), summary=Summary(value=scalars)))

        yield log


def gpu_scalars(devices):
    fields = ",".join(("index", *GPU_FIELDS))
    result = subprocess.run(
        ["nvidia-smi", "-i", devices, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    metrics = {}
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        index, *values = [value.strip() for value in row]
        for name, value in zip(GPU_FIELDS.values(), values, strict=True):
            try:
                number = float(value)
            except ValueError:
                number = None
            metrics[f"gpu/{index}/{name}"] = number
    if not metrics:
        raise ValueError("nvidia-smi 未返回 GPU 样本")
    return metrics


def sample_gpus(args):
    stop = Event()

    def request_stop(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    started = monotonic()
    samples = 0
    with record_scalars(args.run_dir, stream="gpu", tensorboard=args.tensorboard) as log:
        while not stop.is_set():
            values = gpu_scalars(args.devices)
            log(int(monotonic() - started), values)
            samples += 1
            if samples == args.samples:
                break
            stop.wait(args.interval)


def smoke(run_dir, tensorboard):
    """写入样例标量后回读，校验 JSONL、非有限值和可选的事件文件。"""
    with record_scalars(run_dir, tensorboard=tensorboard) as log:
        log(1, {"train/loss": 0.75, "train/learning_rate": 3e-4})
        log(2, {"train/loss": 0.5, "train/grad_norm": float("nan"), "val/forecast/nrmse_h20": 0.25})
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if (records[-2]["metrics"]["train/loss"] != 0.75 or records[-1]["metrics"]["train/loss"] != 0.5
            or records[-1]["nonfinite"] != ["train/grad_norm"]):
        raise RuntimeError("样例标量回读不一致")
    if tensorboard:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(run_dir / "tb" / "training")).Reload()
        if [event.value for event in events.Scalars("train/loss")][-2:] != [0.75, 0.5]:
            raise RuntimeError("TensorBoard 事件回读不一致")
    print(f"监控样例写入并回读成功 · {run_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("smoke", help="写入并回读样例标量")
    gpu = commands.add_parser("gpu", help="按间隔采样指定 GPU")
    for command in (probe, gpu):
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--tensorboard", action="store_true")
    gpu.add_argument("--devices", required=True, help="nvidia-smi 的 GPU 索引或 UUID，逗号分隔")
    gpu.add_argument("--interval", type=float, default=5.0)
    gpu.add_argument("--samples", type=int, help="采样次数，默认持续采样")
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(args.run_dir, args.tensorboard)
    else:
        if args.interval < 1 or not math.isfinite(args.interval) or (args.samples is not None and args.samples < 1):
            parser.error("采样间隔至少 1 秒，采样次数需为正整数")
        try:
            sample_gpus(args)
        except KeyboardInterrupt:
            return
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            detail = getattr(exc, "stderr", None) or str(exc)
            parser.exit(1, f"GPU 采样失败 · {detail.strip()}\n")


if __name__ == "__main__":
    main()
