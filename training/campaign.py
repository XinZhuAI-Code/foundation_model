"""在首发收尾后，用共享验证回执调度复验与后续消融。"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

import numpy as np

from .config import EPOCH_MARKS, FIRST_WAVE, PRESETS, REPEAT_SEEDS, SEED
from .launch import _idle, receipt


WIDTHS = ("M0-S", "M0-M", "M0-L")
COST_RATIOS = (0.25, 0.5, 1.0)


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _score(report, key):
    if key == "forecast":
        return report["forecast"]["20"]["mean"]
    return report[key]["mean"]


def improves(candidate, reference, key):
    # 晋级指标降低至少 2%，其余两项相对退化不超过 2%。
    for metric in ("diagnostics", "forecast", "balance"):
        a, b = _score(candidate, metric), _score(reference, metric)
        if a is None or b is None or b <= 0 or a > b * (0.98 if metric == key else 1.02):
            return False
    return True


def choose(reports, paired_baseline):
    accepted = [name for name, baseline in (("M1-S", "M0-S"), ("M2-S", "M1-S"))
                if improves(reports[name], reports[baseline], "diagnostics")]
    structure = min(accepted, key=lambda name: _score(reports[name], "diagnostics")) if accepted else "M0-S"
    widest = [name for name in WIDTHS[1:] if improves(reports[name], reports["M0-S"], "forecast")]
    width = min(widest, key=lambda name: _score(reports[name], "forecast")) if widest else "M0-S"
    context = "M3-S" if improves(reports["M3-S"], paired_baseline, "forecast") else "M0-S"
    return {"structure": structure, "context": context, "width": width}


def bootstrap(candidate, reference, metric):
    if metric == "forecast":
        a, b = candidate[metric]["20"], reference[metric]["20"]
    else:
        a, b = candidate[metric], reference[metric]
    common = sorted(a["per_shot"].keys() & b["per_shot"].keys())
    if not common:
        return {"shots": 0, "mean_difference": None, "ci95": None}
    delta = np.asarray([a["per_shot"][shot] - b["per_shot"][shot] for shot in common])
    rng = np.random.default_rng(SEED)
    samples = rng.choice(delta, size=(2000, len(delta)), replace=True).mean(axis=1)
    return {"shots": len(common), "mean_difference": float(delta.mean()),
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}


class Campaign:
    def __init__(self, args):
        self.args = args
        self.root = args.campaign_root
        self.shared = self.root / "campaign"
        self.shared.mkdir(parents=True, exist_ok=True)
        self.node_root = self.root / f"node{args.node}"
        self.node_root.mkdir(parents=True, exist_ok=True)
        self.preset = FIRST_WAVE[args.node - 1]

    def directory(self, name, seed=SEED):
        return self.root / f"node{PRESETS[name].node}" / f"{name}-seed{seed}"

    def at(self, name, mark=0.5, seed=SEED):
        return self.directory(name, seed) / "train" / f"epoch-{mark:.2f}.pt"

    def report(self, name, tag="base", seed=SEED):
        return self.shared / f"{name}-seed{seed}-{tag}.json"

    def wait(self, paths):
        while not all(path.is_file() for path in paths):
            for node in range(1, 7):
                progress = self.shared / f"node{node}.json"
                if progress.is_file() and _load(progress).get("status") == "failed":
                    raise RuntimeError(f"Another campaign worker failed: {progress}")
            sleep(45)

    def wait_first(self):
        path = self.directory(self.preset) / "launch.json"
        while True:
            if path.is_file():
                status = _load(path)
                if status["status"] == "complete":
                    return
                if status["status"] == "failed":
                    raise RuntimeError(f"Initial launch failed: {path}")
            sleep(30)

    @contextmanager
    def gpu(self):
        import fcntl

        with (Path.home() / ".teem-mast-gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            while not _idle():
                sleep(30)
            yield

    def evaluate(self, checkpoint, output, *, split="val", windows=2048):
        if output.is_file():
            return _load(output)
        with self.gpu(), (output.parent / (output.stem + ".log")).open("ab") as log:
            subprocess.run([sys.executable, "-B", "-u", "-m", "training.evaluate", "--view-root", str(self.args.view_root),
                            "--prepared", str(self.args.prepared), "--checkpoint", str(checkpoint), "--output", str(output),
                            "--split", split, "--windows", str(windows)], check=True, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        return _load(output)

    def evaluate_epochs(self, name, stop=0.5, *, paired=False):
        for mark in EPOCH_MARKS:
            if mark > stop:
                break
            if paired:
                checkpoint = self.directory(name) / "train" / f"paired-{mark:.2f}.pt"
                tag = "paired" if mark == 0.5 else f"paired-{mark:.2f}"
            else:
                checkpoint = self.at(name, mark)
                tag = "base" if mark == 0.5 else f"epoch-{mark:.2f}"
            self.evaluate(checkpoint, self.report(name, tag))
        return _load(self.report(name, "paired" if paired else "base"))

    def fit(self, name, seed=SEED, mark=0.5):
        checkpoint = self.at(name, mark, seed)
        if checkpoint.is_file():
            return checkpoint
        subprocess.run([sys.executable, "-B", "-u", "-m", "training.launch", "--preset", name,
                        "--view-root", str(self.args.view_root), "--prepared", str(self.args.prepared),
                        "--run-root", str(self.node_root), "--seed", str(seed), "--stop-fraction", str(mark)], check=True)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        return checkpoint

    def repeats(self, name):
        for seed in REPEAT_SEEDS:
            self.fit(name, seed, 1.0)
            self.evaluate(self.at(name, 0.5, seed), self.report(name, seed=seed))
            if name == "M0-S":
                paired = self.directory(name, seed) / "train" / "paired-0.50.pt"
                self.evaluate(paired, self.report(name, "paired", seed))

    def width_cost(self):
        accepted = [_load(self.directory(name) / "accepted-short-test.json") for name in WIDTHS]
        base = min(report["seconds_per_epoch_estimate"] * 4 / 3600 for report in accepted)
        run = self.directory(self.preset) / "train"
        for ratio in COST_RATIOS:
            target = base * ratio
            candidates = [(float(path.stem.split("-")[1]), path) for path in run.glob("cost-*.pt")]
            if candidates:
                _, path = min(candidates, key=lambda item: abs(item[0] - target))
                name = self.report(self.preset, f"cost-{ratio:.2f}")
                result = self.evaluate(path, name, windows=1024)
                # 比较报告同时保留实际快照成本和对齐目标。
                receipt(name, **{**result, "target_gpu_hours": target})

    def paired_table(self, candidate, reference, *, reference_paired=False, marks=EPOCH_MARKS[:3], costs=False):
        rows = {}
        for mark in marks:
            a = "base" if mark == 0.5 else f"epoch-{mark:.2f}"
            b = ("paired" if mark == 0.5 else f"paired-{mark:.2f}") if reference_paired else a
            rows[f"epoch-{mark:.2f}"] = (self.report(candidate, a), self.report(reference, b))
        if costs:
            for ratio in COST_RATIOS:
                tag = f"cost-{ratio:.2f}"
                rows[tag] = (self.report(candidate, tag), self.report(reference, tag))
        result = {}
        for label, (a_path, b_path) in rows.items():
            a, b = _load(a_path), _load(b_path)
            metrics = {metric: bootstrap(a, b, metric) for metric in ("diagnostics", "balance", "forecast")}
            result[label] = {**metrics, "candidate_gpu_hours": a["gpu_hours"], "reference_gpu_hours": b["gpu_hours"],
                             "target_gpu_hours": a.get("target_gpu_hours")}
        return result

    def run(self):
        self.wait_first()
        self.evaluate_epochs(self.preset, stop=1.0 if self.preset in WIDTHS else 0.5)
        pair = self.report("M0-S", "paired")
        if self.args.node == 1:
            self.evaluate_epochs("M0-S", paired=True)
        self.wait([self.report(name) for name in FIRST_WAVE] + [pair])
        reports = {name: _load(self.report(name)) for name in FIRST_WAVE}
        selection = choose(reports, _load(pair))
        if self.preset in WIDTHS:
            self.width_cost()
        selected_depth = selection["structure"]
        if self.args.node == 1:
            self.repeats("M0-S")
            sizes = {}
            for name in ("M0-S-z128", "M0-S-z512"):
                self.fit(name)
                sizes[name] = self.evaluate_epochs(name)
            qualified = [name for name, result in sizes.items() if improves(result, reports["M0-S"], "forecast")]
            selection["state"] = min(qualified, key=lambda name: _score(sizes[name], "forecast")) if qualified else "M0-S"
            if qualified:
                self.fit(selection["state"], mark=1.0)
                self.repeats(selection["state"])
            receipt(self.shared / "state-selection.json", name=selection["state"])
        if self.args.node == 2 and selected_depth in {"M1-S", "M2-S"}:
            self.fit("M1-S", mark=1.0)
            self.repeats("M1-S")
        if self.args.node == 3 and selected_depth == "M2-S":
            self.fit("M2-S", mark=1.0)
            self.repeats("M2-S")
            self.fit("M1-S-ffn1536")
            self.evaluate_epochs("M1-S-ffn1536")
        if self.args.node == 4:
            if selection["context"] == "M3-S":
                self.fit("M3-S", mark=1.0)
                self.repeats("M3-S")
            time_results = {}
            for name in ("M4-C", "M4-S"):
                self.fit(name)
                time_results[name] = self.evaluate_epochs(name)
            reference = reports["M3-S"]
            passed = [name for name, result in time_results.items() if improves(result, reference, "forecast")]
            if passed:
                selection["context"] = min(passed, key=lambda name: _score(time_results[name], "forecast"))
                self.fit(selection["context"], mark=1.0)
                self.repeats(selection["context"])
                direct = "M4-C" if selection["context"] == "M4-S" else "M4-S"
                for seed in REPEAT_SEEDS:
                    self.evaluate(self.fit(direct, seed), self.report(direct, seed=seed))
            receipt(self.shared / "context-selection.json", name=selection["context"],
                    comparison=bootstrap(time_results["M4-S"], time_results["M4-C"], "forecast"))
        if self.args.node in {5, 6} and selection["width"] == self.preset:
            self.repeats(self.preset)

        stage = self.shared / f"node{self.args.node}-comparisons.json"
        receipt(stage, selection=selection)
        self.wait([self.shared / f"node{n}-comparisons.json" for n in range(1, 7)])
        selection["state"] = _load(self.shared / "state-selection.json")["name"]
        selection["context"] = _load(self.shared / "context-selection.json")["name"]
        tested = {"M0-S", *selection.values()}
        for name in sorted(tested):
            if PRESETS[name].node == self.args.node:
                self.evaluate(self.at(name, 1.0), self.report(name, "final-test"), split="test", windows=4096)
        self.wait([self.report(name, "final-test") for name in tested])
        if self.args.node == 1:
            comparisons = {f"{a}/{b}": bootstrap(reports[a], reports[b], "diagnostics")
                           for a, b in (("M1-S", "M0-S"), ("M2-S", "M1-S"))}
            comparisons["M3-S/M0-S"] = bootstrap(reports["M3-S"], _load(pair), "forecast")
            paired_epochs = {f"{a}/{b}": self.paired_table(a, b) for a, b in (
                ("M1-S", "M0-S"), ("M2-S", "M1-S"), ("M4-S", "M4-C"),
                ("M4-C", "M3-S"), ("M4-S", "M3-S"), ("M0-S-z128", "M0-S"), ("M0-S-z512", "M0-S"))}
            paired_epochs["M3-S/M0-S"] = self.paired_table("M3-S", "M0-S", reference_paired=True)
            for a, b in (("M0-M", "M0-S"), ("M0-L", "M0-S"), ("M0-L", "M0-M")):
                paired_epochs[f"{a}/{b}"] = self.paired_table(a, b, marks=EPOCH_MARKS, costs=True)
            if selected_depth == "M2-S":
                paired_epochs["M2-S/M1-S-ffn1536"] = self.paired_table("M2-S", "M1-S-ffn1536")
            selected_pairs = {"structure": (selection["structure"], "M1-S" if selection["structure"] == "M2-S" else "M0-S", "diagnostics"),
                              "width": (selection["width"], "M0-S", "forecast"),
                              "state": (selection["state"], "M0-S", "forecast"),
                              "context": (selection["context"], {"M4-S": "M4-C", "M4-C": "M4-S"}.get(
                                  selection["context"], "M0-S"), "forecast")}
            for label, (name, reference, metric) in selected_pairs.items():
                for seed in REPEAT_SEEDS:
                    a = self.report(name, seed=seed)
                    b = self.report(reference, "paired" if name == "M3-S" and reference == "M0-S" else "base", seed)
                    if name != reference and a.is_file() and b.is_file():
                        comparisons[f"{label}/{seed}"] = bootstrap(_load(a), _load(b), metric)
            receipt(self.shared / "final.json", selected=selection, comparisons=comparisons, paired_epochs=paired_epochs,
                    test={name: str(self.report(name, "final-test")) for name in sorted(tested)})


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=int, choices=range(1, 7), required=True)
    for key in ("view-root", "prepared", "campaign-root"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    campaign = Campaign(args)
    status = campaign.shared / f"node{args.node}.json"
    with (campaign.node_root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt(status, status="waiting_for_first_wave")
        try:
            campaign.run()
        except Exception as exc:
            receipt(status, status="failed", error=str(exc))
            raise
        receipt(status, status="complete")


if __name__ == "__main__":
    main()
