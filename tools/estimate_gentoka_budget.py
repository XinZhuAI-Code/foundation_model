"""Extrapolate training-only compute from measured campaign throughputs and native lengths."""
from pathlib import Path
import argparse,csv,json,math,statistics


def estimate(root):
    census=json.loads((root/"cohort.json").read_text())["admitted"]["train"]
    status=json.loads((root/"formal-status.json").read_text())
    probes=json.loads((root/"native-schema-check.json").read_text())
    tasks=json.loads((root/"protocol/tasks.json").read_text())
    timings_path=root/"timing-samples.json"
    timings=json.loads(timings_path.read_text()) if timings_path.exists() else {}
    rates={}
    cards=0
    for record in status.values():
        cards+=len(record["worker"]["gpu"])
    for task,arch,blocks in (("1-1","M3-S",1),("6-3","M0-S",10),("6-3","M3-S",4)):
        values=[]
        for init in ("pretrained","scratch"):
            row=status.get(f"{task}-{arch}-{init}",{}).get("training")
            if row and row["windows_per_second"]>0:
                series=timings.get(f"{task}-{arch}-{init}",[])
                throughput=statistics.median(series[1:]) if len(series)>2 else row["windows_per_second"]
                values.append(row["world"]/throughput/blocks)
        if not values:raise ValueError(f"Missing observed throughput for {task} {arch}")
        rates[task,arch]=statistics.median(values)
    rows=[]
    for task,spec in tasks.items():
        epochs=100 if task[0] in "56" else 50
        count=census[task]["windows"]*epochs
        future=max(0,spec["target_ms"]+spec["target_start_ms"]) if spec["observed_future"] else 0
        for arch,length in (("M0-S",10),("M3-S",32)):
            blocks=[math.ceil((r["input_ms"]-future)/length)+math.ceil(future/length) for r in probes[task]]
            gpusec=rates["1-1","M3-S"] if max(blocks)==1 else rates["6-3",arch]
            hours=[b*gpusec*count/3600 for b in blocks]
            rows.append(dict(task=task,arch=arch,initializations=2,epochs=epochs,train_windows_per_run=count,
                             median_blocks=statistics.median(blocks),gpu_seconds_per_block=gpusec,
                             gpu_hours_pair=2*statistics.mean(hours),
                             short_probe_gpu_hours_pair=2*min(hours),long_probe_gpu_hours_pair=2*max(hours)))
    with (root/"compute-estimate.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary={k:round(sum(r[k] for r in rows)) for k in ("gpu_hours_pair","short_probe_gpu_hours_pair","long_probe_gpu_hours_pair")}
    summary.update(active_cards=cards,training_windows=sum(2*r["train_windows_per_run"] for r in rows),
                   ideal_parallel_days=round(summary["gpu_hours_pair"]/cards/24,1),
                   method="five real training-shot midpoint windows per task, per-block cost from 1-1 and 6-3; training only; not a confidence interval")
    (root/"compute-estimate.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    estimate(p.parse_args().root)
