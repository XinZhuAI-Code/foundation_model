"""冻结 GenToka 的任务输入、时间范围、炮级划分和监督标签。时间以毫秒表示。"""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

REVISION = "146b0a0f87380bb16817f2e8758e84ce79ed45d0"
IP = "summary/ip"
PF = "pf_active/coil_current"
SOL = "pf_active/solenoid_current"
PFV = "pf_active/coil_voltage"
GAS = "gas_injection/valve_voltage"
NE = "thomson_scattering/n_e"
TE = "thomson_scattering/t_e"
DALPHA = "spectrometer_visible/filter_spectrometer_dalpha_voltage"
SXRL = "soft_x_rays/horizontal_cam_lower"
SXRU = "soft_x_rays/horizontal_cam_upper"
LINE = "interferometer/n_e_line"
RISK = "event/soft_ttd"


def soft_ttd(seconds):
    seconds = np.asarray(seconds)
    bounded = np.clip(seconds, .010, .100)
    return np.where(seconds <= 0, np.nan, np.where(seconds <= .010, 1.,
                    np.where(seconds > .100, 0., 1 / (1 + np.exp((bounded - .0525) / .015))))) 


def extensions(tasks):
    magnetics = [s for s in tasks["1-1"]["history"] if s.startswith("magnetics/")]
    common = magnetics + [PF, SOL, IP]
    operating = ["pulse_schedule/i_plasma", "pulse_schedule/n_e_line", "summary/power_nbi",
                 "gas_injection/total_injected", GAS]
    risk9 = [IP, LINE, "summary/power_radiated", DALPHA, SXRL, "equilibrium/q95",
             "equilibrium/li", "equilibrium/wmhd", "equilibrium/minor_radius"]
    def spec(history, duration, future, length, targets, stride=1):
        return dict(history=history, history_ms=duration, observed_future=future, target=targets,
                    target_start_ms=0, target_ms=length, stride_ms=stride, source="GenToka Table 4")
    tasks["5-1"] = spec(common + [PFV, "summary/power_nbi"],5,[PF,SOL,IP,"equilibrium/lcfs_r","equilibrium/lcfs_z"],25,[PFV])
    tasks["5-1"]["optional"] = ["summary/power_nbi","equilibrium/lcfs_r","equilibrium/lcfs_z"]
    tasks["5-1"]["future_coils"] = ["P2","P4","P5"]
    tasks["5-1"]["target_channels"] = ["P1","P2","P4","P5"]
    tasks["5-2"] = spec(common + [LINE,TE,NE] + operating,150,[NE],50,[GAS])
    tasks["5-2"]["short_history_ms"] = {TE:5, NE:5}
    tasks["5-3"] = spec([TE,NE,DALPHA,SXRL,SXRU] + operating,5,[DALPHA],50,[GAS])
    for key in ("5-2","5-3"):
        tasks[key]["target_channels"] = ["G1","G2","G3","G4","G11","G12"]
    for key, inputs in (("6-1",risk9),("6-2",[IP,LINE,DALPHA,SXRL,"equilibrium/minor_radius"]),("6-3",[IP])):
        tasks[key] = spec(inputs,100,[],0,[RISK],10)


def prepare(official, labels, extras, split_file, output):
    import yaml
    splits = json.loads(split_file.read_text(encoding="utf-8-sig"))
    by_shot = {int(s): k for k, rows in splits.items() for s in rows}
    if len(by_shot) != sum(map(len, splits.values())):
        raise ValueError("炮级划分有交集")
    tasks, overlap = {}, {}
    with ZipFile(official) as z:
        for n in sorted(z.namelist()):
            if not n.startswith("tokamark-"+REVISION+"/"):
                raise ValueError("TokaMark 归档版本不匹配")
            if "/tasks_configs/" in n and n.endswith(".yaml"):
                d = yaml.safe_load(z.read(n))
                signals = d["sources_and_signals"]
                seg = d["task_window_segmenter"]
                hist, act, target = [[ "/".join(pair) for pair in signals[k] or []]
                                     for k in ("input_name","actuator_name","output_name")]
                tasks[d["task_name"][5:]] = dict(history=list(dict.fromkeys(hist+act)),
                    history_ms=round(seg["input_length"]*1000), observed_future=act, target=target,
                    target_ms=round(seg["output_length"]*1000),target_start_ms=round(seg["delta"]*1000),
                    stride_ms=round(d["stride_window"]*1000), source=n.split("/src/")[-1],kind=d["task_type"])
            if n.endswith("data_splits.csv"):
                r=list(csv.DictReader(io.StringIO(z.read(n).decode())))
                overlap[Path(n).name]={k:sum(row[k].lower()=="true" and by_shot.get(int(row["shot_id"]))=="train"
                                              for row in r) for k in ("val","test")}
            if n.endswith("/metadata/dict_signals_stats.yaml"):
                native = {k.replace("-","/",1):dict(shape=v["values_shape"],dt=v["dt"]) for k,v in yaml.safe_load(z.read(n)).items()}
    if len(tasks)!=14:
        raise ValueError("缺少官方任务")
    extensions(tasks)
    with ZipFile(labels) as z:
        data=z.read("Mast-disruption-main/mast_labels_disruption.csv")
    with ZipFile(extras) as z:
        exclusions={int(s) for s in z.read("disruption_prediction-main/second_disruption.txt").split()}
    events={}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        shot=int(row["shot"])
        if row["label_status"]!="valid" or shot in exclusions or shot not in by_shot:
            continue
        positive={"0":False,"1":True}[row["is_disruptive"]]
        event=float(row["t_disruption_s"]) if positive else None
        if shot in events or (positive and not np.isfinite(event)):
            raise ValueError(f"无效炮号或事件时间 {shot}")
        events[shot]=event
    output.mkdir(parents=True, exist_ok=True)
    for name, obj in {"tasks":tasks,"signal-shapes":native, "events":events,"shot-splits":splits,
                      "cohort-audit":{"revision":REVISION,"paper_cohort_verified":False,
                       "pretraining_train_overlap":overlap,"labels_sha256":sha256(data).hexdigest(),
                       "excluded_secondary":sorted(exclusions),"fallback":"existing disjoint MAST v1 splits",
                       "eligible_shots_before_windows":{k:{"positive":sum(s in events and events[s] is not None for s in v),
                                                             "negative":sum(s in events and events[s] is None for s in v)} for k,v in splits.items()}}}.items():
        (output/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True),encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for k in ("official","labels","extras","splits","output"):
        parser.add_argument("--"+k,required=True,type=Path)
    a=parser.parse_args()
    prepare(a.official,a.labels,a.extras,a.splits,a.output)
