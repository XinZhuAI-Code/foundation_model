"""Extract GenToka Tables 2–3, compare matched test runs and bootstrap by discharge."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


def paper_rows(text):
    tables={}
    for header,models in (("TokaMind    GenToka",("TokaMind","GenToka","GenToka scratch")),
                          ("LSTM       TokaMark-CNN",("LSTM","TokaMark-CNN"))):
        table=text.split(header,1)[1].split("\f",1)[0]
        task=None
        entries={}
        for line in table.splitlines():
            if "avg" in line:
                task=None
                continue
            match=re.match(r"\s*(?:Group\s+[1-6]\s+)?([1-6]-[1-5])\s+(NRMSE|AUROC)\b",line)
            if match:task,metric=match.groups()
            elif task and re.match(r"\s*F1\s",line):metric="F1"
            else:continue
            nums=re.findall(r"\b\d\.\d{4}\b",line)
            if len(nums)!=len(models):raise ValueError(line)
            entries[task,metric]=dict(zip(models,map(float,nums)))
        if len(entries)!=23:raise ValueError(f"Unexpected paper table length {len(entries)}")
        for key,values in entries.items():tables.setdefault(key,{}).update(values)
    return tables


def paper_components(text):
    rows={}
    table=text.split("Table 5:",1)[1].split("A.4",1)[0]
    for task,channel,baseline,model in re.findall(
            r"(?m)^\s*(5-[123])\s+(?:XDC_PF_F_)?([PG]\d+)\s+(\d\.\d{4})\s+(\d\.\d{4})",table):
        rows[task,channel]=(float(baseline),float(model))
    if len(rows)!=16:raise ValueError("Incomplete paper actuator component table")
    return rows


def write_rows(path,rows):
    tmp=path.with_suffix(".partial-csv")
    with tmp.open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def figures(output,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups=["Equilibrium reconstruction","Magnetic dynamics","Kinetic and diagnostic dynamics",
            "Extended-horizon dynamics","Actuator inversion","Disruption prediction"]
    for number,title in enumerate(groups,1):
        subset=[r for r in rows if r["task"].startswith(f"{number}-")]
        metrics=list(dict.fromkeys(r["metric"] for r in subset))
        fig,axes=plt.subplots(1,len(metrics),figsize=(6.8*len(metrics),4.7),squeeze=False,layout="constrained")
        for ax,metric in zip(axes[0],metrics):
            data=[r for r in subset if r["metric"]==metric]
            tasks=list(dict.fromkeys(r["task"] for r in data))
            x=np.arange(len(tasks))
            ref=[r for r in data if r["architecture"]=="M0-S"]
            ax.scatter(x,[r["GenToka"] for r in ref],marker="D",color="#393b3d",
                       label="GenToka (paper cohort)",s=40)
            for arch,color in (("M0-S","#08758a"),("M3-S","#c26722")):
                subset_arch=[r for r in data if r["architecture"]==arch]
                for init,mark,offset in (("pretrained","o",-.10),("scratch","^",.10)):
                    values=[r[init] if r[init] is not None else np.nan for r in subset_arch]
                    if np.isfinite(values).any():
                        ax.scatter(x+offset+(0.035 if arch=="M3-S" else -.035),values,s=62,
                                   color=color,marker=mark,label=f"{arch} {init}")
            ax.set_xticks(x,tasks)
            ax.set_xlabel("Task")
            ax.set_ylabel(f"{metric} ({'lower' if metric=='NRMSE' else 'higher'} is better)")
            ax.grid(axis="y",color="#dfe4e8")
            ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
            ax.legend(fontsize=8,loc="best")
        count=sum(r["pretrained"] is not None for r in subset if r["metric"]==metrics[0])
        count+=sum(r["scratch"] is not None for r in subset if r["metric"]==metrics[0])
        fig.suptitle(f"Group {number} · {title}\n{count}/{len(tasks)*4} FusionMAE test runs scored",fontsize=13)
        fig.savefig(output/f"group-{number}.png",dpi=180)
        plt.close(fig)


def confidence(first,second,metric,rng,repeats):
    if first["cohort"]!=second["cohort"]:raise ValueError("Different prepared cohorts")
    if first["scored_coordinates_sha256"]!=second["scored_coordinates_sha256"]:
        raise ValueError("Different test window identities")
    if set(first["per_shot"])!=set(second["per_shot"]):raise ValueError("Different shots")
    shots=sorted(first["per_shot"])
    if metric=="NRMSE":
        paired=np.array([first["per_shot"][s]-second["per_shot"][s] for s in shots])
        diffs=[rng.choice(paired,len(shots),replace=True).mean() for _ in range(repeats)]
    else:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from training.gentoka_metrics import risk_scores
        with np.load(first["file"].parent/"risk-windows.npz") as a, np.load(second["file"].parent/"risk-windows.npz") as b:
            for key in ("shot","cut_ms","target"):
                if not np.array_equal(a[key],b[key]):raise ValueError(f"Different risk {key}")
            y,p1,p2=a["target"],a["prediction"],b["prediction"]
            idx=[np.flatnonzero(a["shot"]==int(s)) for s in shots]
        diffs=[]
        for _ in range(repeats):
            ix=np.concatenate([idx[i] for i in rng.integers(0,len(shots),len(shots))])
            x=risk_scores(y[ix],p1[ix])[metric.lower()]
            z=risk_scores(y[ix],p2[ix])[metric.lower()]
            if x is not None and z is not None:diffs.append(x-z)
    return np.quantile(diffs,[.025,.975]).tolist() if diffs else [None,None]


def report(args):
    if args.pdf:
        from pypdf import PdfReader
        text="\f".join(p.extract_text(extraction_mode="layout") for p in PdfReader(args.pdf).pages)
    else:text=args.paper_text.read_text(encoding="utf8")
    reference=paper_rows(text)
    args.output.mkdir(exist_ok=True,parents=True)
    write_rows(args.output/"paper-reference.csv",[dict(task=t,metric=m,**d) for (t,m),d in reference.items()])
    found={}
    for f in args.results.glob("*/metrics.json"):
        d=json.loads(f.read_text(encoding="utf8"))
        if d["split"]!="test":continue
        coord=f.parent/"scored-coordinates.npy"
        if not coord.is_file():continue
        if hashlib.sha256(coord.read_bytes()).hexdigest()!=d["scored_coordinates_sha256"]:
            raise ValueError(f"Test coordinates checksum mismatch {f}")
        if d["task"].startswith("6-") and not (f.parent/"risk-windows.npz").is_file():continue
        key=d["task"],d["arch"],d["init"]
        if key in found:raise ValueError(f"Duplicate result {key}")
        found[key]=dict(d,file=f)
    rows=[]
    for (task,metric),paper in reference.items():
        for arch in ("M0-S","M3-S"):
            a,b=[found.get((task,arch,i)) for i in ("pretrained","scratch")]
            val=[r[metric.lower()] if r else None for r in (a,b)]
            ci=[None,None]
            delta=None
            if a and b and None not in val:
                delta=val[0]-val[1]
                ci=confidence(a,b,metric,np.random.default_rng(54),args.bootstrap)
            rows.append(dict(task=task,metric=metric,architecture=arch,pretrained=val[0],scratch=val[1],
                             pretrained_minus_scratch=delta,ci95_low=ci[0],ci95_high=ci[1],
                             test_windows=(a or b or {}).get("windows"),**paper))
    write_rows(args.output/"comparison.csv",rows)
    write_rows(args.output/"disruption.csv",[r for r in rows if r["task"].startswith("6-")])
    components=[]
    for (task,label),(baseline,model) in paper_components(text).items():
        labels=("P1","P2","P4","P5") if task=="5-1" else ("G1","G2","G3","G4","G11","G12")
        j=labels.index(label)
        for arch in ("M0-S","M3-S"):
            for init in ("pretrained","scratch"):
                d=found.get((task,arch,init))
                per=d["components"]["per_shot_target"] if d else {}
                vals=[v for shot in per.values() for k,v in shot.items() if k.endswith(f"#{j}")]
                components.append(dict(task=task,architecture=arch,initialization=init,channel=label,
                                       shots=len(vals) if d else None,nrmse=float(np.mean(vals)) if vals else None,
                                       paper_TokaMind=baseline,paper_GenToka=model))
    write_rows(args.output/"inverse-control-components.csv",components)
    group_rows=[]
    for group in ("1","2","3","4","1–4","5","6"):
        choices="1234" if group=="1–4" else group
        for arch in ("M0-S","M3-S"):
            for metric in (("AUROC","F1") if group=="6" else ("NRMSE",)):
                selected=[r for r in rows if r["task"][0] in choices and r["metric"]==metric and r["architecture"]==arch]
                line=dict(group=group,architecture=arch,metric=metric,tasks=len(selected))
                for key in ("pretrained","scratch","TokaMind","GenToka","GenToka scratch","LSTM","TokaMark-CNN"):
                    vals=[r[key] for r in selected if r[key] is not None]
                    if key in ("pretrained","scratch"):line[key+"_complete_tasks"]=len(vals)
                    line[key]=float(np.mean(vals)) if len(vals)==len(selected) else None
                group_rows.append(line)
    write_rows(args.output/"group-summary.csv",group_rows)
    if found:figures(args.output,rows)
    state={"formal_tests":len(found),"planned":80,"paired_tasks_within_architecture":
           sum((t,k,"scratch") in found for t,k,i in found if i=="pretrained")}
    (args.output/"comparison-status.json").write_text(json.dumps(state,indent=2),encoding="utf8")
    print(json.dumps(state))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    inp=parser.add_mutually_exclusive_group(required=True)
    inp.add_argument("--pdf",type=Path)
    inp.add_argument("--paper-text",type=Path)
    parser.add_argument("--results",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--bootstrap",type=int,default=1000)
    report(parser.parse_args())
