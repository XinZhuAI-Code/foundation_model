"""逐炮冻结任务切点与训练统计量；在同一目录重复执行会接续已经完成的炮。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from .gentoka_native import channel_indices,cuts_for,read_protocol,read_signal,role_window
from .gentoka_protocol import RISK, GAS, PFV


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.part")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf8")
    os.replace(tmp,path)


def moments(values):
    v=values[np.isfinite(values)].astype(np.float64)
    return [len(v),v.sum(),np.dot(v,v)] if len(v) else [0,0.,0.]


def finite_windows(sig, start, stop, cols):
    vals=sig.value if cols is None else sig.value[:,cols]
    observed=np.flatnonzero(np.isfinite(vals).any(axis=1))
    t=sig.time[observed]
    return np.searchsorted(t,stop/1000)>np.searchsorted(t,start/1000)


def prepare_shot(item, *, raw, out, protocol, tasks, stamp):
    split,shot=item
    dest=out/split/f"{shot}.json"
    if dest.is_file() and json.loads(dest.read_text())["stamp"]==stamp:
        return
    specs=protocol["tasks"]
    risk9=specs["6-1"]["history"]
    names=set()
    for k in tasks:
        spec=specs[k]
        names.update(spec["history"]+spec["observed_future"]+spec["target"])
        if k.startswith("6-"):
            names.update(risk9)
    directory=raw/f"{shot}.zarr"
    issues={}
    signals={n:read_signal(directory,n,issues) for n in sorted(names-{RISK})}
    source_dims={k:s.value.shape[1] for k,s in signals.items() if s is not None}
    stats={k:moments(s.value) for k,s in signals.items() if s is not None} if split=="train" else {}
    cuts_by_task={}
    skips={}
    for k in tasks:
        spec=specs[k]
        if k.startswith("6-") and str(shot) not in protocol["events"]:
            continue
        event=protocol["events"].get(str(shot))
        cuts=cuts_for(k,spec,signals,event,risk9)
        if not len(cuts):continue
        if k.startswith("6-"):
            for n in risk9:
                cuts=cuts[finite_windows(signals[n],cuts-100,cuts,None)]
        else:
            contains_input=np.zeros(len(cuts),bool)
            initial=cuts.copy()
            sparse_context=k[0] in "1234"
            for role,key in (("history","history"),("future","observed_future"),("target","target")):
                for n in spec[key]:
                    s=signals[n]
                    if s is None:continue
                    try: cols=channel_indices(n,s.channels,role=role,task=k)
                    except ValueError as exc:
                        cuts=cuts[:0];skips[k]=str(exc);break
                    if n in spec.get("optional",[]):continue
                    left,right=role_window(spec,n,role,0)
                    if sparse_context and role!="target":
                        if right>left:
                            contains_input |= finite_windows(s,initial+left,initial+right,cols)
                        continue
                    if right>left and len(cuts):
                        cuts=cuts[finite_windows(s,cuts+left,cuts+right,cols)]
                    if n in (GAS,PFV) and role=="target" and cols is not None and split=="train":
                        stats[n+"@"+k]=moments(s.value[:,cols])
            if sparse_context:
                cuts=cuts[np.isin(cuts,initial[contains_input])]
        if len(cuts):
            cuts_by_task[k]=[a.tolist() if len(a)<3 else [int(a[0]),int(a[-1]),int(spec["stride_ms"])]
                             for a in np.split(cuts,np.flatnonzero(np.diff(cuts)!=spec["stride_ms"])+1)]
    atomic_json(dest,dict(stamp=stamp,shot=shot,split=split,cuts=cuts_by_task,stats=stats,dims=source_dims,skips=skips,signal_issues=issues))


def decode_runs(runs):
    parts=[]
    for x in runs:
        if len(x)==3:
            start,stop,stride=x
            parts.append(np.arange(start,stop+1,stride,dtype=np.int32))
        else:
            parts.append(np.asarray(x,dtype=np.int32))
    return np.concatenate(parts) if parts else np.empty(0,np.int32)


def build(args):
    protocol=read_protocol(args.protocol)
    tasks=args.tasks.split(",") if args.tasks else sorted(protocol["tasks"])
    stamp=hashlib.sha256()
    for f in sorted(args.protocol.glob("*.json")):
        stamp.update(f.read_bytes())
    stamp.update(Path(__file__).read_bytes())
    stamp.update(Path(__file__).with_name("gentoka_native.py").read_bytes())
    stamp.update(",".join(tasks).encode())
    selected=[]
    for split,shots in protocol["shot-splits"].items():
        if args.smoke:
            # 单独的短测目录；固定抽取同一批炮供检查，保留正式测试集封存。
            if split=="test":continue
            positive=[s for s in shots if protocol["events"].get(str(s)) is not None and s<23000]
            negative=[s for s in shots if str(s) in protocol["events"] and protocol["events"][str(s)] is None and s<23000]
            shots=positive[:args.smoke]+negative[:args.smoke]
        selected.extend((split,s) for s in shots if s%args.parts==args.part)
    fn=partial(prepare_shot,raw=args.raw,out=args.output,protocol=protocol,tasks=tasks,stamp=stamp.hexdigest())
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(fn,selected,chunksize=2)):
            if (i+1)%50==0:print(f"{i+1}/{len(selected)}",flush=True)
    atomic_json(args.output/f"prepared-{args.part}-of-{args.parts}.json",dict(stamp=stamp.hexdigest(),count=len(selected),tasks=tasks,smoke=args.smoke))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("raw","protocol","output"):p.add_argument("--"+x,required=True,type=Path)
    p.add_argument("--tasks");p.add_argument("--smoke",type=int,default=0)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--part",type=int,default=0);p.add_argument("--parts",type=int,default=1)
    build(p.parse_args())
