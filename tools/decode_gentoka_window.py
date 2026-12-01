"""从评分断点和保存的逐窗状态解码一个窗口，输出物理单位的预测与目标。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.gentoka_model import Downstream,sample_native
from training.gentoka_native import read_protocol,role_window
from training.gentoka_run import digest
from training.gentoka_windows import Windows


def decode(a):
    record=json.loads((a.run/"metrics.json").read_text())
    coord=np.load(a.run/"scored-coordinates.npy",mmap_mode="r")
    wanted=np.flatnonzero((coord[:,0]==a.shot)&(coord[:,1]==a.cut_ms))
    if len(wanted)!=1:raise ValueError("Window is absent from the scored cohort")
    index=int(wanted[0])
    if record["task"].startswith("6-"):
        with np.load(a.run/"risk-windows.npz") as z:
            if (z["shot"][index],z["cut_ms"][index])!=(a.shot,a.cut_ms):raise ValueError("Risk row mismatch")
            output={k:z[k][index] for k in z.files}
        np.savez_compressed(a.output,**output)
        return
    protocol=read_protocol(a.protocol)
    for k in ("slots","radial"):protocol[k]=json.loads((a.protocol/(k+".json")).read_text())
    path=a.run/"selected.pt"
    if digest(path)!=record["selected_sha256"]:raise ValueError("Scoring checkpoint checksum mismatch")
    saved=torch.load(path,mmap=True,weights_only=False,map_location="cpu")
    stats=torch.load(a.run/"latest.pt",mmap=True,weights_only=False,map_location="cpu")["normalization"]
    task=record["task"]
    ds=Windows(a.raw,protocol,a.index,task,"test",stats)
    if ds.coords(index)!=(a.shot,a.cut_ms):raise ValueError("Native cohort differs from the scored index")
    dims={n:saved["model"][f"spatial.{i}"].shape[-1] for i,n in enumerate(ds.target_dims)}
    model=Downstream(record["arch"],dims,ds.spec,54).to("cuda").eval()
    model.load_state_dict(saved["model"])
    ends=np.cumsum([len(c) for c in np.array_split(np.arange(len(coord)),record["world"])])
    rank=int(np.searchsorted(ends,index,side="right"))
    states=np.load(a.run/f"scoring-states-{rank}.npy",mmap_mode="r")
    state=torch.tensor(states[index-(int(ends[rank-1]) if rank else 0)],device="cuda").unsqueeze(0)
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
        knots=model.decode(state)
    batch=ds[index]
    output={"shot":a.shot,"cut_ms":a.cut_ms}
    for n,tensor in zip(ds.target_dims,knots):
        t,y=batch[4][n]
        lo,hi=role_window(ds.spec,n,"target",a.cut_ms)
        pred=sample_native(tensor[0].float(),torch.as_tensor(t,device="cuda"),y.shape[1]).cpu().numpy()
        mu,sd=ds.scale(n,target=True)
        output[n+"__time_s"]=(lo+t.astype(float)*(hi-lo))/1000
        output[n+"__prediction"]=pred*sd+mu
        output[n+"__target"]=y*sd+mu
        output[n+"__valid"]=np.isfinite(y)
    np.savez_compressed(a.output,**output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("run","raw","index","protocol","output"):p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--shot",type=int,required=True)
    p.add_argument("--cut-ms",type=int,required=True)
    decode(p.parse_args())
