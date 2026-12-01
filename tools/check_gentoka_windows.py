"""Exercise each downstream schema on early, central, and late admitted training shots."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from training.gentoka_native import read_protocol
from training.gentoka_windows import Windows


def check(raw,index,definitions):
    protocol=read_protocol(definitions)
    for key in ("slots","radial"):
        protocol[key]=json.loads((definitions/(key+".json")).read_text())
    out={}
    for task in protocol["tasks"]:
        ds=Windows(raw,protocol,index,task,"train")
        rows=[]
        for i in np.unique(np.linspace(0,len(ds.shots)-1,5,dtype=int)):
            window=int(ds.offsets[i]+len(ds.cuts[i])//2)
            shot,cut,s,p,y=ds[window]
            if not (np.isfinite(s).any() or np.isfinite(p).any()):
                raise ValueError(f"Empty conditioning: {task} {shot} {cut}")
            if not all(np.isfinite(values).any() for times,values in y.values()):
                raise ValueError(f"Empty target: {task} {shot} {cut}")
            rows.append(dict(shot=shot,cut_ms=cut,input_ms=len(s),native_points=
                             {n:int(np.isfinite(pair[1]).sum()) for n,pair in y.items()}))
        out[task]=rows
        ds.load.cache_clear()
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raw","index","protocol","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(check(a.raw,a.index,a.protocol),indent=2))
