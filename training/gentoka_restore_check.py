"""用相同实炮窗口比较连续训练与第一步退出后恢复的双卡结果。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .gentoka_prepare import atomic_json


def check(a):
    args=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",
          "-m","training.gentoka_run","--task","1-1","--arch","M3-S","--init","scratch",
          "--raw",str(a.raw),"--protocol",str(a.protocol),"--data",str(a.data),
          "--batch","2","--global-batch","4","--smoke"]
    resumed=a.work/"restore-deterministic"/"resumed"
    clean=a.work/"restore-deterministic"/"continuous"
    subprocess.run(args+["--output",str(resumed),"--stop-after-updates","1"],check=True)
    interim=torch.load(resumed/"latest.pt",map_location="cpu",mmap=True,weights_only=False)
    assert (interim["updates"],interim["epoch"],interim["cursor"])==(1,0,4)
    del interim
    for dest in (resumed,clean):subprocess.run(args+["--output",str(dest)],check=True)
    def read(dest):return torch.load(dest/"latest.pt",map_location="cpu",mmap=True,weights_only=False)
    a1,b1=read(resumed),read(clean)
    diff=max((v-b1["model"][k]).abs().max().item() for k,v in a1["model"].items())
    arr=[json.loads((p/"smoke-metrics.json").read_text()) for p in (resumed,clean)]
    if diff>1e-5 or abs(arr[0]["nrmse"]-arr[1]["nrmse"])>1e-5:raise ValueError(f"Resume mismatch {diff} {arr}")
    for rank in range(2):
        name=f"scoring-states-{rank}.npy"
        np.testing.assert_allclose(np.load(resumed/name),np.load(clean/name),atol=1e-5)
    atomic_json(a.work/"provenance"/"restore-check.json",dict(max_weight_difference=diff,
                scores=[r["nrmse"] for r in arr],updates=a1["updates"],state_replay_ranks=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("protocol","raw","work","data"):p.add_argument("--"+name,type=Path,required=True)
    check(p.parse_args())
