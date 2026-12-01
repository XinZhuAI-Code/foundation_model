"""以同一炮级清单组批。目标保留原生时间、分量和缺失值。"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from .gentoka_native import read_signal, binned_context, channel_indices, role_window
from .gentoka_prepare import decode_runs
from .gentoka_protocol import RISK, PFV, GAS, TE, NE, soft_ttd


class Windows:
    def __init__(self,raw,protocol,prepared,task,split,stats=None):
        self.raw,self.task=raw,task
        self.spec=protocol["tasks"][task]
        self.slots=protocol["slots"]
        self.radial=protocol.get("radial",{})
        self.events=protocol["events"]
        self.columns={}
        for i,row in enumerate(self.slots["scalar"]):
            self.columns.setdefault(row[0],[]).append((i,row))
        self.shots=[]; self.cuts=[]; totals={}; observed_dims={}
        for p in sorted((prepared/split).glob("*.json")):
            r=json.loads(p.read_text())
            cuts=decode_runs(r["cuts"].get(task,[]))
            if not len(cuts): continue
            self.shots.append(r["shot"]);self.cuts.append(cuts)
            for name in self.spec["target"]:
                if name in r["dims"]:
                    observed_dims[name]=max(observed_dims.get(name,0),r["dims"][name])
            if stats is None:
                for k,v in r["stats"].items():totals[k]=totals.get(k,np.zeros(3))+v
        if not self.shots:raise ValueError(f"No windows for {task} {split}")
        self.offsets=np.r_[0,np.cumsum([len(c) for c in self.cuts])]
        self.stats=dict(stats or {})
        if stats is None:
            for k,(n,s,s2) in totals.items():
                if n:
                    mu=s/n
                    self.stats[k]=(float(mu),float(np.sqrt(max(0.,s2/n-mu**2))))
        self.target_dims={}
        self.target_channels={}
        for n in self.spec["target"]:
            if n==RISK:dim=1
            elif n in (GAS,PFV) and "target_channels" in self.spec:dim=len(self.spec["target_channels"])
            elif n in self.columns and any(row[3]=="named_channel" for _,row in self.columns[n]):
                labels=dict.fromkeys(row[5] for _,row in self.columns[n] if row[3]=="named_channel")
                self.target_channels[n]={label:col for col,label in enumerate(labels)}
                dim=len(self.target_channels[n])
            else:dim=observed_dims[n]
            self.target_dims[n]=dim

    def __len__(self):return int(self.offsets[-1])

    def coords(self,index):
        i=int(np.searchsorted(self.offsets,index,side="right")-1)
        return self.shots[i],int(self.cuts[i][index-self.offsets[i]])

    @lru_cache(maxsize=2)
    def load(self,shot):
        spec=self.spec
        names=set(spec["target"]+spec["history"]+spec["observed_future"])-{RISK}
        return {n:read_signal(self.raw/f"{shot}.zarr",n) for n in names}

    def scalar_slots(self,name,sig,selected):
        rows=self.columns.get("equilibrium/whmd" if name=="equilibrium/wmhd" else name,[])
        # 一个物理通道可能同时登记为有单位和单位空缺的槽；优先选有单位的版本。
        ordered=sorted(rows,key=lambda pair:bool(pair[1][2]))
        lookup={r[5]:i for i,r in ordered if r[3]=="named_channel"}
        numbered={r[5]:i for i,r in rows if r[3]=="column_index"}
        if sig.value.shape[1]==1 and len(rows)==1:return [rows[0][0]]
        result=[]
        for j in selected:
            lbl=sig.channels[j] if j<len(sig.channels) else None
            found=lookup.get(lbl,numbered.get(j))
            if found is None:raise ValueError(f"Unmapped native channel {name} {j} {lbl}")
            result.append(found)
        return result

    def scale(self,name,target=False):
        if target and name+"@"+self.task in self.stats:name+="@"+self.task
        mu,sd=self.stats[name]
        if not np.isfinite(sd) or sd<=0:
            if target:raise ValueError(f"Unusable train target scale {name}")
            sd=1.
        return mu,sd

    def __getitem__(self,index):
        shot,cut=self.coords(index)
        raw=self.load(shot);spec=self.spec;hist=spec["history_ms"]
        if spec.get("kind")=="non_markovian":
            first=min(raw[n].time[0] for n in spec["history"] if raw[n] is not None)
            hist=max(hist,cut-int(np.floor(1000*first)))
        end=max(0,spec["target_ms"]+spec["target_start_ms"]) if spec["observed_future"] else 0
        start=cut-hist
        scalar=np.full((hist+end,805),np.nan,np.float32)
        profile=np.full((hist+end,18,65),np.nan,np.float32)
        for role,items in (("history",spec["history"]),("future",spec["observed_future"])):
            for n in items:
                sig=raw[n]
                # 5-1 的 LCFS 是可选条件。与未提供该场的炮采用相同的输入定义。
                if sig is None or n not in self.stats or n in ("equilibrium/lcfs_r","equilibrium/lcfs_z"):continue
                lo,hi=role_window(spec,n,role,cut)
                if role=="history" and spec.get("kind")=="non_markovian":
                    lo=start
                if hi<=lo:continue
                cols=channel_indices(n,sig.channels,role=role,task=self.task)
                x=binned_context(sig,lo,hi,cols)
                mu,sd=self.scale(n)
                x=((x.astype(np.float64)-mu)/sd).astype(np.float32)
                if n in (TE,NE):
                    source=sig.radial
                    dest=np.asarray(self.radial[n])
                    p=self.slots["profile"].index(n)
                    for t,row in enumerate(x):
                        good=np.isfinite(source)&np.isfinite(row)
                        if good.sum()<2:continue
                        inds=np.argsort(source[good]);coords=source[good][inds]
                        profile[lo-start+t,p]=np.interp(dest,coords,row[good][inds],left=np.nan,right=np.nan)
                else:
                    indices=self.scalar_slots(n,sig,range(sig.value.shape[1]) if cols is None else cols)
                    scalar[lo-start:hi-start,indices]=x
        targets={}
        for n in spec["target"]:
            if n==RISK:
                event=self.events[str(shot)]
                y=0. if event is None else soft_ttd(event-cut/1000).item()
                targets[n]=(np.array([0],np.float32),np.array([[y]],np.float32))
                continue
            sig=raw[n];lo,hi=role_window(spec,n,"target",cut)
            t,y=sig.interval(lo,hi)
            cols=channel_indices(n,sig.channels,role="target",task=self.task)
            if cols is not None:y=y[:,cols]
            if n in self.target_channels:
                mapping=self.target_channels[n]
                if len(sig.channels)!=y.shape[1]:
                    raise ValueError(f"Missing target channel coordinates for {n} on shot {shot}")
                aligned=np.full((len(y),len(mapping)),np.nan,np.float32)
                aligned[:,[mapping[c] for c in sig.channels]]=y
                y=aligned
            mu,sd=self.scale(n,target=True)
            y=((y.astype(np.float64)-mu)/sd).astype(np.float32)
            targets[n]=(((t*1000-lo)/(hi-lo)).clip(0,1).astype(np.float32),y)
        return (shot,cut,scalar,profile,targets)
