"""读取 FAIR-MAST 原生时钟；分别截取许可的历史、未来观测和监督区间。"""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np

from .gentoka_protocol import GAS, IP, PF, PFV, RISK, soft_ttd


@dataclass
class Signal:
    time: np.ndarray
    value: np.ndarray
    channels: tuple
    radial: object = None

    def interval(self, lo_ms, hi_ms):
        lo, hi = np.searchsorted(self.time, [lo_ms/1000, hi_ms/1000])
        return self.time[lo:hi], self.value[lo:hi]


def read_signal(directory, name, issues=None):
    import zarr
    try:
        return _read_signal(directory,name)
    except (ValueError, KeyError, IndexError, FileNotFoundError, zarr.errors.ArrayNotFoundError) as exc:
        if issues is not None:
            issues[name]=f"{type(exc).__name__}: {exc}"
        return None


def _read_signal(directory, name):
    import zarr
    path = directory/name
    if name=="equilibrium/wmhd" and not path.is_dir():
        alt=directory/"equilibrium/whmd"
        if alt.is_dir():
            a=zarr.open_array(str(alt),mode="r")
            # 两个版本的 FAIR-MAST 使用不同的拼写，通过 UDA 量和单位识别同一通道。
            identity=str(a.attrs.get("uda_name","")).upper().replace("/","_")
            if "WPLASMD" in identity and str(a.attrs.get("units","")).lower() in ("j","joules","joule"):
                path=alt
    if not ((path/"zarr.json").is_file() or (path/".zarray").is_file()):
        return None
    a = zarr.open_array(str(path), mode="r")
    dims = a.attrs.get("_ARRAY_DIMENSIONS") or getattr(a.metadata, "dimension_names", ())
    times = [d for d in dims if d == "time" or d.startswith("time_")]
    if not times:
        # 部分炮只保留空的 EFIT 占位数组，没有原生时钟。
        return None
    if len(times) != 1:
        raise ValueError(f"Unrecognized time axis {path}: {dims}")
    clock_path=path.parent/times[0]
    if not ((clock_path/"zarr.json").is_file() or (clock_path/".zarray").is_file()):
        return None
    clock = zarr.open_array(str(clock_path), mode="r")
    units = str(clock.attrs.get("units","s")).strip().lower()
    scale = {"":1,"s":1,"sec":1,"seconds":1,"ms":.001,"us":1e-6,"µs":1e-6}[units]
    t = np.asarray(clock[:], np.float64)*scale
    v = np.moveaxis(np.asarray(a[:],np.float32), dims.index(times[0]),0)
    if len(t)!=len(v):
        raise ValueError(f"Inconsistent native clock {path}")
    if len(t)==0:
        return None
    channels = ()
    spatial_dims = [d for d in dims if d!=times[0]]
    if len(spatial_dims)==1 and "channel" in spatial_dims[0]:
        coord_path=path.parent/spatial_dims[0]
        exists=(coord_path/".zarray").is_file() or (coord_path/"zarr.json").is_file()
        if not exists and name!="spectrometer_visible/filter_spectrometer_dalpha_voltage":
            raise ValueError(f"Missing physical channel coordinates {coord_path}")
    if len(spatial_dims)==1 and "channel" in spatial_dims[0] and exists:
        c = zarr.open_array(str(path.parent/spatial_dims[0]),mode="r")[:]
        channels = tuple(x.decode().strip() if isinstance(x,bytes) else str(x).strip() for x in c)
        if len(channels)!=v.shape[1] or len(set(channels))!=len(channels):
            raise ValueError(f"Invalid channel coordinates {path}")
    keep=np.isfinite(t)
    t,v=t[keep],v[keep]
    if not len(t):
        return None
    order=np.argsort(t,kind="stable")
    if not np.all(order==np.arange(len(t))):
        t,v=t[order],v[order]
    keep=np.r_[True,np.diff(t)>0]
    v=v[keep].reshape(keep.sum(),-1)
    radial=None
    if name in ("thomson_scattering/t_e","thomson_scattering/n_e"):
        axis=path.parent/spatial_dims[0]
        if not ((axis/"zarr.json").is_file() or (axis/".zarray").is_file()):
            return None
        coord=zarr.open_array(str(axis),mode="r")
        radial=np.asarray(coord[:],dtype=float)
        unit=str(coord.attrs.get("units","m")).lower().strip()
        radial*= {"m":1.,"metre":1.,"cm":.01,"mm":.001,"":1.}[unit]
    return Signal(t[keep],v,channels,radial)


def channel_indices(name, names, *, role, task):
    if task=="5-1" and name==PF and role=="future":
        out=[i for i,x in enumerate(names) if re.search(r"(?:^|[^A-Z0-9])P[245]",x.upper())]
        if not all(any("P"+n in names[i].upper() for i in out) for n in "245"):
            raise ValueError(f"Missing PF response channels {names}")
        return out
    if name==PFV and task=="5-1":
        requested=("P1","P2","P4","P5")
    elif name==GAS and task in {"5-2","5-3"}:
        requested=("G1","G2","G3","G4","G11","G12")
    else:
        return None
    out=[]
    for item in requested:
        found=[i for i,x in enumerate(names) if re.search(r"(?<![A-Z0-9])"+item+r"(?![0-9A-Z])",x.upper())]
        if len(found)!=1:
            raise ValueError(f"Unresolved {name} {item}: {names}")
        out.append(found[0])
    return out


def role_window(spec,name,role,cut):
    if role=="history":
        return cut-spec.get("short_history_ms",{}).get(name,spec["history_ms"]),cut
    start=cut+spec["target_start_ms"]
    return (cut if role=="future" else start),start+spec["target_ms"]


def binned_context(signal, lo, hi, channels=None):
    """每格聚合本区间内的原生值；无采样的毫秒格保留缺失。"""
    width=signal.value.shape[1] if channels is None else len(channels)
    out=np.full((hi-lo,width),np.nan,np.float32)
    time,v=signal.interval(lo,hi)
    if not len(time):
        return out
    if channels is not None:
        v=v[:,channels]
    ticks=np.floor(time*1000-lo+1e-9).astype(int).clip(0,hi-lo-1)
    if len(set(ticks))==len(ticks):
        out[ticks]=v
    else:
        summed=np.zeros(out.shape,np.float64)
        counts=np.zeros(out.shape,np.int32)
        valid=np.isfinite(v)
        np.add.at(summed,ticks,np.where(valid,v,0))
        np.add.at(counts,ticks,valid)
        np.divide(summed,counts,out=out,where=counts>0)
    return out


def flattop(signal):
    y=np.abs(signal.value[:,0])
    active=np.isfinite(y)&(y>=200000)
    if not active.any():
        return None
    ind=np.flatnonzero(active & (y>=.9*y[active].max()))
    blocks=np.split(ind,np.flatnonzero(np.diff(ind)>1)+1)
    longest=max(blocks,key=len)
    return signal.time[longest[[0,-1]]]*1000


def cuts_for(task, spec, signals, event, risk9):
    risky=task.startswith("6-")
    required=risk9 if risky else list(dict.fromkeys(spec["history"]+spec["observed_future"]+spec["target"]))
    required=[n for n in required if n not in spec.get("optional",[])]
    if not risky and not task.startswith("5-"):
        # 原生监督要求所有请求目标有数据，条件通道允许缺失。
        available=[signals[n] for n in spec["history"] if signals.get(n) is not None]
        if not available or any(signals.get(n) is None for n in spec["target"]):
            return np.empty(0,np.int32)
        lo=min(s.time[0] for s in available)*1000+spec["history_ms"]
        lo=max(lo,max(signals[n].time[0]*1000-spec["target_start_ms"] for n in spec["target"]))
        hi=min(signals[n].time[-1]*1000-spec["target_start_ms"]-spec["target_ms"] for n in spec["target"])
        stride=spec["stride_ms"]
        return np.arange(int(np.ceil(lo/stride))*stride,int(np.floor(hi))+1,stride,dtype=np.int32)
    if any(signals.get(n) is None for n in required):
        return np.empty(0,np.int32)
    if risky:
        bounds=flattop(signals[IP])
        if bounds is None:
            return np.empty(0,np.int32)
        lo=max(bounds[0],max(signals[n].time[0]*1000 for n in required))+100
        hi=min(bounds[1],min(signals[n].time[-1]*1000 for n in required))
        if event is not None:
            hi=min(hi,np.nextafter(event,-np.inf)*1000)
    else:
        lo,hi=-np.inf,np.inf
        for role,names in (("history",spec["history"]),("future",spec["observed_future"]),("target",spec["target"])):
            for n in names:
                if n not in required: continue
                left,right=role_window(spec,n,role,0)
                if right<=left: continue
                sig=signals[n]
                lo=max(lo,sig.time[0]*1000-left)
                hi=min(hi,sig.time[-1]*1000-right)
    stride=spec["stride_ms"]
    return np.arange(int(np.ceil(lo/stride))*stride,int(np.floor(hi))+1,stride,dtype=np.int32)


def read_protocol(directory):
    return {key: json.loads((directory/(key+".json")).read_text(encoding="utf-8"))
            for key in ("tasks","shot-splits","events","signal-shapes")}
