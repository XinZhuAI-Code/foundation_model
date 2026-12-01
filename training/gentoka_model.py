"""复用 FusionMAE 编码器，将多个 10/32 ms 块接入原生输出时间轴。"""
import torch
from torch import nn
from torch.nn import functional as F
from .config import PRESETS
from .model import FusionMAE
from .gentoka_protocol import RISK


class Downstream(nn.Module):
    def __init__(self,arch,dims,spec,seed,weights=None):
        super().__init__()
        cfg=PRESETS[arch]
        trunk=FusionMAE(cfg,seed)
        for key in ("expand","decoder","scalar_head","profile_head","section_head"):
            delattr(trunk,key)
        if weights is not None:
            data=torch.load(weights,map_location="cpu",weights_only=False,mmap=True)
            wanted=trunk.state_dict().keys()
            trunk.load_state_dict({k:data["model"][k] for k in wanted},strict=True)
        self.trunk=trunk
        self.length=cfg.length
        self.future=max(0,spec["target_ms"]+spec["target_start_ms"]) if spec["observed_future"] else 0
        self.pool=nn.GRU(cfg.state,cfg.state,batch_first=True)
        self.names=list(dims)
        self.knots=max(2,min(128,spec["target_ms"]+1))
        self.rank=16
        self.heads=nn.ModuleList()
        self.spatial=nn.ParameterList()
        for k,d in dims.items():
            self.heads.append(nn.Linear(cfg.state,1 if k==RISK else self.rank*self.knots))
            self.spatial.append(nn.Parameter(torch.empty(self.rank,d).normal_(std=self.rank**-.5),
                                             requires_grad=k!=RISK))

    def forward(self,groups):
        by_sample={}
        states={}
        for ids,scalar,profile in groups:
            out,state=self._group(scalar,profile)
            for pos,j in enumerate(ids):
                by_sample[j]=[x[pos] for x in out]
                if getattr(self,"record_states",False):states[j]=state[pos].detach()
        if states:self.scored_states=torch.stack([states[i] for i in range(len(states))])
        return [by_sample[i] for i in range(len(by_sample))]

    def _group(self,scalar,profile):
        z=[]
        # 切点前后分别分块，明确隔离允许的未来动作或响应，末块补齐。
        cut=scalar.shape[1]-self.future
        for lo,hi in ((0,cut),(cut,scalar.shape[1])):
            for start in range(lo,hi,self.length):
                end=min(hi,start+self.length)
                s=F.pad(scalar[:,start:end],(0,0,0,self.length-end+start),value=float("nan"))
                p=F.pad(profile[:,start:end],(0,0,0,0,0,self.length-end+start),value=float("nan"))
                sec=s.new_zeros((s.shape[0],self.length,2,65,65))
                vals={"scalar":s.nan_to_num(),"profile":p.nan_to_num(),"section":sec}
                masks={"scalar":s.isfinite(),"profile":p.isfinite(),"section":torch.zeros_like(sec,dtype=torch.bool)}
                z.append(self.trunk.encode(vals,masks))
        _,state=self.pool(torch.stack(z,dim=1))
        return self.decode(state[0]),state[0]

    def decode(self,state):
        return [h(state).sigmoid() if n==RISK else
                (h(state).reshape(-1,self.knots,self.rank) @ space)
                for n,h,space in zip(self.names,self.heads,self.spatial)]


def sample_native(knots,times,ncols):
    # 输出在每个原生时间点取值；LCFS 和 Thomson 按炮保留原生点数。
    if knots.shape[1]!=ncols:
        knots=F.interpolate(knots[:,None,:],size=ncols,mode="linear",align_corners=True)[:,0]
    pos=times*(len(knots)-1)
    left=pos.long().clamp(0,len(knots)-1)
    right=(left+1).clamp(max=len(knots)-1)
    return torch.lerp(knots[left],knots[right],(pos-left)[:,None])
