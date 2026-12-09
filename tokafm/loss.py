"""Six TokaFM reconstruction objectives on frozen-normalized outputs.

Use reconstruction_loss(predictions,batch) for one optimizer step on one rank.
For accumulation, first call step_denominators(all_microbatches, device=device)
once on every rank. Pass the same global_denominators to each backward call;
do not divide again by accumulation count. Skip the optimizer step collectively
if the global denominator vector is all zero.
"""
import torch
from torch import distributed as dist
from torch.nn import functional as F


NAMES = ("0d", "lcfs", "1d", "2d_psi_val", "2d_psi_edge", "2d_j")


def _terms(batch):
    """Yield loss index, point weights, selected mask, target grid and edge axis."""
    active = batch["inputs"]["mask"].any(-1)
    for mod, field in enumerate(batch["queries"]["branches"]):
        target = field["value"]
        kind = field["kind"]
        requested = (field["rows"][...,0] >= 0) & active[:,None]
        for k in ((0,1),(2,),(3,5))[mod]:
            use = ((kind == k) & requested).reshape(*kind.shape,*([1]*(target.ndim-2)))
            valid = field["valid"] & use
            score = valid & field["score"]
            weight = field["weight"]
            yield k,weight,score,target,mod,None
            if k == 3:
                for axis in (2,3):
                    # Adjacent samples in normalized grid coordinates (one cell).
                    left,right = _neighbors(valid,axis)
                    sl,sr = _neighbors(score,axis)
                    wl,wr = _neighbors(weight,axis)
                    yield 4,(wl+wr)*.5,left & right & (sl | sr),target,mod,axis


def _neighbors(x, axis):
    n = x.size(axis)-1
    return x.narrow(axis,0,n), x.narrow(axis,1,n)


@torch.no_grad()
def step_denominators(microbatches, device=None, *, synchronize=True):
    total = None
    for batch in microbatches:
        if total is None:
            total = torch.zeros(6,dtype=torch.float64,device=batch["inputs"]["mask"].device)
        for k,weight,keep,_,_,_ in _terms(batch):
            total[k] += weight[keep].sum(dtype=torch.float64)
    if total is None:
        raise ValueError("pass at least one microbatch on each rank")
    if device is not None:
        total = total.to(device)
    if synchronize and dist.is_available() and dist.is_initialized():
        dist.all_reduce(total)
    return total


def _error(k, pred, target):
    delta = pred-target
    if k == 0:
        return .7*F.huber_loss(pred,target,delta=2.,reduction="none") + .3*delta.abs()/(target.square()+.1**2).sqrt()
    if k == 1:
        return F.smooth_l1_loss(pred,target,beta=.2,reduction="none")
    if k == 3:
        return delta.square()/(target.square()+.1**2)
    if k == 4:
        return delta.abs()
    denom = target.abs()+.1 if k == 2 else (target.square()+.1**2).sqrt()
    return .6*F.smooth_l1_loss(pred,target,beta=.5,reduction="none") + .4*delta.abs()/denom


def loss_coefficients(dens):
    has_j = dens[5] > 0
    coef = dens.new_tensor([1., 1., 1., .9, .6, .75], dtype=torch.float32)
    coef[3:5] *= torch.where(has_j, .5, 1.)
    coef[5] *= has_j
    return coef


def reconstruction_loss(predictions, batch, global_denominators=None):
    """Return differentiable scalar and detached per-term accounting tensors."""
    if global_denominators is None:
        global_denominators = step_denominators([batch],device=predictions[0].device)
    dens = global_denominators.to(predictions[0].device)
    if dens.shape != (6,) or (dens < 0).any():
        raise ValueError("expected six nonnegative global denominators")
    zero = predictions[0].flatten()[:0].float().sum()
    nums = [zero]*6
    for k,weight,keep,target,mod,axis in _terms(batch):
        pred = predictions[mod]
        if pred.shape != target.shape:
            raise ValueError(f"prediction and label shape mismatch for modality {mod}")
        if axis is None:
            x,y = pred[keep].float(),target[keep].float()
        else:
            pl,pr = _neighbors(pred,axis)
            tl,tr = _neighbors(target,axis)
            x = pr[keep].float() - pl[keep].float()
            y = tr[keep].float() - tl[keep].float()
        nums[k] = nums[k] + (weight[keep].float()*_error(k,x,y)).sum()
    nums = torch.stack(nums)
    coef = loss_coefficients(dens)
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    safe = torch.where(dens>0,dens,1.).float()
    scalar = world * (coef * nums / safe * (dens>0)).sum()
    return scalar, {"numerators":nums.detach(),"global_denominators":dens.detach(),
                    "coefficients":coef.detach()}
