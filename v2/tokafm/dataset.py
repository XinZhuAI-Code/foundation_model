"""TokaFM v2.4 window reader and CPU DataLoader collation.

Window: {device: int, key: stable window identifier, fields: list[dict]}.
Each field covers one ten-tick chunk of one registry channel. Required keys are
mod (0/1/2), qty, chan, role (0..3), and values [...,10] on the canonical
spatial grid. A compact 2D frame [65,65] also requires t_idx. geom is the
registry's scaled [patches,5] coordinates; omit it for geometry-free channels.
kind selects the training objective: scalar, lcfs, profile, psi or j.
group assigns a field to a diagnostic group for group masking. A window may
provide mask_groups (lists of channel IDs to hide), including the complement
of a registry-defined magnetic/PF whitelist. Only eligible groups are sampled.

Frozen physical transform: (sign * raw / unit - center) / scale, optionally
followed by asinh. Inputs and labels use the same training-set statistics.
obs_valid, target_valid and weights may broadcast to the raw shape. Targets
default to the original observations, before artificial/causal masking.
obs_weight and qc_weight represent provenance and QC, family_count is the
registry count for that quantity. A window may supply boundary [10,32,2],
boundary_valid, and boundary_fields [64 descriptors, interleaved R/Z].
The boundary must already have the registry's canonical point ordering.

For causal samples pass cut_time, one-dimensional ticks on each input, and
broadcastable source_time/available_time. Known future commands additionally
use published_time; future_condition explicitly authorizes other schema inputs.
chunk is a signed time-block index [-10,15], 0 for pretraining.
Explicit queries are field descriptors in window['queries']; optional target,
target_valid and score_ticks refer to the OUTPUT slots (single forecasts use
slot zero). A query needs no observation. Omitting queries requests all fields.
The batch contains tensors and dictionaries only, suitable for recursive .to().

For example, loader = DataLoader(WindowDataset(paths), batch_size=8,
collate_fn=Collate(seed=42)). For evaluation supply explicit queries or fixed
artificial_mask arrays and use Collate(policy="none").
"""
import hashlib
from pathlib import Path

import torch
from torch.utils.data import Dataset


SPATIAL = ((), (65,), (65, 65))
PATCHES = (1, 13, 169)
POINTS = (10, 50, 250)
KINDS = ("scalar", "lcfs", "profile", "psi", "psi_edge", "j")
DEVICE_GEOMETRY = ((.85,.65,2.40),(1.85,.45,2.40),(.525,.35,1.75))


def profile_geometry(device, coordinate, axis):
    """Registry patch-center geometry given the 65 physical radial samples."""
    r0, _, box = DEVICE_GEOMETRY[device]
    centers = torch.as_tensor(axis,dtype=torch.float32).reshape(13,5)[:,2]
    if coordinate == "major_radius":
        centers = (centers-r0)/box
    elif coordinate == "psi_norm":
        centers = 2*centers.sqrt()-1
    elif coordinate == "profile_r":
        centers = 2*centers-1
    else:
        raise ValueError(f"unknown radial coordinate: {coordinate}")
    geometry = torch.zeros(13,5)
    geometry[:,4] = .9*centers
    return geometry


def section_geometry(device, r_axis, z_axis):
    """Z-major coordinates matching patchify on a canonical R/Z grid in metres."""
    r0, _, box = DEVICE_GEOMETRY[device]
    r = torch.as_tensor(r_axis,dtype=torch.float32).reshape(13,5)[:,2]
    z = torch.as_tensor(z_axis,dtype=torch.float32).reshape(13,5)[:,2]
    zz,rr = torch.meshgrid(z,r,indexing="ij")
    geometry = torch.zeros(169,5)
    geometry[:,0] = .9*(rr.flatten()-r0)/box
    geometry[:,1] = .9*zz.flatten()/box
    return geometry


def patchify(x, mod):
    """[..., spatial..., 10] -> [..., patches, points] in Z-major order."""
    if mod == 0:
        return x.unsqueeze(-2)
    if mod == 1:
        return x.unflatten(-2, (13, 5)).flatten(-2)
    x = x.unflatten(-3, (13, 5)).unflatten(-2, (13, 5))
    return x.transpose(-4, -3).flatten(-3).flatten(-3, -2)


def unpatchify(x, mod):
    if mod == 0:
        return x.squeeze(-2)
    if mod == 1:
        return x.unflatten(-1, (5, 10)).flatten(-3, -2)
    x = x.unflatten(-2, (13, 13)).unflatten(-1, (5, 5, 10))
    return x.transpose(-4, -3).flatten(-5, -4).flatten(-3, -2)


class WindowDataset(Dataset):
    """Sequence of window mappings or .pt paths holding tensor-only window dicts."""
    def __init__(self, windows):
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        item = self.windows[index]
        if isinstance(item, (str, Path)):
            item = torch.load(item, map_location="cpu", weights_only=True)
        return item


def transform(x, f, inverse=False):
    scale = float(f.get("scale", 1)) or 1.
    unit, sign = float(f.get("unit", 1)), float(f.get("sign", 1))
    center = float(f.get("center", 0))
    if unit <= 0 or scale <= 0 or sign not in (-1., 1.):
        raise ValueError("invalid frozen channel transform")
    x = x.double()
    if inverse:
        if f.get("asinh", False):
            x = x.sinh()
        return ((x * scale + center) * unit * sign).float()
    x = (x * (sign / unit) - center) / scale
    return (x.asinh() if f.get("asinh", False) else x).float()


def grid(value, f, dtype):
    shape = (*SPATIAL[f["mod"]], 10)
    x = torch.as_tensor(value, dtype=dtype)
    if f["mod"] == 2 and x.shape == (65, 65):
        frame = torch.zeros(shape, dtype=dtype)
        tick = int(f["t_idx"])
        if not 0 <= tick < 10:
            raise ValueError("t_idx outside ten-slot window")
        frame[..., tick] = x
        return frame
    return torch.broadcast_to(x, shape)


def observations(f, key, valid_key):
    x = torch.as_tensor(f[key])
    raw = grid(x, f, torch.float64)
    valid = grid(f.get(valid_key, True), f, torch.bool) & raw.isfinite()
    valid = valid & (raw.abs() < float(f.get("hard_abs_max",1e20)))
    values = transform(torch.where(valid,raw,0.), f)
    valid = valid & values.isfinite()
    if f["mod"] == 2 and x.ndim == 2:
        valid &= torch.arange(10) == int(f["t_idx"])
    return values, valid


def allowed(f, window):
    if "cut_time" not in window:
        return True
    cut = window["cut_time"]
    ticks = grid(f["ticks"], f, torch.float64)
    source = grid(f["source_time"], f, torch.float64)
    available = grid(f["available_time"], f, torch.float64)
    past = (ticks <= cut) & (source <= cut) & (available <= cut)
    if f.get("future_condition", False):
        return past | (ticks > cut)
    if f["role"] == 2 and "published_time" in f:
        return past | ((ticks > cut) & (grid(f["published_time"], f, torch.float64) <= cut))
    return past


def token_meta(f, device):
    mod = f["mod"]
    if mod in (1,2) and "geom" not in f:
        raise ValueError("spatial queries and inputs require registry patch-center coordinates")
    ids = [device, mod, f["qty"], f["chan"], f["role"], f.get("chunk", 0),
           f.get("horizon", 0), int("geom" in f)]
    limits = [(0, 5), (0, 2), (0, 159), (0, 1023), (0, 3), (-10, 15), (0, 100), (0, 1)]
    if ids[6] not in (0,10,20,50) or any(not lo <= val <= hi for val, (lo, hi) in zip(ids, limits)):
        raise ValueError(f"invalid registry or temporal id: {ids}")
    geometry = torch.as_tensor(f.get("geom", torch.zeros(PATCHES[mod], 5)), dtype=torch.float32)
    if geometry.shape != (PATCHES[mod], 5) or not geometry.isfinite().all():
        raise ValueError("geometry must contain five finite coordinates per patch")
    return torch.tensor(ids).expand(PATCHES[mod], -1), geometry


def window_fields(window):
    fields = list(window["fields"])
    if "boundary" in window:
        boundary = torch.as_tensor(window["boundary"])
        descriptors = window["boundary_fields"]
        if boundary.shape != (10,32,2) or len(descriptors) != 64:
            raise ValueError("expected boundary[10,32,2] and 64 registry descriptors")
        valid = torch.broadcast_to(torch.as_tensor(window["boundary_valid"]),boundary.shape)
        for i, descriptor in enumerate(descriptors):
            k, axis = divmod(i,2)
            fields.append(dict(descriptor,mod=0,kind="lcfs",values=boundary[:,k,axis],
                               obs_valid=valid[:,k,axis]))
    return fields


class Collate:
    """Use set_epoch before creating workers; mask choices depend on epoch and key."""
    def __init__(self, seed=42, policy="mixed", epoch=0):
        if policy not in ("mixed", "random", "group", "tail", "none"):
            raise ValueError(policy)
        self.seed, self.policy, self.epoch = seed, policy, epoch

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _sample(self, w):
        fields = window_fields(w)
        seed = hashlib.blake2b(f"{self.seed}:{self.epoch}:{w['key']}".encode(), digest_size=8)
        gen = torch.Generator().manual_seed(int.from_bytes(seed.digest(), "little"))
        draw = torch.rand((), generator=gen).item()
        policy = self.policy
        if policy == "mixed":
            policy = "random" if draw < .5 else ("group" if draw < .8 else "tail")
        ratios = torch.rand(3, generator=gen) * .2 + torch.tensor([.35, .45, .60])
        tail = int(torch.randint(2, 6, (), generator=gen))
        observed = []
        groups = []
        for f in fields:
            x, valid = observations(f, "values", "obs_valid")
            visible = valid & allowed(f, w)
            observed.append((x, visible, valid))
            if visible.any():
                groups.append(f.get("group", f["chan"]))
        groups = list(dict.fromkeys(groups))
        group = groups[int(torch.randint(len(groups), (), generator=gen))] if groups else None
        hidden_channels = None
        if policy == "group" and "mask_groups" in w:
            available = {f["chan"] for f,(_,v,_) in zip(fields,observed) if v.any()}
            choices = [set(g) for g in w["mask_groups"] if available.intersection(g)]
            if not choices and available:
                raise ValueError("no supplied mask group has visible data")
            hidden_channels = choices[int(torch.randint(len(choices),(),generator=gen))] if choices else set()
        inputs, queries = [], []
        for f, (x, eligible, original_valid) in zip(fields, observed):
            m = f["mod"]
            if "artificial_mask" in f:
                hidden = grid(f["artificial_mask"], f, torch.bool)
            elif policy == "random":
                live = patchify(eligible, m).any(-1).nonzero().flatten()
                perm = torch.randperm(len(live), generator=gen)
                blocks = torch.zeros(PATCHES[m], dtype=torch.bool)
                blocks[live[perm[:round(len(live) * ratios[m].item())]]] = True
                hidden = unpatchify(blocks[:, None].expand(-1, POINTS[m]), m)
            elif policy == "group":
                hide = f["chan"] in hidden_channels if hidden_channels is not None else group == f.get("group", f["chan"])
                hidden = torch.full_like(eligible, hide)
            elif policy == "tail":
                keep = False
                if f["role"] == 2 and "published_time" in f:
                    ticks = torch.as_tensor(f["ticks"])
                    cut = ticks[-tail-1]
                    keep = grid(f["published_time"],f,torch.float64) <= cut
                # Past slots that arrived late cannot be used in causal mode.
                if "cut_time" in w and "ticks" in f:
                    cut = min(w["cut_time"],torch.as_tensor(f["ticks"])[-tail-1].item())
                    eligible = eligible & allowed(f,dict(w,cut_time=cut))
                hidden = (torch.arange(10) >= 10 - tail) & ~torch.as_tensor(keep)
            else:
                hidden = torch.zeros_like(eligible)
            visible = eligible & ~hidden
            if visible.any():
                inputs.append((f, x.masked_fill(~visible, 0), visible))
            if "queries" not in w:
                queries.append((f, hidden, original_valid))
        if "queries" in w:
            queries = [(q, grid(q.get("score_ticks", torch.arange(10) == 0 if q.get("horizon",0) else True), q, torch.bool),
                        grid(q.get("target_valid", True), q, torch.bool)) for q in w["queries"]]
        return inputs, queries


    def __call__(self, windows):
        samples = [self._sample(w) for w in windows]
        batch = {}
        for target, name in enumerate(("inputs", "queries")):
            entries = [s[target] for s in samples]
            counts = [sum(PATCHES[f["mod"]] if target else int(patchify(v, f["mod"]).any(-1).sum())
                          for f, _, v in sample) for sample in entries]
            B, L = len(samples), max(counts, default=0)
            ids = torch.zeros(B, L, 8, dtype=torch.long)
            geom = torch.zeros(B, L, 5)
            offset = [0] * B
            branches = []
            for m, spatial in enumerate(SPATIAL):
                grouped = [[entry for entry in sample if entry[0]["mod"] == m] for sample in entries]
                C = max(map(len, grouped), default=0)
                shape = (B, C, *spatial, 10)
                rows = torch.full((B, C, PATCHES[m]), -1, dtype=torch.long)
                data = {"rows": rows, "value": torch.zeros(shape), "valid": torch.zeros(shape, dtype=torch.bool)}
                if target:
                    data.update(score=torch.zeros_like(data["valid"]), weight=torch.zeros(shape),
                                kind=torch.full((B,C), -1, dtype=torch.long))
                for b, sample in enumerate(grouped):
                    for c, (f, a, valid) in enumerate(sample):
                        meta, loc = token_meta(f, windows[b]["device"])
                        active = torch.ones(PATCHES[m], dtype=torch.bool) if target else patchify(valid,m).any(-1)
                        end = offset[b] + int(active.sum())
                        slots = slice(offset[b], end)
                        rows[b,c,active] = torch.arange(offset[b], end)
                        ids[b,slots], geom[b,slots] = meta[active], loc[active]
                        offset[b] = end
                        if not target:
                            data["value"][b,c], data["valid"][b,c] = a, valid
                            continue
                        key = "target" if "target" in f else "values"
                        if key in f:
                            y, target_valid = observations(f,key,"target_valid")
                            valid = target_valid & (valid if "target_valid" not in f else True)
                            data["value"][b,c] = y.masked_fill(~valid,0)
                            data["valid"][b,c] = valid
                            data["score"][b,c] = valid & a
                        kind = f.get("kind", ("scalar","profile","psi")[m])
                        if kind not in (("scalar","lcfs"),("profile",),("psi","j"))[m]:
                            raise ValueError(f"invalid loss kind {kind} for modality {m}")
                        data["kind"][b,c] = KINDS.index(kind)
                        family = f.get("family_count",1)
                        if family < 1:
                            raise ValueError("family_count must be positive")
                        weight = grid(f.get("obs_weight",1),f,torch.float32) * grid(f.get("qc_weight",1),f,torch.float32) / family
                        if not weight.isfinite().all() or (weight < 0).any():
                            raise ValueError("invalid observation weight")
                        data["weight"][b,c] = weight
                if not target and m:
                    # Original patch indices are retained for geometry and scattering.
                    legal = rows >= 0
                    local_width = 16 if m == 1 else 32 * ((PATCHES[m] + 31) // 32)
                    mask = torch.nn.functional.pad(legal,(0,local_width-PATCHES[m]))
                    data["local_mask"] = mask
                branches.append(data)
            assert counts == offset
            batch[name] = {"branches": branches, "ids": ids, "geom": geom,
                           "mask": torch.arange(L)[None,:] < torch.tensor(counts)[:,None]}
        return batch
