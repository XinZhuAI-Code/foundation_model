"""运行一个 FusionMAE 下游配对作业，正式测试仅在验证选模完成后启动。"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from .gentoka_metrics import NativeScores,risk_scores
from .gentoka_model import Downstream,sample_native
from .gentoka_native import read_protocol
from .gentoka_prepare import atomic_json
from .gentoka_protocol import RISK,soft_ttd
from .gentoka_windows import Windows


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,value):
    tmp=path.with_suffix(".partial")
    torch.save(value,tmp)
    os.replace(tmp,path)


def ordered_indices(ds,seed,balanced):
    rng=np.random.default_rng(seed)
    if balanced:
        # 安全、过渡和紧迫区等量抽取；同一任务的两种初始化共享序列。
        pools=[[],[],[]]
        for i,(shot,cuts) in enumerate(zip(ds.shots,ds.cuts)):
            event=ds.events[str(shot)]
            y=np.zeros(len(cuts)) if event is None else soft_ttd(event-cuts/1000)
            for k,mask in enumerate((y==0,(y>0)&(y<1),y==1)):
                pools[k].extend(ds.offsets[i]+np.flatnonzero(mask))
        pools=[p for p in pools if p]
        ids=np.concatenate([rng.choice(p,size=int(np.ceil(len(ds)/len(pools))),replace=len(p)<len(ds)/len(pools)) for p in pools])
        rng.shuffle(ids)
        ids=ids[:len(ds)]
        # 保持抽样多重集与类别比例，用炮内小块减少远端原生数据重读。
        ids.sort()
        chunks=np.array_split(ids,max(1,int(np.ceil(len(ids)/64))))
        for chunk in chunks:rng.shuffle(chunk)
        return np.concatenate([chunks[i] for i in rng.permutation(len(chunks))])
    blocks=[]
    for i,cuts in enumerate(ds.cuts):
        ids=np.arange(len(cuts))+ds.offsets[i]
        for chunk in np.array_split(ids,max(1,int(np.ceil(len(ids)/128)))):
            rng.shuffle(chunk);blocks.append(chunk)
    return np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])


def validation_indices(ds,limit):
    if len(ds)<=limit:return np.arange(len(ds))
    rng=np.random.default_rng(54)
    queues=[list(rng.permutation(len(c))+ds.offsets[i]) for i,c in enumerate(ds.cuts)]
    out=[]
    while len(out)<limit:
        for j in rng.permutation(len(queues)):
            if queues[j]:out.append(queues[j].pop())
            if len(out)==limit:break
    return np.sort(out)


def compute(model,batch,names,device,*,details=False):
    # 按真实长度分别编码；每个 rank 每个 microbatch 只进入一次 DDP forward。
    groups={}
    for idx,s in enumerate(batch):groups.setdefault(len(s[2]),[]).append(idx)
    packed=[]
    for ids in groups.values():
        scalar,profile=[torch.as_tensor(np.stack([batch[j][k] for j in ids]),device=device) for k in (2,3)]
        packed.append((ids,scalar,profile))
    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        by_sample=model(packed)
    sample_terms=[]; records=[]; risk=[]
    for i,(shot,cut,_,_,target) in enumerate(batch):
        terms=[]
        for k,name in enumerate(names):
            time_coords,y=target[name]
            y=torch.as_tensor(y,device=device)
            if name==RISK:
                pred=by_sample[i][k].float().reshape(1,1)
                if details:risk.append((shot,cut,y.item(),pred.item()))
            else:
                pred=sample_native(by_sample[i][k].float(),torch.as_tensor(time_coords,device=device),y.shape[-1])
            valid=torch.isfinite(y)
            if not valid.any():continue
            loss=(pred[valid]-y[valid]).square().mean()
            terms.append(loss)
            if details:
                records.append((shot,name,loss.item()))
                if name in ("pf_active/coil_voltage","gas_injection/valve_voltage"):
                    for col in range(y.shape[-1]):
                        keep=valid[:,col]
                        if keep.any():records.append((shot,f"{name}#{col}",(pred[keep,col]-y[keep,col]).square().mean().item()))
        if terms:sample_terms.append(torch.stack(terms).mean())
    if not sample_terms:raise ValueError("No supervised target in batch")
    loss=torch.stack(sample_terms).mean()
    if not torch.isfinite(loss):raise FloatingPointError("Non-finite downstream loss")
    return loss,records,risk


@torch.no_grad()
def evaluate(model,ds,indices,batch,device,state_dir=None):
    model.eval();scores=NativeScores();component=NativeScores();risk=[]
    names=list(ds.target_dims)
    distributed=dist.is_initialized()
    if distributed:
        indices=np.array_split(indices,dist.get_world_size())[dist.get_rank()]
    model.record_states=state_dir is not None and RISK not in names
    state_file=None
    if model.record_states:
        rank=dist.get_rank() if distributed else 0
        state_file=state_dir/f"scoring-states-{rank}.npy"
        temporary=state_file.with_suffix(".partial")
        state_map=np.lib.format.open_memmap(temporary,mode="w+",dtype="<f4",
                                            shape=(len(indices),model.trunk.cfg.state))
    for offset in range(0,len(indices),batch):
        samples=[ds[int(i)] for i in indices[offset:offset+batch]]
        _,rows,part=compute(model,samples,names,device,details=True)
        if state_file is not None:
            state_map[offset:offset+len(samples)]=model.scored_states.float().cpu().numpy()
        for shot,n,mse in rows:(component if "#" in n else scores).add(shot,n,mse)
        risk.extend(part)
    model.record_states=False
    if state_file is not None:
        state_map.flush()
        del state_map
        os.replace(temporary,state_file)
    if distributed:
        def serial(scorer):
            return {s:dict(values) for s,values in scorer.data.items()}
        gathered=[None]*dist.get_world_size() if dist.get_rank()==0 else None
        dist.gather_object((serial(scores),serial(component),risk),gathered,dst=0)
        if gathered is None:return None,None
        scores,component,risk=NativeScores(),NativeScores(),[]
        for regular,by_component,rows in gathered:
            for scorer,payload in ((scores,regular),(component,by_component)):
                for shot,targets in payload.items():
                    for name,(total,count) in targets.items():
                        v=scorer.data[shot][name];v[0]+=total;v[1]+=count
            risk.extend(rows)
    result=scores.result()
    if component.data:result["components"]=component.result()
    if risk:
        arr=np.asarray(risk)
        result.update(risk_scores(arr[:,2],arr[:,3]))
    return result,risk


def run(a):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    world=int(os.environ.get("WORLD_SIZE","1"));rank=int(os.environ.get("RANK","0"))
    lrk=int(os.environ.get("LOCAL_RANK","0"))
    if world>1:dist.init_process_group("nccl",timeout=timedelta(hours=12))
    device=torch.device("cuda",lrk)
    torch.cuda.set_device(device)
    torch.manual_seed(54);random.seed(54);np.random.seed(54)
    protocol=read_protocol(a.protocol)
    for k in ("slots","radial"):protocol[k]=json.loads((a.protocol/(k+".json")).read_text())
    spec=protocol["tasks"][a.task]
    marks=list(a.data.glob("prepared-*-of-*.json"))
    if not marks:raise ValueError("Preparation incomplete")
    parts=int(marks[0].stem.split("-")[-1])
    if set(p.name for p in marks)!={f"prepared-{i}-of-{parts}.json" for i in range(parts)}:raise ValueError("Incomplete index partitions")
    receipts=[json.loads(p.read_text()) for p in marks]
    if len({r["stamp"] for r in receipts})!=1 or any(bool(r["smoke"])!=bool(a.smoke) or a.task not in r["tasks"] for r in receipts):raise ValueError("Wrong cohort")
    train=Windows(a.raw,protocol,a.data,a.task,"train")
    val=Windows(a.raw,protocol,a.data,a.task,"val",train.stats)
    isrisk=a.task.startswith("6-")
    special=isrisk or a.task.startswith("5-")
    epochs=2 if a.smoke else (100 if special else 50)
    weights=a.weights if a.init=="pretrained" else None
    if a.init=="pretrained" and not weights:raise ValueError("Missing pretrained weights")
    if a.init=="scratch" and a.weights:raise ValueError("Scratch may not load any checkpoint")
    model=Downstream(a.arch,train.target_dims,spec,54,weights).to(device)
    model.trunk.gradient_checkpointing=True
    a.output.mkdir(parents=True,exist_ok=True)
    config=dict(task=a.task,arch=a.arch,init=a.init,seed=54,epochs=epochs,world=world,batch=a.batch,
                global_batch=a.global_batch,deterministic=True,weights=str(weights) if weights else None,
                checkpoint_sha256=digest(weights) if weights is not None else None,
                source_sha256=hashlib.sha256(b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("gentoka*.py")) if f.name not in ("gentoka_campaign.py",))).hexdigest(),
                cohort=receipts[0]["stamp"],schema=spec,train_windows=len(train),val_windows=len(val),
                selection="final" if a.task.startswith("5-") else "val_nrmse",smoke=a.smoke)
    writer=None
    if rank==0:
        writer=SummaryWriter(str(a.output/"tb"))
    wrapper=DistributedDataParallel(model,device_ids=[lrk],find_unused_parameters=True) if world>1 else model
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    best=float("inf");start_epoch=0;updates=0;resume_cursor=0
    path=a.output/"latest.pt"
    if path.exists():
        resume=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        portable=dict(resume["config"],weights=config["weights"])
        if portable!=config:raise ValueError("Resume configuration mismatch")
        model.load_state_dict(resume["model"]);opt.load_state_dict(resume["optimizer"])
        best,start_epoch,updates=resume["best"],resume["epoch"],resume["updates"]
        resume_cursor=resume.get("cursor",0)
        del resume
    if rank==0:atomic_json(a.output/"config.json",config)
    def save_progress(epoch,cursor):
        save(path,dict(config=config,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                       cursor=cursor,updates=updates,best=best,normalization=train.stats))
    for epoch in range(start_epoch,epochs):
        torch.manual_seed(54+epoch*world+rank)
        model.train()
        align=special and epoch<(1 if a.smoke else 25)
        for n,param in model.trunk.named_parameters():
            interface=n.startswith(("input.","mask_tokens."))
            param.requires_grad_((interface if align else not interface) if special else True)
        peak=(.00075 if isrisk else .001) if special and not align else .0003
        ids=ordered_indices(train,54+epoch,isrisk)
        if a.smoke:ids=ids[:a.batch*world]
        tick=time.monotonic()
        for begin in range(resume_cursor if epoch==start_epoch else 0,len(ids),a.global_batch):
            group=ids[begin:begin+a.global_batch]
            torch.manual_seed(54+(epoch*len(train)+begin)*world+rank)
            step_tick=time.monotonic()
            summed=torch.zeros((),device=device)
            # 尾批按真实样本数归一，各 rank 保持相同步数。
            opt.zero_grad(set_to_none=True)
            for step in range(0,len(group),a.batch*world):
                portion=group[step+rank*a.batch:min(step+(rank+1)*a.batch,len(group))]
                count=len(portion)
                if not count:portion=group[:1]
                delay_sync=world>1 and step+a.batch*world<len(group)
                with wrapper.no_sync() if delay_sync else nullcontext():
                    loss,_,_=compute(wrapper,[train[int(j)] for j in portion],list(train.target_dims),device)
                    (loss*(count*world/len(group))).backward()
                summed+=loss.detach()*count
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            stage=(epoch-(1 if a.smoke else 25)) if special and not align else epoch
            warm=6 if special and not align else 1
            lr=peak*min(1.,(stage+(begin+len(group))/len(ids))/warm)
            for g in opt.param_groups:g["lr"]=lr
            opt.step();updates+=1
            if world>1:dist.all_reduce(summed)
            if writer:
                mean_loss=summed.item()/len(group)
                seconds=time.monotonic()-step_tick
                writer.add_scalar("train/loss",mean_loss,updates)
                writer.add_scalar("train/lr",lr,updates)
                writer.add_scalar("train/grad_norm",float(grad),updates)
                writer.add_scalar("train/windows_per_second",len(group)/seconds,updates)
                writer.add_scalar("train/gpu_hours_per_update",seconds*world/3600,updates)
                atomic_json(a.output/"training.json",dict(epoch=epoch+1,epoch_cursor=begin+len(group),
                    train_windows=len(train),updates=updates,world=world,seconds_per_update=seconds,
                    windows_per_second=len(group)/seconds,loss=mean_loss,
                    peak_gpu_mib=torch.cuda.max_memory_allocated(device)/2**20))
                if updates==1 or updates%a.save_every==0:
                    save_progress(epoch,begin+len(group))
                    writer.flush()
            if a.stop_after_updates==updates:
                if not a.smoke:raise ValueError("Early termination is available for restore tests only")
                if rank==0:
                    save_progress(epoch,begin+len(group))
                    writer.close()
                if world>1:
                    dist.barrier()
                    dist.destroy_process_group()
                return
        elapsed=time.monotonic()-tick
        vid=validation_indices(val, min(4,len(val)) if a.smoke else 3000)
        v,_=evaluate(model,val,vid,a.batch,device)
        if rank==0:
            writer.add_scalar("val/nrmse",v["nrmse"],updates);writer.flush()
            if v["nrmse"]<best or a.task.startswith("5-"):
                best=v["nrmse"]
                save(a.output/"selected.pt",dict(model=model.state_dict(),epoch=epoch+1,config=config))
            save_progress(epoch+1,0)
            atomic_json(a.output/"progress.json",dict(epoch=epoch+1,updates=updates,val_nrmse=v["nrmse"],
                        train_seconds=elapsed,seconds_per_update=elapsed/max(1,int(np.ceil(len(ids)/a.global_batch)))))
            print("epoch",epoch+1,"updates",updates,"val",v["nrmse"],flush=True)
        if world>1:dist.barrier()
    selected=torch.load(a.output/"selected.pt",map_location="cpu",weights_only=False,mmap=True)
    model.load_state_dict(selected["model"])
    selected_epoch=selected["epoch"]
    del selected
    test=val if a.smoke else Windows(a.raw,protocol,a.data,a.task,"test",train.stats)
    inds=validation_indices(test,4) if a.smoke else np.arange(len(test))
    result,risk=evaluate(model,test,inds,a.batch,device,a.output)
    if rank==0:
        if risk:
            np.savez_compressed(a.output/"risk-windows.npz",shot=[x[0] for x in risk],cut_ms=[x[1] for x in risk],
                                target=[x[2] for x in risk],prediction=[x[3] for x in risk])
        coords=np.array([test.coords(i) for i in inds],dtype="<i8")
        np.save(a.output/"scored-coordinates.npy",coords,allow_pickle=False)
        result.update(split="val-smoke" if a.smoke else "test",cohort=config["cohort"],windows=len(inds),
                      arch=a.arch,init=a.init,task=a.task,weights_sha256=config["checkpoint_sha256"],
                      selected_epoch=selected_epoch,scored_coordinates_sha256=digest(a.output/"scored-coordinates.npy"),
                      selected_sha256=digest(a.output/"selected.pt"),world=world,
                      prediction_encoding="risk-windows.npz" if isrisk else "scoring-states-{rank}.npy + selected.pt heads")
        atomic_json(a.output/("smoke-metrics.json" if a.smoke else "metrics.json"),result)
        writer.close()
    if world>1:dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("protocol","raw","data","output"):p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--task",required=True);p.add_argument("--arch",choices=["M0-S","M3-S"],required=True)
    p.add_argument("--init",choices=["scratch","pretrained"],required=True)
    p.add_argument("--weights",type=Path);p.add_argument("--smoke",action="store_true")
    p.add_argument("--batch",type=int,default=2);p.add_argument("--global-batch",type=int,default=2048)
    p.add_argument("--save-every",type=int,default=10)
    p.add_argument("--stop-after-updates",type=int)
    run(p.parse_args())
