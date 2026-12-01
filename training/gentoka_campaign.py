"""在一台节点的空闲 GPU 上领取共享队列中的正式作业。"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from .gentoka_prepare import atomic_json


def available():
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True).split()
    return [i for row in query.splitlines() for i, uuid, used, util in [row.split(", ")]
            if uuid not in busy and int(used) < 128 and int(util) == 0]


def jobs(tasks):
    priority = ["6-3", "1-1", "5-1", "6-2", "6-1"]
    order = priority + [task for task in sorted(tasks) if task not in priority]
    return [(task,arch,init) for task in order for arch in ("M3-S","M0-S")
            for init in ("pretrained","scratch")]


def active_training(scope):
    for f in Path("/proc").glob("[0-9]*/cmdline"):
        try:cmd=f.read_bytes().split(b"\0")
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
        if b"torch.distributed.run" in cmd and b"training.gentoka_run" in cmd and b"--output" in cmd:
            output=Path(os.fsdecode(cmd[cmd.index(b"--output")+1]))
            if output.parent==scope:return True
    return False


def resume_release(work,protocol,config):
    current=protocol.parent
    if not config:return current
    for release in [current,*sorted((work/"releases").iterdir())]:
        files=sorted((release/"training").glob("gentoka*.py"))
        if not files:continue
        checksum=hashlib.sha256(b"".join(p.read_bytes() for p in files if p.name!="gentoka_campaign.py"))
        if checksum.hexdigest()==config["source_sha256"]:return release
    raise ValueError(f"Missing source release for {config['source_sha256']}")


def campaign(args):
    work = args.work
    scope = work/"formal"
    scope.mkdir(parents=True,exist_ok=True)
    (work/"locks").mkdir(exist_ok=True)
    tasks=json.loads((args.protocol/"tasks.json").read_text())
    queue=jobs(tasks)[args.node-1::6]
    while True:
        receipts=list(args.data.glob("prepared-*-of-6.json"))
        smoke=work/"smoke"
        if (len(receipts)!=6 or not (smoke/"pilot-d-ddp"/"smoke-metrics.json").is_file()
                or not (work/"provenance"/"restore-check.json").is_file()):
            time.sleep(20)
            continue
        if len(list(smoke.glob("smoke-*-a/smoke-metrics.json")))!=12:
            raise RuntimeError("Incomplete pilot validation")
        if active_training(scope):
            time.sleep(15)
            continue
        free=available()
        if not free:
            time.sleep(30)
            continue
        complete=0
        for task,arch,init in queue:
            name=f"{task}-{arch}-{init}"
            dest=scope/name
            if (dest/"metrics.json").exists() or (dest/"failed.json").exists():
                complete+=1
                continue
            with (work/"locks"/(name+".lock")).open("a+") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (dest/"metrics.json").exists() or (dest/"failed.json").exists():
                    continue
                prior=json.loads((dest/"config.json").read_text()) if (dest/"latest.pt").exists() else {}
                source=resume_release(work,args.protocol,prior)
                world=prior.get("world",len(free))
                if len(free)<world:continue
                cards=free[:world]
                batch=prior.get("batch",8 if task.startswith("1-") else 1 if task.startswith(("3-3","4-")) else 2)
                dest.mkdir(exist_ok=True)
                code=None
                for attempt in range(2):
                    atomic_json(dest/"worker.json",dict(node=args.node,host=socket.gethostname(),
                                gpu=cards,batch=batch,attempt=attempt+1,pid=os.getpid()))
                    cmd=[sys.executable,"-m","torch.distributed.run","--standalone",
                         f"--nproc-per-node={world}","-m","training.gentoka_run",
                         "--arch",arch,"--task",task,"--init",init,"--global-batch","2048",
                         "--batch",str(batch),"--raw",str(args.raw),"--data",str(args.data),
                         "--protocol",str(source/"protocol"),"--output",str(dest)]
                    if init=="pretrained":cmd+=["--weights",str(args.m0 if arch=="M0-S" else args.m3)]
                    log=dest/f"attempt-{time.time_ns()}.log"
                    print("starting",name,"on",cards,"microbatch",batch,flush=True)
                    with log.open("w") as out:
                        # 队列按节点静态分配。锁只协调同一台节点上的重复启动。
                        code=subprocess.run(cmd,cwd=source,env=dict(os.environ,PYTHONPATH=str(source),
                                            CUDA_VISIBLE_DEVICES=",".join(cards)),
                                            stdout=out,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),)).returncode
                    if code==0 and (dest/"metrics.json").exists():break
                    tail=log.read_bytes()[-100000:].decode(errors="replace")
                    if "out of memory" in tail.lower() and batch>1 and not (dest/"latest.pt").exists() and attempt==0:
                        batch=max(1,batch//2)
                        continue
                    atomic_json(dest/"failed.json",dict(exit_code=code,log=log.name,node=args.node,tail=tail[-3000:]))
                    break
                break
        else:
            if complete==len(queue):return
            time.sleep(25)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("work","protocol","raw","data","m0","m3"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--node",type=int,choices=range(1,7),required=True)
    campaign(parser.parse_args())
