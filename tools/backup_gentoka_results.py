"""将已评分的 GenToka 作业归档到本地，指标优先，断点分块续传并校验。"""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import subprocess
import sys,time


def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".partial-json")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
    os.replace(temp,path)


def sha(path):
    with path.open("rb") as file:return hashlib.file_digest(file,"sha256").hexdigest()


def sync(a):
    if a.transport:
        sys.path.insert(0,str(a.transport.resolve()))
        from link import remote_any
    else:
        from gentoka_transport import remote_any
    def prefix(remote_root):
        base=PurePosixPath(remote_root)
        return f"from pathlib import Path\nimport json,hashlib,sys\nbase=Path({str(base)!r})\n"
    def call(code,timeout=160):
        return remote_any(lambda remote_root:prefix(remote_root)+code,start=a.node-1,timeout=timeout)
    dest=a.destination.resolve()
    dest.mkdir(exist_ok=True,parents=True)
    ledger_file=dest/"verified-files.json"
    ledger=json.loads(ledger_file.read_text(encoding="utf8")) if ledger_file.exists() else {}
    scan="""rows=[]
for job in (base/'formal').glob('*'):
 if (job/'metrics.json').exists():continue
 for name in ('config.json','progress.json'):
  f=job/name
  if f.is_file():
   stat=f.stat();rows.append([f.relative_to(base).as_posix(),stat.st_size,stat.st_mtime_ns])
for f in (base/'provenance').glob('*'):
 if f.is_file() and not f.name.endswith('.partial'):
  stat=f.stat();rows.append([f.relative_to(base).as_posix(),stat.st_size,stat.st_mtime_ns])
for scope,final in [('formal','metrics.json'),('smoke','smoke-metrics.json')]:
 for marker in sorted((base/scope).glob('*/'+final)):
  job=marker.parent
  for f in job.rglob('*'):
   if f.is_file() and not f.is_symlink() and not f.name.endswith(('.partial','.part')):
    stat=f.stat();rows.append([f.relative_to(base).as_posix(),stat.st_size,stat.st_mtime_ns])
print(json.dumps(rows))
"""
    import msvcrt
    with (dest/"backup.lock").open("a+b") as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        while True:
            try:
                files=json.loads(call(scan))
                def priority(r):
                    path=r[0]
                    if path.endswith("metrics.json"):tier=0
                    elif path.endswith(".pt"):tier=4 if path.startswith("smoke/") else 2
                    elif "/scoring-states-" in path:tier=3
                    else:tier=1
                    return (tier,path.startswith("smoke/"),path)
                pending=[]
                for name,size,stamp in sorted(files,key=priority):
                    rel=PurePosixPath(name)
                    if rel.is_absolute() or ".." in rel.parts:raise ValueError(name)
                    local=dest/Path(*rel.parts)
                    if ledger.get(name,{}).get("version")==[size,stamp] and local.is_file() and local.stat().st_size==size:
                        continue
                    pending.append((rel,local,size,stamp))
                if not pending:
                    if a.once:return
                    time.sleep(a.poll);continue
                formal_changed=False
                for rel,path,size,stamp in pending:
                    name=rel.as_posix()
                    code="p=base/"+repr(name)+"\n"
                    part=path.with_name(path.name+".partial")
                    tag=path.with_name(path.name+".partial-version.json")
                    version=[size,stamp]
                    path.parent.mkdir(parents=True,exist_ok=True)
                    if not tag.exists() or json.loads(tag.read_text())!=version:
                        part.write_bytes(b"");atomic(tag,version)
                    offset=part.stat().st_size if part.exists() else 0
                    if offset>size:raise IOError(f"Invalid partial {path}")
                    chunk=call(code+f"assert (p.stat().st_size,p.stat().st_mtime_ns)==({size},{stamp})\nwith p.open('rb') as f:\n f.seek({offset});sys.stdout.buffer.write(f.read({min(32<<20,size-offset)}))\n")
                    if len(chunk)!=min(32<<20,size-offset):raise IOError(f"Short read {path}")
                    with part.open("ab") as f:f.write(chunk)
                    if part.stat().st_size==size:
                        expected=call(code+"with p.open('rb') as f:\n h=hashlib.sha256()\n for b in iter(lambda:f.read(4<<20),b''):h.update(b)\n print(h.hexdigest())").decode().strip()
                        actual=sha(part)
                        if actual!=expected:
                            part.write_bytes(b"");raise IOError(f"Checksum mismatch {name}")
                        if name.endswith("metrics.json"):
                            result=json.loads(part.read_text(encoding="utf8"))
                            if result["split"]!=("test" if rel.parts[0]=="formal" else "val-smoke"):
                                raise ValueError(f"Unexpected scoring split {name}")
                        os.replace(part,path);tag.unlink(missing_ok=True)
                        ledger[name]=dict(version=version,sha256=actual)
                        atomic(ledger_file,ledger)
                        print("verified",name,size,flush=True)
                        if rel.parts[0]=="formal" and rel.name=="progress.json":
                            progress=json.loads(path.read_text(encoding="utf8"))
                            atomic(dest/"validation"/rel.parts[1]/f"epoch-{progress['epoch']:03}.json",progress)
                        formal_changed |= (rel.parts[0]=="formal" and rel.name in
                                           ("metrics.json","scored-coordinates.npy","risk-windows.npz"))
                    if name.endswith(".pt") or size>(32<<20):
                        break  # 每个大文件块传完后重新检查是否出现新的测试指标
                table=[]
                for f in sorted((dest/"formal").glob("*/metrics.json")):
                    d=json.loads(f.read_text())
                    table.append({k:d.get(k) for k in ("task","arch","init","windows","nrmse","auroc","f1")})
                atomic(dest/"test-results.json",table)
                if formal_changed and a.paper_text:
                    subprocess.run([sys.executable,str(Path(__file__).with_name("report_gentoka_downstream.py")),
                        "--paper-text",str(a.paper_text),"--results",str(dest/"formal"),"--output",str(dest)],check=True)
            except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as e:
                print("backup retry",e,flush=True)
                if a.once:raise
                time.sleep(a.poll)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--transport",type=Path)
    p.add_argument("--node",type=int,default=1)
    p.add_argument("--once",action="store_true");p.add_argument("--poll",type=int,default=15)
    p.add_argument("--paper-text",type=Path)
    sync(p.parse_args())
