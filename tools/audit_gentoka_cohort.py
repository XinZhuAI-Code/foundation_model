"""Count admitted shots and native target windows from sealed per-shot receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path


def audit(index,protocol):
    splits=json.loads((protocol/"shot-splits.json").read_text())
    tasks=json.loads((protocol/"tasks.json").read_text())
    events=json.loads((protocol/"events.json").read_text())
    parts=[json.loads(f.read_text()) for f in index.glob("prepared-*-of-*.json")]
    if len(parts)!=6 or len({p["stamp"] for p in parts})!=1:
        raise ValueError("All six matching partitions are required")
    stats={}
    stamps={p["stamp"] for p in parts}
    rejected={}
    issues=Counter()
    risk={}
    for split,expected in splits.items():
        admitted={t:{"shots":0,"windows":0} for t in tasks}
        seen=set()
        positive=negative=event_shots=0
        for f in (index/split).glob("*.json"):
            record=json.loads(f.read_text())
            shot=record["shot"]
            if shot in seen or record["stamp"] not in stamps or record["split"]!=split:
                raise ValueError(f"Invalid receipt {f}")
            seen.add(shot)
            cuts=record["cuts"]
            if cuts.get("6-1")!=cuts.get("6-2") or cuts.get("6-2")!=cuts.get("6-3"):
                raise ValueError(f"Unpaired risk windows on shot {shot}")
            if "6-1" in cuts:
                event=events[str(shot)]
                event_shots+=int(event is not None)
                for run in cuts["6-1"]:
                    times=range(run[0],run[1]+1,run[2]) if len(run)==3 else run
                    for cut in times:
                        pos=event is not None and 0<event-cut/1000<=.0525
                        positive+=int(pos)
                        negative+=int(not pos)
            for task,runs in cuts.items():
                admitted[task]["shots"]+=1
                admitted[task]["windows"]+=sum(len(r) if len(r)<3 else (r[1]-r[0])//r[2]+1 for r in runs)
            for task,reason in record["skips"].items():
                rejected.setdefault(task,{}).setdefault(reason,[]).append(shot)
            issues.update(record.get("signal_issues",{}).keys())
        if seen!=set(expected):raise ValueError(f"Incomplete {split} membership")
        stats[split]=admitted
        risk[split]=dict(positive_windows=positive,negative_windows=negative,disruptive_shots=event_shots)
    return dict(stamp=parts[0]["stamp"],admitted=stats,risk_classes=risk,
                candidate_shots={k:len(v) for k,v in splits.items()},
                inputs_with_invalid_metadata=dict(issues),named_channel_exclusions=rejected,
                paper_split_audit=json.loads((protocol/"cohort-audit.json").read_text()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("index","protocol","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(audit(a.index,a.protocol),ensure_ascii=False),encoding="utf8")
