"""Freeze the original FusionMAE slot order and physical Thomson radii."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.dataset import make_batcher


def layout(view,output):
    slots=make_batcher(view).slots
    radial={}
    for p in sorted((view/"MAST/experiment/train").glob("*/shard-*/layout.json")):
        for field in json.loads(p.read_text())["fields"]:
            if field["path"] in ("thomson_scattering/n_e","thomson_scattering/t_e") and field.get("radial_grid_id"):
                values=field["coordinates"][field["axes"][0]]["values"]
                if len(values)!=65:raise ValueError(f"Expected 65 radial coordinates in {p}")
                radial[field["path"]]=values
        if len(radial)==2:break
    if len(radial)!=2 or len(slots["scalar"])!=805:raise ValueError("Incomplete MAST layout")
    output.mkdir(parents=True,exist_ok=True)
    for key,data in (("slots",slots),("radial",radial)):
        (output/(key+".json")).write_text(json.dumps(data),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--view",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    layout(a.view,a.output)
