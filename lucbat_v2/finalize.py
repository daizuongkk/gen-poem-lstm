"""Finalize an intentionally stopped run from completed, validated epoch artifacts."""
from pathlib import Path
import argparse
import torch
from .common import read_json,write_json

def finalize(run,reason="user_stopped"):
    r=Path(run)
    if (r/"training_summary.json").exists():raise FileExistsError("Run already has summary")
    h=read_json(r/"history.json")
    best=torch.load(r/"best.pt",map_location="cpu",weights_only=True)
    last=torch.load(r/"last.pt",map_location="cpu",weights_only=True)
    expected=min(h,key=lambda row:row["val"]["loss"])
    if last["epoch"]!=h[-1]["epoch"] or best["epoch"]!=expected["epoch"]:
        raise ValueError("Checkpoint/history mismatch; cannot finalize reliably")
    summary={"best_epoch":best["epoch"],"best_val_loss":best["val_loss"],"epochs_run":len(h),"elapsed_s":h[-1]["elapsed_s"],"stop_reason":reason}
    write_json(r/"training_summary.json",summary);return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--reason",default="user_stopped");a=p.parse_args();print(finalize(a.run,a.reason))
