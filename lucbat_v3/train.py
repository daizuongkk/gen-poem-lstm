"""GPU-friendly training with exact corpus fingerprints, condition dropout and matched baselines."""
from __future__ import annotations
import argparse,math,time,platform
from pathlib import Path
from collections import Counter
import torch
from torch import nn
from torch.utils.data import DataLoader,WeightedRandomSampler
from torch.nn.utils.rnn import pad_sequence
from lucbat_v2.common import read_json,write_json,sha256,seed_everything,resolve_device
from lucbat_v2.data import PAD,UNK
from lucbat_v2.train import save
from .model import build

class TensorDataset(torch.utils.data.Dataset):
    def __init__(self,rows):
        self.rows=rows
        self.items=[(torch.tensor(r["tokens"][:-1]),torch.tensor(r["tokens"][1:]),torch.tensor(r["topic_id"]),torch.tensor(r["subtopic_id"]),torch.tensor(r["keyword_ids"] or [PAD]),torch.tensor(r["stage_ids"])) for r in rows]
    def __len__(self):return len(self.items)
    def __getitem__(self,i):return self.items[i]
def collate(items):
    x,y,p,s,k,z=zip(*items)
    return pad_sequence(x,batch_first=True),pad_sequence(y,batch_first=True),torch.stack(p),torch.stack(s),pad_sequence(k,batch_first=True),pad_sequence(z,batch_first=True)
def loader(data,split,cfg,dev,shuffle=False):
    rows=read_json(Path(data)/f"{split}.json");ds=TensorDataset(rows);g=torch.Generator().manual_seed(cfg["model_seed"]);sampler=None
    if shuffle and cfg.get("sampling")=="genre_balanced":
        cnt=Counter(r["genre"] for r in rows);maxcnt=max(cnt.values())
        weights=[min(cfg["genre_balance_cap"],math.sqrt(maxcnt/cnt[r["genre"]])) for r in rows]
        sampler=WeightedRandomSampler(weights,len(rows),replacement=True,generator=g)
    return DataLoader(ds,batch_size=cfg["batch_size"],shuffle=shuffle and sampler is None,sampler=sampler,pin_memory=dev.type=="cuda",num_workers=0,generator=g,collate_fn=collate)
def epoch(model,dl,device,cfg,optimizer=None,scaler=None,amp=False,condition="oracle"):
    train=optimizer is not None;model.train(train)
    # GPU accumulators: no per-batch host scalar conversions.
    metrics=torch.zeros(6,device=device,dtype=torch.float64)
    for batch in dl:
        x,y,p,s,k,z=[a.to(device,non_blocking=device.type=="cuda") for a in batch]
        if condition=="unknown":p=p*0;s=s*0;k=k*0;z=z*0
        elif condition=="parent":s=s*0;k=k*0;z=z*0
        if train:
            optimizer.zero_grad(set_to_none=True)
            # Dropping parent also drops subtopic to retain hierarchy.
            m=torch.rand(p.shape,device=device)<cfg["topic_dropout"];p=p.masked_fill(m,0);s=s.masked_fill(m,0)
            k=k.masked_fill(torch.rand(k.shape,device=device)<cfg["keyword_dropout"],PAD)
            z=z.masked_fill(torch.rand(z.shape,device=device)<cfg["stage_dropout"],0)
        with torch.set_grad_enabled(train),torch.autocast(device_type=device.type,enabled=amp,dtype=torch.float16 if device.type=="cuda" else torch.bfloat16):
            logits,_=model(x,p,s,k,z)
            target=y.reshape(-1);flat=logits.reshape(-1,logits.shape[-1]);valid=target.ne(PAD);known=valid&target.ne(UNK)
            losses=nn.functional.cross_entropy(flat,target,ignore_index=PAD,reduction="none")
            loss=losses.sum()/valid.sum().clamp_min(1)
        if train:
            scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),cfg["clip_norm"],error_if_nonfinite=not amp);scaler.step(optimizer);scaler.update()
        with torch.no_grad():
            pred=flat.argmax(-1);hit=pred.eq(target)
            values=torch.stack([losses.detach().sum(),valid.sum(),(hit&valid).sum(),(losses.detach()*known).sum(),known.sum(),(hit&known).sum()]).to(torch.float64)
            metrics+=values
    l,n,h,kl,kn,kh=metrics.cpu().tolist();l/=n;kl/=kn
    return {"loss":l,"perplexity":math.exp(l),"accuracy":h/n,"targets":int(n),"known_loss":kl,"known_perplexity":math.exp(kl),"known_accuracy":kh/kn,"known_targets":int(kn)}
def check_data(data,meta=None):
    d=Path(data);s=read_json(d/"stats.json")
    for filename,h in s["hashes"].items():
        if sha256(d/filename)!=h:raise ValueError(f"Data mismatch: {filename}")
    if meta and meta["data_sha"]!=sha256(d/"stats.json"):raise ValueError("Wrong dataset version")
    return s
def train(config,data,run,device="auto",mode="hierarchical"):
    cfg=read_json(config);stats=check_data(data);d=Path(data);r=Path(run)
    if any(cfg[k]!=stats[k] for k in ("seed","min_freq","min_tone")):raise ValueError("Configuration/preprocessing mismatch")
    if (r/"best.pt").exists():raise FileExistsError("Use a new run directory")
    r.mkdir(parents=True,exist_ok=True);seed_everything(cfg["model_seed"],cfg["cpu_threads"]);dev=resolve_device(device)
    amp=cfg["amp"] and dev.type=="cuda"
    meta={"schema_version":3,"model_type":mode,"conditional":mode!="vanilla","config":cfg,"data_sha":sha256(d/"stats.json"),"hashes":stats["hashes"],"device":str(dev),"amp":amp,"torch":str(torch.__version__),"python":platform.python_version()}
    meta.update({k:read_json(d/f"{k}.json") for k in ("vocab","topics","subtopics","stages")})
    m=build(meta).to(dev);meta["parameters"]=sum(p.numel() for p in m.parameters());write_json(r/"metadata.json",meta)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"]);sc=torch.amp.GradScaler("cuda",enabled=amp)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=3,min_lr=1e-5)
    tr=loader(d,"train",cfg,dev,True);va=loader(d,"val",cfg,dev)
    history=[];best=float("inf");significant=best;stale=0;be=0;start=time.monotonic()
    print("Training V3",mode,meta["parameters"],dev,flush=True)
    for e in range(1,cfg["epochs"]+1):
        a=epoch(m,tr,dev,cfg,opt,sc,amp);b=epoch(m,va,dev,cfg)
        sched.step(b["loss"]);history.append({"epoch":e,"train":a,"val":b,"lr":opt.param_groups[0]["lr"],"elapsed_s":round(time.monotonic()-start,2)})
        print(e,round(a["loss"],4),round(b["loss"],4),flush=True);write_json(r/"history.json",history)
        state={"model":m.state_dict(),"epoch":e,"val_loss":b["loss"]}
        if b["loss"]<best:best=b["loss"];be=e;save(state,r/"best.pt")
        save({**state,"optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"scaler":sc.state_dict()},r/"last.pt")
        if b["loss"]<significant-cfg["min_delta"]:significant=b["loss"];stale=0
        else:stale+=1
        if stale>=cfg["patience"]:break
    write_json(r/"training_summary.json",{"best_epoch":be,"best_val_loss":best,"epochs_run":len(history),"elapsed_s":round(time.monotonic()-start,2),"stop_reason":"early_stopping" if stale>=cfg["patience"] else "epoch_limit","selection":"validation token likelihood with target-derived weak controls, not semantic quality"})
    return r
def load(run,device="auto"):
    p=Path(run);meta=read_json(p/"metadata.json")
    if meta.get("schema_version")!=3:
        from lucbat_v2.train import load as old_load
        return old_load(run,device)
    cfg=meta["config"];seed_everything(cfg["model_seed"],cfg["cpu_threads"]);dev=resolve_device(device);model=build(meta).to(dev)
    model.load_state_dict(torch.load(p/"best.pt",map_location=dev,weights_only=True)["model"]);model.eval()
    return model,meta,dev
def test(run,data,device="auto"):
    model,meta,dev=load(run,device);check_data(data,meta);dl=loader(data,"test",meta["config"],dev)
    return {c:epoch(model,dl,dev,meta["config"],condition=c) for c in ("unknown","parent","oracle")}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",default="configs/gpu_6gb.json");p.add_argument("--data",default="data/processed");p.add_argument("--run",required=True);p.add_argument("--device",default="auto");p.add_argument("--mode",choices=["vanilla","parent","hierarchical"],default="hierarchical");a=p.parse_args();train(a.config,a.data,a.run,a.device,a.mode)
