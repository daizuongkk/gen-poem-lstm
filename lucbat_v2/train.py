"""Validation-only model selection; exact dataset fingerprints; optional CUDA AMP."""
from __future__ import annotations
import argparse,math,platform,time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from .common import read_json,write_json,sha256,resolve_device,seed_everything
from .data import PAD,UNK,content_hash
from .model import build_model

def collate(rows):
    x=[torch.tensor(s["tokens"][:-1],dtype=torch.long) for s in rows]
    y=[torch.tensor(s["tokens"][1:],dtype=torch.long) for s in rows]
    topics=torch.tensor([s["topic_id"] for s in rows],dtype=torch.long)
    return pad_sequence(x,batch_first=True,padding_value=PAD),pad_sequence(y,batch_first=True,padding_value=PAD),topics

def loader(data,split,cfg,device,shuffle=False):
    rows=read_json(Path(data)/f"{split}.json")
    g=torch.Generator().manual_seed(cfg["seed"]) if shuffle else None
    return DataLoader(rows,batch_size=cfg["batch_size"],shuffle=shuffle,collate_fn=collate,pin_memory=device.type=="cuda",generator=g,num_workers=0)

def epoch(model,dl,device,optimizer=None,scaler=None,clip=1.,amp=False,topic_dropout=0.):
    training=optimizer is not None;model.train(training)
    total=correct=known_n=known_correct=0;loss_sum=known_loss=0.
    for x,y,t in dl:
        x,y,t=x.to(device),y.to(device),t.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
            if topic_dropout:t=t.masked_fill(torch.rand(t.shape,device=device)<topic_dropout,0)
        with torch.set_grad_enabled(training),torch.autocast(device_type=device.type,enabled=amp,dtype=torch.float16 if device.type=="cuda" else torch.bfloat16):
            logits,_=model(x,t)
            target=y.reshape(-1);flat=logits.reshape(-1,logits.shape[-1])
            valid=target.ne(PAD);known=valid&target.ne(UNK);n=int(valid.sum())
            losses=nn.functional.cross_entropy(flat,target,ignore_index=PAD,reduction="none")
            loss=losses.sum()/n
        if training:
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=not amp)
            scaler.step(optimizer);scaler.update()
        with torch.no_grad():
            pred=flat.argmax(-1)
            loss_sum+=float(losses.sum());total+=n;correct+=int((pred.eq(target)&valid).sum())
            known_n+=int(known.sum());known_loss+=float(losses[known].sum());known_correct+=int((pred.eq(target)&known).sum())
    ce=loss_sum/total;kce=known_loss/known_n if known_n else None
    return {"loss":ce,"perplexity":math.exp(ce),"accuracy":correct/total,"targets":total,"known_loss":kce,
            "known_perplexity":math.exp(kce) if kce is not None else None,"known_accuracy":known_correct/known_n if known_n else None,"known_targets":known_n}

def save(state,path):
    tmp=path.with_suffix(".tmp");torch.save(state,tmp);tmp.replace(path)

def train(config,data,run,device_name="auto",conditional=True):
    cfg=read_json(config);d=Path(data);r=Path(run);r.mkdir(parents=True,exist_ok=True)
    if (r/"best.pt").exists():raise FileExistsError(f"New run directory required: {r}")
    stats=read_json(d/"stats.json")
    if any(cfg[k]!=stats[k] for k in ("seed","min_freq","min_tone")):raise ValueError("Config does not match preprocessing")
    for f in ("train.json","val.json","vocab.json","topics.json"):
        if sha256(d/f)!=stats["hashes"][f]:raise ValueError("Dataset artifact mismatch: "+f)
    vocab=read_json(d/"vocab.json");topics=read_json(d/"topics.json")
    seed_everything(cfg["seed"],cfg["cpu_threads"])
    device=resolve_device(device_name);amp=cfg["amp"] and device.type=="cuda"
    m=build_model(len(vocab),len(topics),cfg,conditional).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=3,min_lr=1e-5)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    tl,vl=loader(d,"train",cfg,device,True),loader(d,"val",cfg,device)
    meta={"config":cfg,"conditional":conditional,"vocab":vocab,"topics":topics,"data_sha":sha256(d/"stats.json"),"hashes":stats["hashes"],"content_hashes":stats["content_hashes"],"device":str(device),
          "amp":amp,"torch":str(torch.__version__),"python":platform.python_version(),"parameters":sum(p.numel() for p in m.parameters())}
    write_json(r/"metadata.json",meta);start=time.monotonic();history=[];best=float("inf");significant=best;stale=0;be=0
    print("Training",r.name,meta["parameters"],"parameters",device,flush=True)
    for e in range(1,cfg["epochs"]+1):
        tr=epoch(m,tl,device,opt,scaler,cfg["clip_norm"],amp,cfg["topic_dropout"] if conditional else 0.)
        va=epoch(m,vl,device);sched.step(va["loss"])
        history.append({"epoch":e,"train":tr,"val":va,"lr":opt.param_groups[0]["lr"],"elapsed_s":round(time.monotonic()-start,2)})
        print(e,round(tr["loss"],4),round(va["loss"],4),"ppl",round(va["perplexity"],2),flush=True)
        write_json(r/"history.json",history)
        state={"model":m.state_dict(),"epoch":e,"val_loss":va["loss"]}
        if va["loss"]<best:best=va["loss"];be=e;save(state,r/"best.pt")
        if va["loss"]<significant-cfg["min_delta"]:significant=va["loss"];stale=0
        else:stale+=1
        save({**state,"optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"scaler":scaler.state_dict()},r/"last.pt")
        if stale>=cfg["patience"]:break
    write_json(r/"training_summary.json",{"best_epoch":be,"best_val_loss":best,"epochs_run":len(history),"elapsed_s":round(time.monotonic()-start,2),"stop_reason":"early_stopping" if stale>=cfg["patience"] else "epoch_limit"})
    return r

def load(run,device_name="auto"):
    path=Path(run);meta=read_json(path/"metadata.json");cfg=meta["config"];seed_everything(cfg["seed"],cfg["cpu_threads"])
    device=resolve_device(device_name)
    model=build_model(len(meta["vocab"]),len(meta["topics"]),cfg,meta["conditional"]).to(device)
    model.load_state_dict(torch.load(path/"best.pt",map_location=device,weights_only=True)["model"]);model.eval()
    return model,meta,device

def test(run,data,device_name="auto"):
    model,meta,device=load(run,device_name);d=Path(data)
    stats=read_json(d/"stats.json")
    if meta["conditional"]:
        if sha256(d/"stats.json")!=meta["data_sha"] or sha256(d/"test.json")!=meta["hashes"]["test.json"]:raise ValueError("Conditional data version mismatch")
    else:
        # Vanilla ignores topic IDs; preserve actual lexical-label data fingerprint,
        # permit comparison only if final example content hashes + vocab are identical.
        if stats["content_hashes"]!=meta["content_hashes"] or sha256(d/"vocab.json")!=meta["hashes"]["vocab.json"]:
            raise ValueError("Vanilla content/vocab mismatch")
        if content_hash(read_json(d/"test.json"))!=meta["content_hashes"]["test"]:raise ValueError("Test content hash mismatch")
    return epoch(model,loader(d,"test",meta["config"],device),device)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",default="configs/gpu_6gb.json");p.add_argument("--data",default="data/processed");p.add_argument("--run",required=True);p.add_argument("--device",default="auto");p.add_argument("--baseline",action="store_true")
    a=p.parse_args();train(a.config,a.data,a.run,a.device,not a.baseline)
if __name__=="__main__":main()
