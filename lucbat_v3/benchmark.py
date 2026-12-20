"""Paired decoder ablation, exact candidate provenance and validation-only blind review export."""
from __future__ import annotations
import argparse,csv,hashlib,random,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from lucbat_v2.common import read_json,write_json,sha256
from lucbat_v2.decode import GenerationError
from lucbat_v2.poetics import form_metrics
from lucbat_v2.topics import plan as old_plan
from .train import load
from .decode import ControlDecoder
from .generate import settings,profile_for
from .quality import QualityScorer
from .review import export_method_review
MODES=["constrained_sample","legacy_beam","legacy_rerank","beam_new_rank","hybrid_lm","hybrid_rerank"]
def summarize(rows):
    report={}
    for mode in MODES:
        rs=[r for r in rows if r["mode"]==mode];ok=[r for r in rs if not r["error"]]
        n=len(rs);lines=[l for r in ok for l in r["lines"]];words=[w for l in lines for w in l];bi=[(a,b) for l in lines for a,b in zip(l,l[1:])]
        report[mode]={"attempts":n,"errors":n-len(ok),"strict":sum(r["form"]["strict"]["passed"] for r in ok)/max(1,n),"unique_poems":len({r["text"] for r in ok}),"distinct_1":len(set(words))/max(1,len(words)),"distinct_2":len(set(bi))/max(1,len(bi)),"warning_rate":sum(bool(r["warnings"]) for r in ok)/max(1,len(ok))}
        for k in ("topic","topic_full","coherence","adjacent_cosine","plan","coverage","repeat","raw_lm_mean_logp"):
            report[mode][k+"_mean"]=float(np.mean([r["components"][k] for r in ok])) if ok else None
    return report
def save_blind(out,candidates,split):
    review=[];keys={};rng=random.Random(431)
    by=defaultdict(list)
    for c in candidates:by[(c["prompt_id"],c["seed"])].append(c)
    for vals in by.values():
        # Select a manageable, diverse audit subset: top by LM, topic, rank and seeded random.
        selected={}
        for k in ("topic","raw_lm_mean_logp","coherence","rank_score"):
            for v in sorted(vals,key=lambda r:-r.get(k,r["components"].get(k,0)))[:2]:selected[v["id"]]=v
        copy=list(vals);rng.shuffle(copy)
        for v in copy[:4]:selected[v["id"]]=v
        review.extend(selected.values())
    rng.shuffle(review)
    with (out/"human_review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["blind_id","theme","poem","reviewer","fluency_1_5","coherence_1_5","theme_1_5","imagery_1_5","notes"])
        for i,r in enumerate(review,1):
            b=f"P{i:05d}";keys[b]=r["id"];w.writerow([b,r["theme"],r["text"],"","","","","",""])
    write_json(out/"human_review_key.json",{"split":split,"ids":keys})
def benchmark(run,output,bank="configs/prompts.json",split="validation",device="auto",backend="embedding",local_only=False,quick=False,width=12,samples=48,seeds=(101,102,103),profile=None):
    if split not in ("validation","challenge"):raise ValueError("Split must be validation or challenge")
    if profile and split=="validation":raise ValueError("Validation benchmark must be uncalibrated before fitting")
    run=Path(run);out=Path(output)
    if (out/"evaluation.json").exists():raise FileExistsError("Use a new output directory")
    out.mkdir(parents=True,exist_ok=True)
    m,meta,dev=load(run,device);sc=QualityScorer(backend,local_only=local_only)
    w,g,status=profile_for(profile,run,backend,sc.revision)
    if profile and read_json(profile)["prompt_bank_sha256"]!=sha256(bank):raise ValueError("Calibration belongs to a different prompt bank")
    prompts=read_json(bank)[split]
    if quick:prompts=prompts[:3];seeds=tuple(seeds[:1]);width=min(width,6);samples=min(samples,16)
    rows=[];candidates=[];start=time.monotonic()
    for r in prompts:
        theme=r["theme"];prefix=r["prefix"];n=r["lines"]
        parent,sub,kw,p=settings(theme,r["topic"],r["subtopic"],r["keywords"],n)
        for seed in seeds:
            d=ControlDecoder(m,meta,dev,sub,kw,p);chosen={};errors={};hybridinfo={}
            try:chosen["constrained_sample"]=d.sample(parent,prefix,n,True,seed)
            except GenerationError as e:errors["constrained_sample"]=str(e)
            try:
                legacy=d.pool(parent,prefix,n,width=width,pools=2,seed=seed);chosen["legacy_beam"]=legacy[0]
                old=sc.scorer.rank(legacy,theme,parent,kw,old_plan(parent,theme,kw,n))
                chosen["legacy_rerank"]=old[0]["candidate"]
                fair=d.rescore(legacy,parent,prefix);chosen["beam_new_rank"]=sc.rank(fair,theme,prefix,kw,p,w,g)[0]["candidate"]
            except GenerationError as e:
                for name in ("legacy_beam","legacy_rerank","beam_new_rank"):
                    if name not in chosen:errors[name]=str(e)
            try:
                pool,hybridinfo=d.hybrid(parent,prefix,n,width,samples,seed);rank=sc.rank(pool,theme,prefix,kw,p,w,g)
                chosen["hybrid_lm"]=pool[0];chosen["hybrid_rerank"]=rank[0]["candidate"]
                for z in rank:
                    c=z["candidate"];id_=hashlib.sha256(f"{r['id']}|{seed}|{c.text}".encode()).hexdigest()[:24]
                    candidates.append({"id":id_,"prompt_id":r["id"],"theme":theme,"seed":seed,"text":c.text,"components":z["components"],"rank_score":z["score"],"warnings":z["warnings"]})
            except GenerationError as e:
                for name in ("hybrid_lm","hybrid_rerank"):errors[name]=str(e)
            names=list(chosen);cs=d.rescore([chosen[k] for k in names],parent,prefix)
            parts=sc.scores(cs,theme,prefix,kw,p)
            for name,c,s in zip(names,cs,parts):
                flags=[]
                if s["topic"]<g["min_topic"]:flags.append("low_topic_proxy")
                if s["repeat"]>g["max_repeat"]:flags.append("high_repetition_proxy")
                rows.append({"prompt_id":r["id"],"theme":theme,"topic":parent,"subtopic":sub,"prefix":prefix,"n_lines":n,"seed":seed,"mode":name,"text":c.text,"lines":[list(l) for l in c.lines],"components":s,"form":form_metrics(c.lines,n),"warnings":flags,"error":None,"hybrid_pool":hybridinfo if name.startswith("hybrid") else None})
            for name,e in errors.items():rows.append({"prompt_id":r["id"],"theme":theme,"seed":seed,"mode":name,"text":"","lines":[],"components":{},"warnings":[],"form":form_metrics([],n),"error":e})
            print("Evaluated",r["id"],seed,len(chosen),"success",len(errors),"errors",hybridinfo,flush=True)
    protocol={"split":split,"quick":quick,"prompt_bank_sha256":sha256(bank),"prompts":prompts,"seeds":list(seeds),"checkpoint_sha256":sha256(run/"best.pt"),"run":str(run),"model_type":meta.get("model_type","v2_conditional" if meta.get("conditional") else "v2_vanilla"),"backend":backend,"revision":sc.revision,"device":str(dev),"width":width,"samples":samples,"quality_profile":status,"weights":w,"gates":g,"semantic_metrics":"descriptive same-encoder proxies; topic excludes supplied prefix; no independent human score; warning gate does not reject","elapsed_s":round(time.monotonic()-start,2)}
    result={"protocol":protocol,"generation":summarize(rows)}
    write_json(out/"samples.json",rows);write_json(out/"candidate_scores.json",candidates);write_json(out/"evaluation.json",result)
    save_blind(out,candidates,split)
    export_method_review(out,rows,split)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(12,5));names=list(result["generation"]);x=np.arange(len(names));gen=result["generation"]
    for j,k in enumerate(("topic_mean","coherence_mean","repeat_mean")):ax[0].bar(x+(j-1)*.24,[gen[n][k] or 0 for n in names],.24,label=k)
    ax[0].legend();ax[1].bar(x,[gen[n]["distinct_2"] for n in names],label="Distinct-2");ax[1].legend()
    for a in ax:a.set_xticks(x,names,rotation=30,ha="right");a.set_ylim(0,1)
    fig.tight_layout();fig.savefig(out/"ablation.png",dpi=150);plt.close(fig)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--output",required=True);p.add_argument("--bank",default="configs/prompts.json");p.add_argument("--split",choices=["validation","challenge"],default="validation");p.add_argument("--device",default="auto");p.add_argument("--backend",choices=["embedding","lexical"],default="embedding");p.add_argument("--local-only",action="store_true");p.add_argument("--quick",action="store_true");p.add_argument("--width",type=int,default=12);p.add_argument("--samples",type=int,default=48);p.add_argument("--seeds",nargs="+",type=int,default=[101,102,103]);p.add_argument("--profile");a=p.parse_args();benchmark(a.run,a.output,a.bank,a.split,a.device,a.backend,a.local_only,a.quick,a.width,a.samples,a.seeds,a.profile)
