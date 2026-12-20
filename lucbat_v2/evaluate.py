"""Paired held-out test and decoder ablation, with blind human review artifacts."""
from __future__ import annotations
import argparse,csv,math,random
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from .data import UNK
from .common import read_json,write_json
from .train import load,test
from .decode import Decoder,GenerationError
from .semantic import SemanticScorer,repetition,MODEL_ID
from .topics import plan
from .poetics import form_metrics

PROTOCOL=[
 ("nỗi nhớ quê hương","quê hương","quê nhà",["dòng sông","mái nhà"]),
 ("tình yêu xa cách","tình yêu","tình người",["duyên","chờ mong"]),
 ("nhớ cha mẹ","gia đình","mẹ hiền",["mẹ","cha"]),
 ("thiên nhiên mùa xuân","thiên nhiên","mùa xuân",["hoa","gió"]),
 ("tình bạn tri kỷ","tình bạn","bạn hiền",["tri kỷ","bạn bè"]),
 ("non sông đất nước","đất nước","non sông",["giang sơn","quê hương"]),
 ("đời người và cuộc sống","cuộc sống","đời ta",["cuộc đời","năm tháng"]),
 ("nỗi nhớ đêm thu","nỗi nhớ","đêm thu",["nhớ thương","xa cách"]),
]

def bigram_metrics(train,test_rows,vocab_size,alpha=.1):
    unigram=Counter();bigram=defaultdict(Counter)
    for s in train:
        for x,y in zip(s["tokens"],s["tokens"][1:]):unigram[y]+=1;bigram[x][y]+=1
    cnt=np.array([unigram[i] for i in range(vocab_size)],float);u=(cnt+alpha)/(cnt.sum()+alpha*vocab_size)
    cache={};out={}
    for mode in ("unigram","bigram"):
        n=hits=known=kh=0;loss=kl=0.
        for s in test_rows:
            for x,y in zip(s["tokens"],s["tokens"][1:]):
                if mode=="unigram":p=u
                else:
                    if x not in cache:
                        a=np.array([bigram[x][i] for i in range(vocab_size)],float);cache[x]=(a+alpha)/(a.sum()+alpha*vocab_size)
                    p=cache[x]
                l=-math.log(p[y]);h=int(p.argmax()==y);n+=1;loss+=l;hits+=h
                if y!=UNK:known+=1;kl+=l;kh+=h
        out[mode]={"targets":n,"loss":loss/n,"perplexity":math.exp(loss/n),"accuracy":hits/n,"known_targets":known,"known_loss":kl/known,"known_perplexity":math.exp(kl/known),"known_accuracy":kh/known}
    return out

def blind_review(output,rows):
    order=list(range(len(rows)));random.Random(431).shuffle(order);keys={}
    with (output/"human_review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["id","theme","prefix","poem","fluency_1_5","coherence_1_5","theme_1_5","imagery_1_5","reviewer","notes"])
        for i,j in enumerate(order,1):
            row=rows[j];id_=f"P{i:03d}";keys[id_]={"mode":row["mode"],"seed":row["seed"],"error":row["error"]}
            w.writerow([id_,row["theme"],row["prefix"],row["text"],"","","","","",""])
    write_json(output/"human_review_key.json",keys)

def summarize(rows,train_rows):
    corpus_lines={tuple(l) for s in train_rows for l in s["lines"]}
    corpus_pairs={(tuple(s["lines"][i]),tuple(s["lines"][i+1])) for s in train_rows for i in range(0,len(s["lines"])-1,2)}
    report={}
    for mode in sorted({s["mode"] for s in rows}):
        rs=[s for s in rows if s["mode"]==mode];out={};totals=defaultdict(lambda:[0,0])
        for r in rs:
            for k,v in r["form"].items():totals[k][0]+=v["passed"];totals[k][1]+=v["total"]
        all_lines=[tuple(l) for r in rs for l in r["lines"] if l];pairs=[(tuple(r["lines"][i]),tuple(r["lines"][i+1])) for r in rs for i in range(0,len(r["lines"])-1,2) if r["lines"][i] and r["lines"][i+1]]
        words=[w for l in all_lines for w in l];bi=[x for l in all_lines for x in zip(l,l[1:])]
        out.update({"attempts":len(rs),"errors":sum(r["error"] is not None for r in rs),
            "form":{k:{"passed":a,"total":b,"rate":a/b} for k,(a,b) in totals.items() if b},
            "distinct_1":len(set(words))/max(1,len(words)),"distinct_2":len(set(bi))/max(1,len(bi)),
            "exact_train_line_copy_rate":sum(l in corpus_lines for l in all_lines)/max(1,len(all_lines)),
            "exact_train_pair_copy_rate":sum(p in corpus_pairs for p in pairs)/max(1,len(pairs))})
        for k in ("topic","coherence","plan","repeat","lm_mean_logp"):
            vals=[r["semantic"].get(k) for r in rs if r["error"] is None and r["semantic"].get(k) is not None]
            out[k+"_mean"]=float(np.mean(vals)) if vals else None
        report[mode]=out
    return report

def plots(out,lm,gen,conditional,baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for name,run in [("conditional",conditional),("vanilla",baseline)]:
        if not run:continue
        h=read_json(Path(run)/"history.json");axes[0].plot([x["epoch"] for x in h],[x["train"]["loss"] for x in h],label=name)
        axes[1].plot([x["epoch"] for x in h],[x["val"]["loss"] for x in h],label=name)
    for ax,title in zip(axes,("Train loss","Validation loss")):ax.set(title=title,xlabel="Epoch",ylabel="Nats/token");ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/"learning_curves.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5));names=list(gen);vals=[100*gen[n]["form"]["strict"]["rate"] for n in names]
    bars=ax.bar(names,vals,color="#0f766e");ax.bar_label(bars,fmt="%.0f");ax.set(ylabel="Strict form pass (%)",ylim=(0,115));ax.tick_params(axis="x",rotation=28)
    fig.tight_layout();fig.savefig(out/"form.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));vals=[x["perplexity"] for x in lm.values()];bars=ax.bar(lm.keys(),vals,color="#64748b");ax.bar_label(bars,fmt="%.1f");ax.set_ylabel("Test perplexity");ax.grid(axis="y",alpha=.2);fig.tight_layout();fig.savefig(out/"ppl.png",dpi=160);plt.close(fig)

def evaluate(conditional,baseline,data,output,device="auto",backend="embedding",quick=False,local_only=False,embedding_revision=None,width=None):
    d=Path(data);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    cm,cm_meta,cd=load(conditional,device);bm,bm_meta,bd=load(baseline,device)
    if cm_meta["content_hashes"]!=bm_meta["content_hashes"] or cm_meta["vocab"]!=bm_meta["vocab"]:raise ValueError("Baseline/conditional must use same dataset")
    if not cm_meta["conditional"] or bm_meta["conditional"]:raise ValueError("Provide conditional and vanilla runs in correct order")
    train_rows=read_json(d/"train.json");test_rows=read_json(d/"test.json")
    lm={"vanilla_lstm":test(baseline,data,device),"conditional_lstm":test(conditional,data,device),**bigram_metrics(train_rows,test_rows,len(cm_meta["vocab"]))}
    assert len({v["targets"] for v in lm.values()})==1
    ranker=SemanticScorer(backend,local_only=local_only,revision=embedding_revision)
    cdec,bdec=Decoder(cm,cm_meta,cd),Decoder(bm,bm_meta,bd)
    prompts=PROTOCOL[:4] if quick else PROTOCOL
    seeds=[101] if quick else [101,102,103]
    width=width or (8 if quick else 16);pools=2
    samples=[]
    for theme,topic,prefix,keywords in prompts:
        for seed in seeds:
            line_plan=plan(topic,theme,keywords,4);candidates={};errors={}
            for name,gen in (("vanilla_free",lambda:bdec.sample(topic,prefix,4,False,seed)),("vanilla_constrained",lambda:bdec.sample(topic,prefix,4,True,seed)),("conditional_sample",lambda:cdec.sample(topic,prefix,4,True,seed))):
                try:candidates[name]=gen()
                except GenerationError as e:errors[name]=str(e)
            try:
                pool=cdec.pool(topic,prefix,4,width=width,pools=pools,seed=seed)
                candidates["conditional_beam"]=pool[0]
                candidates["semantic_rerank"]=ranker.rank(pool,theme,topic,keywords)[0]["candidate"]
                candidates["planned_rerank"]=ranker.rank(pool,theme,topic,keywords,line_plan)[0]["candidate"]
            except GenerationError as e:
                for name in ("conditional_beam","semantic_rerank","planned_rerank"):
                    if name not in candidates:errors[name]=str(e)
            # Evaluate all selected modes with identical proxy scorer and same plan.
            names=list(candidates)
            parts=ranker.scores([candidates[n] for n in names],theme,topic,keywords,line_plan)
            for name,s in zip(names,parts):
                c=candidates[name]
                samples.append({"mode":name,"theme":theme,"topic":topic,"prefix":prefix,"seed":seed,"lines":[list(l) for l in c.lines],
                    "text":c.text,"error":None,"form":form_metrics(c.lines,4),"semantic":{**s,"repeat":repetition(c.lines),"lm_mean_logp":c.mean_logp}})
            for name,error in errors.items():samples.append({"mode":name,"theme":theme,"topic":topic,"prefix":prefix,"seed":seed,"lines":[],"text":"","error":error,"form":form_metrics([],4),"semantic":{}})
            print("Evaluated",theme,seed,"candidates",len(candidates),"errors",len(errors),flush=True)
    gen=summarize(samples,train_rows)
    result={"protocol":{"quick":quick,"prompts":prompts,"seeds":seeds,"beam_width":width,"pools":pools,
             "semantic_backend":backend,"embedding_model":MODEL_ID if backend=="embedding" else None,"embedding_revision":ranker.revision if backend=="embedding" else None,
             "semantic_metrics":"same scoring encoder; descriptive proxies, not independent human quality","human_ratings":"not conducted"},
             "language_models":lm,"generation":gen}
    write_json(out/"evaluation.json",result);write_json(out/"samples.json",samples);blind_review(out,samples);plots(out,lm,gen,conditional,baseline)
    print({k:round(v["perplexity"],2) for k,v in lm.items()},flush=True)
    print({k:(v["form"]["strict"]["rate"],v["topic_mean"]) for k,v in gen.items()},flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--conditional",required=True);p.add_argument("--baseline",required=True);p.add_argument("--data",default="data/processed");p.add_argument("--output",required=True);p.add_argument("--device",default="auto");p.add_argument("--semantic-backend",choices=["embedding","lexical"],default="embedding");p.add_argument("--quick",action="store_true");p.add_argument("--local-only",action="store_true");p.add_argument("--embedding-revision");p.add_argument("--width",type=int)
    a=p.parse_args();evaluate(a.conditional,a.baseline,a.data,a.output,a.device,a.semantic_backend,a.quick,a.local_only,a.embedding_revision,a.width)
if __name__=="__main__":main()
