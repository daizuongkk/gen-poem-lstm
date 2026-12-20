"""V3 data: frozen V2 test text/groups, source-local additions, versioned weak annotations."""
from __future__ import annotations
import argparse,csv,hashlib,copy,json,math
from collections import Counter, defaultdict
from pathlib import Path
from difflib import SequenceMatcher
from lucbat_v2.common import read_json,write_json,sha256
from lucbat_v2.corpus import verify
from lucbat_v2.data import recover,key,stanzas,SPECIAL,UNK,SPLITS
from lucbat_v2.poetics import tokenize
from .taxonomy import label,PARENTS,SUBTOPICS,STAGES,TAXONOMY

SOURCE_HINTS={"cadao_01":"gia đình","cadao_05":"gia đình","cadao_08":"gia đình","cadao_10":"gia đình","cadao_18":"gia đình","cadao_06":"tình yêu","cadao_07":"tình yêu","cadao_14":"tình yêu","cadao_16":"tình yêu","cadao_09":"nỗi nhớ","cadao_15":"cuộc sống","cadao_17":"cuộc sống"}
DEFAULT_VALIDATION_ADDITIONS=("mai_dinh","tre_coc")
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
def text_hash(rows):return digest([[r["id"],r["group"],r["source"],r["line"],r["lines"]] for r in rows])
def genre(row):return "folklore" if row["source"].startswith("cadao_") else "lyrical" if row["source"].startswith("tan_da_") else "narrative"
def merge(locked,manifest,extra_val=DEFAULT_VALIDATION_ADDITIONS,min_tone=5):
    locked=Path(locked);orig={k:read_json(locked/f"{k}.json") for k in SPLITS}
    stats=read_json(locked/"stats.json")
    for k in SPLITS:
        if sha256(locked/f"{k}.json")!=stats["hashes"][f"{k}.json"]:raise ValueError("Locked V2 split modified")
    entries=verify(manifest);manifest=Path(manifest)
    test_groups={r["group"] for r in orig["test"]};val_groups={r["group"] for r in orig["val"]}
    train_groups={r["group"] for r in orig["train"]}
    if not set(extra_val)<=train_groups or set(extra_val)&set(stats["train_reserved_groups"]):raise ValueError("Invalid validation additions")
    result={"test":copy.deepcopy(orig["test"]),"val":copy.deepcopy(orig["val"])+[copy.deepcopy(s) for s in orig["train"] if s["group"] in extra_val],"train":[copy.deepcopy(s) for s in orig["train"] if s["group"] not in extra_val]}
    old_pairs=[tuple(w for l in r["lines"][i:i+2] for w in l) for ss in orig.values() for r in ss for i in range(0,len(r["lines"]),2)]
    seen=set(old_pairs);reject=[];accepted=[];source_stats={};postings=defaultdict(set)
    for p in seen:
        for word in set(p):postings[word].add(p)
    for src in entries:
        if src.get("source_version")!="v3":continue
        if src["group"] in test_groups|val_groups|set(extra_val):raise ValueError("New source group conflicts with holdout")
        raw=(manifest.parent/src["file"]).read_text(encoding="utf-8")
        ps,rs=recover(raw,src,max(6,min_tone));reject.extend(rs);n=0
        for pair in ps:
            k=key(pair)
            # Compare to all prior train/val/test pairs to preserve holdout. Dataset is small.
            overlap=Counter(p for word in set(k) for p in postings[word])
            if k in seen or any(SequenceMatcher(None,p,k,autojunk=False).ratio()>=.90 for p,n in overlap.items() if n>=8):
                reject.append({"source":src["id"],"line":pair["line"],"reason":"duplicate_against_locked_or_new"});continue
            accepted.append(pair);seen.add(k);n+=1
            for word in set(k):postings[word].add(k)
        source_stats[src["id"]]={"accepted_pairs":n,"raw_lines":len(raw.splitlines())}
    new=stanzas(accepted);genres={s["id"]:s.get("genre","lyrical") for s in entries if s.get("source_version")=="v3"}
    for r in new:r["genre"]=genres[r["source"]]
    result["train"].extend(new)
    assert text_hash(result["test"])==text_hash(orig["test"])
    groups={k:{r["group"] for r in v} for k,v in result.items()}
    assert all(not groups[a]&groups[b] for a,b in (("train","val"),("train","test"),("val","test")))
    return result,source_stats,reject,text_hash(orig["test"])

def annotate(rows,embedding=False,local_only=False,embedding_device="cpu"):
    for rs in rows.values():
        for r in rs:
            r["v3_label"]=label(r["lines"],r.get("label"),SOURCE_HINTS.get(r["source"]))
            r["genre"]=r.get("genre",genre(r))
    if embedding:
        from lucbat_v2.semantic import SemanticScorer,DEFAULT_REVISION
        import numpy as np,torch
        torch.set_num_threads(3)
        sc=SemanticScorer("embedding",local_only=local_only,revision=DEFAULT_REVISION,model_device=embedding_device)
        names=[x for x in SUBTOPICS if x!="khác"]
        refs=[x.replace("/"," - ")+": "+", ".join(TAXONOMY[x.split("/")[0]][x.split("/")[1]]) for x in names]
        ref=sc._embed(refs)
        pending=[r for rs in rows.values() for r in rs if r["v3_label"]["status"]=="abstain"]
        for i in range(0,len(pending),48):
            b=pending[i:i+48];e=sc._embed([" ".join(w for l in r["lines"] for w in l) for r in b])
            for r,sim in zip(b,e@ref.T):
                order=np.argsort(-sim);score=float(sim[order[0]]);margin=score-float(sim[order[1]]);proposed=names[int(order[0])]
                r["v3_label"].update(embedding_proposal=proposed,embedding_score=score,embedding_margin=margin)
                if score>=.50 and margin>=.08:
                    r["v3_label"].update(parent=proposed.split("/")[0],subtopic=proposed,status="weak_embedding_v3")
            if (i//48)%10==0:print("V3 embedding labels",min(i+48,len(pending)),len(pending),flush=True)
# Extract observed, train-supported content phrases; not manual semantic keywords.
STOP=set("là và thì mà của ở với cho có một những các đã đang sẽ được lại cũng rằng nàng chàng ta tôi người này kia đó không chẳng biết làm gì chi sao bao nhiêu".split())
def weak_keywords(rows):
    def grams(r):
        return {tuple(l[i:i+n]) for l in r["lines"] for n in (2,3) for i in range(len(l)-n+1)
                if l[i] not in STOP and l[i+n-1] not in STOP}
    df=Counter(g for r in rows["train"] for g in grams(r));N=len(rows["train"])
    for rs in rows.values():
        for r in rs:
            a=r["v3_label"]
            if a["keywords"]:a["keyword_status"]="weak_taxonomy_evidence";continue
            choices=[g for g in grams(r) if 3<=df[g]<=max(3,int(.2*N))]
            # TF-IDF-style salience, observed phrase and train-only document frequency.
            choices.sort(key=lambda g:(-(math.log((N+1)/(df[g]+1))+.15*len(g)),g))
            chosen=[]
            for g in choices:
                if any(set(g)<=set(z) or set(z)<=set(g) for z in chosen):continue
                chosen.append(g)
                if len(chosen)==3:break
            a["keywords"]=[" ".join(g) for g in chosen]
            a["keyword_status"]="weak_observed_tfidf" if chosen else "abstain"
def apply_reviews(rows,path):
    if not path:return
    by_id={r["id"]:r for rs in rows.values() for r in rs};used=set()
    with open(path,encoding="utf-8-sig",newline="") as f:
        for a in csv.DictReader(f):
            if a.get("review_status")!="verified":continue
            id=a["id"]
            if id not in by_id or id in used:raise ValueError("Unknown/duplicate review ID")
            used.add(id);r=by_id[id];parent=a["reviewed_parent"].strip();sub=a["reviewed_subtopic"].strip() or "khác"
            kw=[z.strip() for z in a["reviewed_keywords"].split("|") if z.strip()]
            stages=[z.strip() for z in a["reviewed_stages"].split("|")]
            if parent not in PARENTS or sub not in SUBTOPICS or (sub!="khác" and not sub.startswith(parent+"/")):raise ValueError("Invalid reviewed topic")
            if len(stages)!=len(r["lines"]) or any(z not in STAGES for z in stages):raise ValueError("Invalid reviewed stage count/name")
            r["v3_label"].update(parent=parent,subtopic=sub,keywords=kw[:4],stages=stages,status="verified",stage_status="verified",keyword_status="verified")
def prepare(manifest="data/sources.json",locked="data/v2_locked",output="data/processed",seed=42,min_freq=2,min_tone=5,extra_val=DEFAULT_VALIDATION_ADDITIONS,reviews=None,embedding=False,local_only=False,embedding_device="cpu"):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    rows,added,reject,test_hash=merge(locked,manifest,extra_val,min_tone)
    annotate(rows,embedding,local_only,embedding_device);weak_keywords(rows);apply_reviews(rows,reviews)
    counts=Counter(w for r in rows["train"] for l in r["lines"] for w in l)
    vocab=SPECIAL+sorted([w for w,n in counts.items() if n>=min_freq],key=lambda w:(-counts[w],w));stoi={w:i for i,w in enumerate(vocab)}
    with (out/"review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["id","split","source","line","poem","genre","proposed_parent","proposed_subtopic","keywords","keyword_status","stages","label_status","evidence","embedding_proposal","embedding_score","embedding_margin","review_status","reviewed_parent","reviewed_subtopic","reviewed_keywords","reviewed_stages"])
        for k,rs in rows.items():
            for r in rs:
                a=r["v3_label"]
                tokens=["<bos>"]+[x for l in r["lines"] for x in l+["<nl>"]]+["<eos>"]
                r["tokens"]=[stoi.get(v,UNK) for v in tokens]
                r["topic_id"]=PARENTS.index(a["parent"]);r["subtopic_id"]=SUBTOPICS.index(a["subtopic"])
                r["keyword_ids"]=list(dict.fromkeys(stoi[w] for z in a["keywords"] for w in tokenize(z) if w in stoi))[:16]
                r["stage_ids"]=[STAGES.index(s) for l,s in zip(r["lines"],a["stages"]) for _ in range(len(l)+1)]+[0]
                assert len(r["stage_ids"])==len(r["tokens"])-1
                w.writerow([r["id"],k,r["source"],r["line"],"\n".join(" ".join(l) for l in r["lines"]),r["genre"],a["parent"],a["subtopic"],"|".join(a["keywords"]),a["keyword_status"],"|".join(a["stages"]),a["status"],"|".join(a["evidence"]),a.get("embedding_proposal",""),a.get("embedding_score",""),a.get("embedding_margin",""),"verified" if a["status"]=="verified" else "",a["parent"] if a["status"]=="verified" else "",a["subtopic"] if a["status"]=="verified" else "","|".join(a["keywords"]) if a["status"]=="verified" else "","|".join(a["stages"]) if a["status"]=="verified" else ""])
    info={"schema_version":3,"seed":seed,"min_freq":min_freq,"min_tone":min_tone,"locked_test_text_sha256":test_hash,"validation_additions":list(extra_val),"manifest_sha256":sha256(manifest),"new_sources":added,"new_pairs":sum(z["accepted_pairs"] for z in added.values()),"vocab_size":len(vocab),"embedding_v3":embedding,"embedding_device":embedding_device if embedding else None,"split":{}}
    for k,rs in rows.items():
        words=[w for r in rs for l in r["lines"] for w in l]
        info["split"][k]={"stanzas":len(rs),"pairs":sum(len(r["lines"])//2 for r in rs),"groups":sorted({r["group"] for r in rs}),"targets":sum(len(r["tokens"])-1 for r in rs),"oov":sum(w not in stoi for w in words)/len(words),"genre_stanzas":dict(Counter(r["genre"] for r in rs)),"labels":dict(Counter(r["v3_label"]["status"] for r in rs)),"parent_counts":dict(Counter(r["v3_label"]["parent"] for r in rs)),"subtopic_counts":dict(Counter(r["v3_label"]["subtopic"] for r in rs)),"keyword_coverage":sum(bool(r["keyword_ids"]) for r in rs),"intent_coverage":sum(any(s for s in r["stage_ids"]) for r in rs)}
        write_json(out/f"{k}.json",rs)
    write_json(out/"vocab.json",vocab);write_json(out/"topics.json",PARENTS);write_json(out/"subtopics.json",SUBTOPICS);write_json(out/"stages.json",STAGES);write_json(out/"new_rejects.json",reject)
    info["hashes"]={p.name:sha256(p) for p in sorted(out.glob("*.json")) if p.name!="stats.json"}
    write_json(out/"stats.json",info);print(json.dumps(info,ensure_ascii=False,indent=2));return info

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",default="data/sources.json");p.add_argument("--locked",default="data/v2_locked");p.add_argument("--output",default="data/processed");p.add_argument("--seed",type=int,default=42);p.add_argument("--min-freq",type=int,default=2);p.add_argument("--min-tone",type=int,default=5);p.add_argument("--validation-additions",nargs="+",default=list(DEFAULT_VALIDATION_ADDITIONS));p.add_argument("--reviews");p.add_argument("--embedding",action="store_true");p.add_argument("--local-only",action="store_true");p.add_argument("--embedding-device",choices=["cpu","cuda"],default="cpu");a=p.parse_args();prepare(a.manifest,a.locked,a.output,a.seed,a.min_freq,a.min_tone,a.validation_additions,a.reviews,a.embedding,a.local_only,a.embedding_device)
if __name__=="__main__":main()
