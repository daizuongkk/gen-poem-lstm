"""Recover source-local couplets; audit exact/near duplicates and topic labels before train."""
from __future__ import annotations
import argparse,csv,hashlib,random,re,json
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from .common import read_json,write_json,sha256
from .corpus import verify
from .poetics import tokenize,is_syllable,form_metrics
from .topics import label,TOPIC_NAMES
SPECIAL=["<pad>","<unk>","<bos>","<eos>","<nl>"]
PAD,UNK,BOS,EOS,NL=range(5)
SPLITS=("train","val","test")

def recover(text,source,min_tone=5):
    out=[];rejected=[];lines=text.splitlines();i=0
    while i<len(lines):
        a=tokenize(lines[i]);b=tokenize(lines[i+1]) if i+1<len(lines) else []
        if not lines[i].strip():i+=1;continue
        if len(a)==6 and len(b)==8 and not any(c.isdigit() for c in lines[i]+lines[i+1]) and all(map(is_syllable,a+b)):
            form=form_metrics([a,b],2)
            if form["tone"]["passed"]>=min_tone:
                out.append({"source":source["id"],"group":source["group"],"work":source.get("work",source["group"]),"line":i+1,"lines":[a,b]})
            else:rejected.append({"source":source["id"],"line":i+1,"reason":"low_tone_compliance","text":lines[i]+"\n"+lines[i+1]})
            i+=2
        else:
            rejected.append({"source":source["id"],"line":i+1,"reason":"invalid_6_8","text":lines[i]})
            i+=1
    return out,rejected

def recover_numbered_inline(text,source,min_tone=5):
    """Each numbered folklore record is independent; require 14 syllables and a real punctuation boundary at 6."""
    out=[];reject=[]
    for n,raw in enumerate(text.splitlines(),1):
        if not raw.strip():continue
        m=re.fullmatch(r"\s*\d+\s+(.+)",raw)
        body=m.group(1) if m else ""
        words=tokenize(body)
        boundary=any(len(tokenize(body[:x.start()]))==6 for x in re.finditer(r"[,;:.!?]",body))
        if len(words)==14 and boundary and not any(c.isdigit() for c in body) and all(map(is_syllable,words)):
            ls=[words[:6],words[6:]]
            if form_metrics(ls,2)["tone"]["passed"]>=min_tone:
                out.append({"source":source["id"],"group":source["group"],"work":source.get("work",source["group"]),"line":n,"lines":ls,"independent":True})
            else:reject.append({"source":source["id"],"line":n,"reason":"low_tone_compliance_inline","text":raw})
        else:reject.append({"source":source["id"],"line":n,"reason":"not_numbered_inline_6_8","text":raw})
    return out,reject

def key(pair):return tuple(w for line in pair["lines"] for w in line)
def dedup(pairs,threshold=.90):
    """Candidate recall via shared contiguous trigrams; exact and high edit similarity."""
    seen={};index=defaultdict(set);kept=[];reject=[]
    for p in pairs:
        k=key(p);reason=None;match=None
        if k in seen:reason="exact_duplicate";match=seen[k]
        else:
            grams=set(zip(k,k[1:],k[2:]))
            candidates=Counter(j for g in grams for j in index[g])
            # 14 syllables, threshold .9 admits at most one token replacement under SequenceMatcher.
            for j,n in sorted(candidates.items(),key=lambda x:(-x[1],x[0])):
                if n<3:break
                ratio=SequenceMatcher(None,key(kept[j]),k,autojunk=False).ratio()
                if ratio>=threshold:
                    reason="near_duplicate";match=j;break
        if reason:
            m=kept[match]
            reject.append({"source":p["source"],"line":p["line"],"reason":reason,"matched_source":m["source"],"matched_line":m["line"]})
        else:
            j=len(kept);seen[k]=j;kept.append(p)
            for g in set(zip(k,k[1:],k[2:])):index[g].add(j)
    return kept,reject

def group_split(pairs,seed,train_reserved=()):
    by=defaultdict(list)
    for p in pairs:by[p["group"]].append(p)
    if len(by)<3:raise ValueError("Need at least 3 independent groups for group holdout")
    rng=random.Random(seed);keys=sorted(by);rng.shuffle(keys)
    target=.1*len(pairs);reserved=[k for k in keys if k in train_reserved];remaining=[k for k in keys if k not in train_reserved];result={}
    if len(remaining)<2:raise ValueError("Need at least two non-reserved groups for holdout")
    # Greedily minimize absolute deviation from target, leaving a train group.
    for name in ("test","val"):
        chosen=[];n=0;reserve=2 if name=="test" else 1
        while len(remaining)>reserve:
            k=min(remaining,key=lambda s:abs(n+len(by[s])-target))
            if chosen and abs(n+len(by[k])-target)>=abs(n-target):break
            remaining.remove(k);chosen.append(k);n+=len(by[k])
        if not chosen:raise ValueError("Could not construct group split")
        result[name]=[p for k in chosen for p in by[k]]
    result["train"]=[p for k in remaining+reserved for p in by[k]]
    return {k:result[k] for k in SPLITS}

def stanzas(pairs,max_pairs=4):
    result=[];pending=[]
    def flush():
        if not pending:return
        lines=[line for p in pending for line in p["lines"]]
        src=pending[0]
        uid=hashlib.sha256((src["source"]+"|"+str(src["line"])+"|"+"/".join(" ".join(l) for l in lines)).encode()).hexdigest()[:16]
        info=label([w for l in lines for w in l])
        result.append({"id":uid,"source":src["source"],"group":src["group"],"line":src["line"],"lines":lines,"label":info,"topic":info["topic"]})
        pending.clear()
    for p in pairs:
        if pending and (p.get("independent") or pending[-1].get("independent") or p["source"]!=pending[-1]["source"] or p["line"]!=pending[-1]["line"]+2 or len(pending)>=max_pairs):
            flush()
        pending.append(p)
    flush()
    return result

def apply_reviews(split,review_path,require_reviewed=False):
    if review_path:
        with open(review_path,encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        overrides={}
        for r in rows:
            if r.get("review_status")=="verified":
                t=r["reviewed_topic"].strip()
                if t not in TOPIC_NAMES:raise ValueError(f"Invalid topic {t}")
                if r["id"] in overrides:raise ValueError("Duplicate review ID")
                overrides[r["id"]]=t
        ids={r["id"] for ss in split.values() for r in ss}
        if not set(overrides)<=ids:raise ValueError("Review IDs do not match dataset version")
        for ss in split.values():
            for s in ss:
                if s["id"] in overrides:
                    s["topic"]=overrides[s["id"]];s["label"]["status"]="verified"
    if require_reviewed and any(s["label"]["status"]!="verified" for ss in split.values() for s in ss):
        raise ValueError("Review required but some stanzas are not verified")

def embedding_labels(split,local_only=False,revision=None,min_score=.45,margin=.08,cache=None):
    """Frozen encoder against independently written topic descriptions; abstain on low confidence."""
    from .semantic import SemanticScorer,MODEL_ID,DEFAULT_REVISION
    revision=revision or DEFAULT_REVISION
    from .topics import TOPICS
    import numpy as np
    import torch
    torch.set_num_threads(3)
    scorer=SemanticScorer("embedding",model_device="cpu",local_only=local_only,revision=revision)
    topics=TOPIC_NAMES[1:]
    refs=[t+": "+", ".join(TOPICS[t][:8]) for t in topics]
    ref=scorer._embed(refs)
    pending=[s for ss in split.values() for s in ss if s["label"]["status"]=="abstain"]
    reused=0
    if cache:
        for item in pending:
            old=cache.get(item["id"])
            if not old or old.get("embedding_proposed") not in topics:continue
            item["label"].update({k:old[k] for k in ("embedding_proposed","embedding_score","embedding_margin")})
            if old["embedding_score"]>=min_score and old["embedding_margin"]>=margin:
                item["topic"]=old["embedding_proposed"];item["label"]["status"]="weak_embedding"
            reused+=1
        pending=[s for s in pending if "embedding_score" not in s["label"]]
        print("Reused cached frozen embedding labels:",reused,flush=True)
    print("Embedding-assisted topic labeling",len(pending),"abstentions; score >=",min_score,"margin >=",margin,flush=True)
    for i in range(0,len(pending),48):
        batch=pending[i:i+48]
        e=scorer._embed([" ".join(w for line in s["lines"] for w in line) for s in batch])
        sims=e@ref.T
        for item,row in zip(batch,sims):
            order=np.argsort(-row)
            score=float(row[order[0]]);gap=score-float(row[order[1]])
            item["label"]["embedding_proposed"]=topics[int(order[0])]
            item["label"]["embedding_score"]=round(score,5)
            item["label"]["embedding_margin"]=round(gap,5)
            if score>=min_score and gap>=margin:
                item["topic"]=topics[int(order[0])];item["label"]["status"]="weak_embedding"
        if (i//48)%10==0:print("Labeled",min(i+48,len(pending)),"/",len(pending),flush=True)
    return {"model_id":MODEL_ID,"revision":revision,"min_score":min_score,"margin":margin,"status":"weak_unreviewed","reused":reused}

def content_hash(rows):
    """Hash the exact ordered language-model examples, independent of topic labels."""
    payload=[[r["id"],r["source"],r["group"],r["line"],r["tokens"]] for r in rows]
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def prepare(manifest="data/sources.json",out="data/processed",seed=42,min_freq=2,min_tone=5,review_path=None,require_reviewed=False,use_embedding=False,local_only=False,embedding_revision=None,label_cache=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=Path(manifest)
    entries=verify(manifest)
    pairs=[];rejects=[];source_stats={}
    for s in entries:
        txt=(manifest.parent/s["file"]).read_text(encoding="utf-8")
        ps,rs=(recover_numbered_inline(txt,s,min_tone) if s.get("layout")=="numbered_inline_couplet" else recover(txt,s,min_tone));pairs.extend(ps);rejects.extend(rs)
        source_stats[s["id"]]={"raw_nonempty_lines":sum(bool(x.strip()) for x in txt.splitlines()),"accepted_pairs_pre_dedup":len(ps),"reject_records":len(rs),"group":s["group"]}
    unique,dups=dedup(pairs);rejects.extend(dups)
    train_reserved=sorted({s["group"] for s in entries if s.get("split_preference")=="train"})
    split=group_split(unique,seed,train_reserved)
    ss={k:stanzas(v) for k,v in split.items()}
    cache=None
    if label_cache:
        prior=Path(label_cache);info=read_json(prior/"stats.json").get("embedding_labeling")
        if not info or info["revision"]!=embedding_revision or info["min_score"]!=.45 or info["margin"]!=.08:
            raise ValueError("Prior embedding label cache has different revision/protocol")
        cache={s["id"]:s["label"] for k in SPLITS for s in read_json(prior/f"{k}.json") if "embedding_score" in s["label"]}
    embedding_info=embedding_labels(ss,local_only,embedding_revision,cache=cache) if use_embedding else None
    apply_reviews(ss,review_path,require_reviewed)
    counts=Counter(w for s in ss["train"] for l in s["lines"] for w in l)
    vocab=SPECIAL+sorted((w for w,n in counts.items() if n>=min_freq),key=lambda w:(-counts[w],w))
    stoi={w:i for i,w in enumerate(vocab)};topic_ids={t:i for i,t in enumerate(TOPIC_NAMES)}
    stats={"train_reserved_groups":train_reserved,"seed":seed,"min_freq":min_freq,"min_tone":min_tone,"source_count":len(entries),"groups":len({p["group"] for p in unique}),"pairs_pre_dedup":len(pairs),"unique_pairs":len(unique),
           "exact_duplicates":sum(d["reason"]=="exact_duplicate" for d in dups),"near_duplicates":sum(d["reason"]=="near_duplicate" for d in dups),
           "embedding_labeling":embedding_info,"vocab_size":len(vocab),"manifest_sha256":sha256(manifest),"source_stats":source_stats,"splits":{}}
    with (out/"topic_review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["id","split","source","line","stanza","proposed_topic","score","margin","evidence","embedding_proposed","embedding_score","embedding_margin","review_status","reviewed_topic"])
        for k in SPLITS:
            for s in ss[k]:
                l=s["label"];w.writerow([s["id"],k,s["source"],s["line"],"\n".join(" ".join(x) for x in s["lines"]),s["topic"],l["score"],l["margin"],"; ".join(l["matched"]),l.get("embedding_proposed",""),l.get("embedding_score",""),l.get("embedding_margin",""),l["status"],s["topic"] if l["status"]=="verified" else ""])
    for k in SPLITS:
        for s in ss[k]:
            tokens=["<bos>"]+[x for l in s["lines"] for x in l+["<nl>"]]+["<eos>"]
            s["tokens"]=[stoi.get(w,UNK) for w in tokens];s["topic_id"]=topic_ids[s["topic"]]
        words=[w for s in ss[k] for l in s["lines"] for w in l]
        stats["splits"][k]={"pairs":len(split[k]),"stanzas":len(ss[k]),"groups":sorted({p["group"] for p in split[k]}),
          "target_tokens":sum(len(s["tokens"])-1 for s in ss[k]),"lexical_oov":sum(w not in stoi for w in words)/len(words),
          "topic_counts":dict(Counter(s["topic"] for s in ss[k])),"label_status":dict(Counter(s["label"]["status"] for s in ss[k]))}
        write_json(out/f"{k}.json",ss[k])
    assert not ({p["group"] for p in split["train"]}&{p["group"] for p in split["test"]})
    write_json(out/"vocab.json",vocab);write_json(out/"topics.json",TOPIC_NAMES);write_json(out/"rejects.json",rejects)
    stats["content_hashes"]={k:content_hash(ss[k]) for k in SPLITS}
    stats["hashes"]={name:sha256(out/name) for name in ("train.json","val.json","test.json","vocab.json","topics.json","rejects.json","topic_review.csv")}
    write_json(out/"stats.json",stats)
    print("Corpus",stats["unique_pairs"],"pairs; vocab",len(vocab),"groups",stats["groups"])
    for k,v in stats["splits"].items():print(k,v["pairs"],v["stanzas"],v["target_tokens"],"OOV",round(v["lexical_oov"],4),v["topic_counts"])
    return stats

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",default="data/sources.json");p.add_argument("--out",default="data/processed");p.add_argument("--seed",type=int,default=42);p.add_argument("--min-freq",type=int,default=2);p.add_argument("--min-tone",type=int,default=5);p.add_argument("--reviews");p.add_argument("--require-reviewed",action="store_true");p.add_argument("--embedding-labels",action="store_true");p.add_argument("--local-only",action="store_true");p.add_argument("--embedding-revision");p.add_argument("--label-cache")
    a=p.parse_args();prepare(a.manifest,a.out,a.seed,a.min_freq,a.min_tone,a.reviews,a.require_reviewed,a.embedding_labels,a.local_only,a.embedding_revision,a.label_cache)
if __name__=="__main__":main()
