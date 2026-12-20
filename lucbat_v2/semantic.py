"""Local embedding scorer. External model never generates text; explicit lexical ablation."""
from __future__ import annotations
import numpy as np
from collections import Counter
from .poetics import tokenize
from .topics import TOPICS
MODEL_ID="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_REVISION="e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
DEFAULT_WEIGHTS={"lm":.40,"topic":.34,"coherence":.16,"plan":.10,"repeat":.18}

def repetition(lines):
    words=[w for l in lines for w in l]
    bigrams=[b for l in lines for b in zip(l,l[1:])]
    rep=sum(max(0,n-1) for n in Counter(bigrams).values())/max(1,len(bigrams))
    return min(1.,rep+sum(a==b for a,b in zip(words,words[1:]))/max(1,len(words)))

def minmax(values):
    a=np.asarray(values,dtype=float);d=a.max()-a.min()
    return (a-a.min())/d if d>1e-9 else np.full(a.shape,.5)

class SemanticScorer:
    def __init__(self,backend="embedding",model_id=MODEL_ID,model_device="cpu",local_only=False,revision=None):
        if backend not in ("embedding","lexical"):raise ValueError("backend must be embedding or lexical")
        self.backend=backend;self.model_id=model_id;self.revision=revision or (DEFAULT_REVISION if model_id==MODEL_ID else None);self.model=None
        if backend=="embedding":
            from sentence_transformers import SentenceTransformer
            self.model=SentenceTransformer(model_id,device=model_device,trust_remote_code=False,local_files_only=local_only,revision=self.revision)
    def _embed(self,text):
        return self.model.encode(text,batch_size=32,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    def infer_topic(self,theme,min_score=.45,margin=.08):
        if self.backend!="embedding":return {"topic":"khác","score":None,"margin":None}
        topics=[t for t in TOPICS if t!="khác"]
        refs=[t+": "+", ".join(TOPICS[t][:8]) for t in topics]
        emb=self._embed([theme]+refs)
        scores=emb[1:]@emb[0];order=np.argsort(-scores)
        value=float(scores[order[0]]);gap=value-float(scores[order[1]])
        return {"topic":topics[int(order[0])] if value>=min_score and gap>=margin else "khác","proposed":topics[int(order[0])],"score":value,"margin":gap}
    def scores(self,candidates,theme,topic,keywords=(),line_plan=()):
        if not candidates:return []
        query=" ".join([theme,*keywords]).strip() or topic
        if self.backend=="embedding":
            texts=[query]+[c.text.replace("\n"," ") for c in candidates]
            line_texts=[" ".join(line) for c in candidates for line in c.lines]
            # Batch all embedding calls; preserve poem boundaries.
            e=self._embed(texts+line_texts+list(line_plan));q=e[0]
            poem_e=e[1:1+len(candidates)];offset=1+len(candidates);plan_e=e[offset+len(line_texts):]
            result=[];cursor=offset
            for i,c in enumerate(candidates):
                n=len(c.lines);le=e[cursor:cursor+n];cursor+=n
                coherence=float(np.clip(np.mean(np.sum(le[:-1]*le[1:],axis=1)),0,1)) if n>1 else 0.
                plan_score=float(np.mean([np.clip(le[j]@plan_e[j],0,1) for j in range(min(n,len(plan_e)))])) if len(plan_e) and n else 0.
                result.append({"topic":float(np.clip(poem_e[i]@q,0,1)),"coherence":coherence,"plan":plan_score})
            return result
        # Transparent lexical baseline, NOT an embedding fallback.
        terms=set(tokenize(query+" "+" ".join(TOPICS.get(topic,[])[:6])))
        result=[]
        for c in candidates:
            words=set(w for l in c.lines for w in l)
            def sim(a,b):return len(set(a)&set(b))/max(1,len(set(a)|set(b)))
            coh=np.mean([sim(a,b) for a,b in zip(c.lines,c.lines[1:])]) if len(c.lines)>1 else 0.
            ps=np.mean([sim(l,tokenize(p)) for l,p in zip(c.lines,line_plan)]) if line_plan else 0.
            result.append({"topic":len(words&terms)/max(1,len(terms)),"coherence":float(coh),"plan":float(ps)})
        return result

    def rank(self,candidates,theme,topic,keywords=(),line_plan=(),weights=None):
        if not candidates:raise ValueError("Cannot rank no candidates")
        weights=dict(DEFAULT_WEIGHTS if weights is None else weights)
        if not line_plan:weights["lm"]+=weights["plan"];weights["plan"]=0.
        if any(v<0 or not np.isfinite(v) for v in weights.values()):raise ValueError("Invalid weights")
        lm=minmax([c.mean_logp for c in candidates]);sem=self.scores(candidates,theme,topic,keywords,line_plan);ranked=[]
        for c,l,s in zip(candidates,lm,sem):
            parts={**s,"lm":float(l),"repeat":repetition(c.lines),"raw_lm_mean_logp":c.mean_logp}
            score=sum(weights[k]*parts[k] for k in ("lm","topic","coherence","plan"))-weights["repeat"]*parts["repeat"]
            ranked.append({"candidate":c,"score":float(score),"components":parts,"backend":self.backend})
        return sorted(ranked,key=lambda r:-r["score"])
