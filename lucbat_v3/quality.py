"""Transparent quality proxies and cached embedding scorer; not a human-quality oracle."""
from collections import Counter,OrderedDict
import numpy as np
from lucbat_v2.poetics import tokenize
from lucbat_v2.semantic import SemanticScorer,DEFAULT_REVISION,MODEL_ID
from .taxonomy import contains
# Predeclared heuristic, deliberately not tuned on GPU test. Fit only on validation human scores.
DEFAULT_WEIGHTS={"lm":.18,"topic":.34,"coherence":.11,"plan":.14,"coverage":.10,"novelty":.13,"repeat":.32,"fragment":.06}
DEFAULT_GATES={"min_topic":.35,"max_repeat":.12}
def repetition_features(lines):
    words=[w for l in lines for w in l];n=max(1,len(words))
    def repeated(k):
        grams=[tuple(words[i:i+k]) for i in range(len(words)-k+1)]
        return sum(v-1 for v in Counter(grams).values())/max(1,len(grams))
    d2=repeated(2);d3=repeated(3);adj=sum(a==b for a,b in zip(words,words[1:]))/n
    duplicates=1-len({tuple(l) for l in lines})/max(1,len(lines))
    return {"repeated_bigram":d2,"repeated_trigram":d3,"adjacent_repeat":adj,"duplicate_line":duplicates,"repeat":min(1.,d2+.5*d3+adj+duplicates)}
def fragment(lines):
    # Only a transparent incomplete-ending heuristic; not a grammar classifier.
    endings={"và","mà","vì","thì","rằng","của","với","là","để"}
    return float(bool(lines and lines[-1] and lines[-1][-1] in endings))
def jaccard(a,b):
    a=set(tokenize(a));b=set(tokenize(b));return len(a&b)/max(1,len(a|b))
class QualityScorer:
    def __init__(self,backend="embedding",local_only=False,revision=DEFAULT_REVISION,cache_size=20000):
        self.backend=backend;self.revision=revision;self.cache_size=cache_size
        self.scorer=SemanticScorer(backend,local_only=local_only,revision=revision);self.cache=OrderedDict()
    def embed(self,texts):
        missing=list(dict.fromkeys(x for x in texts if x not in self.cache))
        if missing:
            for x,y in zip(missing,self.scorer._embed(missing)):self.cache[x]=np.asarray(y)
        values=np.stack([self.cache[x] for x in texts])
        for x in texts:self.cache.move_to_end(x)
        while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return values
    def scores(self,candidates,theme,prefix="",keywords=(),plan=()):
        if not candidates:return []
        q=" ".join([theme,*keywords]);prefix_len=len(tokenize(prefix))
        suffixes=[];full=[];all_lines=[];line_ranges=[]
        for c in candidates:
            ls=[" ".join(l) for l in c.lines];scrub=[" ".join(c.lines[0][prefix_len:]),*ls[1:]]
            full.append(" ".join(ls));suffixes.append(" ".join(scrub));line_ranges.append((len(all_lines),len(ls)));all_lines.extend(scrub)
        hints=[x["intent"] for x in plan]
        if self.backend=="embedding":
            e=self.embed([q]+suffixes+full+all_lines+hints);qv=e[0];n=len(candidates)
            sv=e[1:1+n];fv=e[1+n:1+2*n];lv=e[1+2*n:1+2*n+len(all_lines)];hv=e[1+2*n+len(all_lines):]
            sims=lambda a,b:float(np.clip(np.dot(a,b),0,1))
        results=[]
        for i,c in enumerate(candidates):
            start,n=line_ranges[i];ls=all_lines[start:start+n]
            if self.backend=="embedding":
                topic=sims(sv[i],qv);topic_full=sims(fv[i],qv);l=lv[start:start+n]
                raw_coh=float(np.mean([sims(a,b) for a,b in zip(l,l[1:])])) if n>1 else 0.
                ps=float(np.mean([sims(a,b) for a,b in zip(l,hv)])) if len(hv) else 0.
            else:
                topic=jaccard(suffixes[i],q);topic_full=jaccard(full[i],q)
                raw_coh=float(np.mean([jaccard(a,b) for a,b in zip(ls,ls[1:])])) if n>1 else 0.
                ps=float(np.mean([jaccard(a,b) for a,b in zip(ls,hints)])) if hints else 0.
            # Repeated lines/phrases inflate cosine coherence. Penalize lexical redundancy.
            redundancy=float(np.mean([jaccard(a,b) for a,b in zip(ls,ls[1:])])) if n>1 else 0.
            rep=repetition_features(c.lines);words=[w for l in c.lines for w in l]
            coverage=sum(contains(suffixes[i],k) for k in keywords)/len(keywords) if keywords else 0.
            results.append({"topic":topic,"topic_full":topic_full,"coherence":raw_coh*(1-.5*redundancy),"adjacent_cosine":raw_coh,"adjacent_overlap":redundancy,"plan":ps,"coverage":coverage,
                "novelty":len(set(words))/max(1,len(words)),"fragment":fragment(c.lines),"raw_lm_mean_logp":c.mean_logp,**rep})
        return results
    def rank(self,candidates,theme,prefix="",keywords=(),plan=(),weights=None,gates=None):
        if not candidates:raise ValueError("Empty pool")
        w=dict(DEFAULT_WEIGHTS if weights is None else weights);g=dict(DEFAULT_GATES if gates is None else gates)
        if set(w)!=set(DEFAULT_WEIGHTS) or any(not np.isfinite(x) or x<0 for x in w.values()):raise ValueError("Invalid weights")
        if set(g)!=set(DEFAULT_GATES) or any(not 0<=x<=1 for x in g.values()):raise ValueError("Invalid gates")
        if not keywords:w["topic"]+=w["coverage"];w["coverage"]=0
        if not plan:w["topic"]+=w["plan"];w["plan"]=0
        scores=self.scores(candidates,theme,prefix,keywords,plan)
        logp=np.asarray([c.mean_logp for c in candidates])
        # Rank percentile, ties handled equally. Doesn't let a single extreme outlier dominate.
        def pct(v):return float((np.sum(logp<v)+.5*np.sum(logp==v))/len(logp))
        out=[]
        for c,s in zip(candidates,scores):
            s["lm"]=pct(c.mean_logp)
            value=sum(w[k]*s[k] for k in ("lm","topic","coherence","plan","coverage","novelty"))-w["repeat"]*s["repeat"]-w["fragment"]*s["fragment"]
            flags=[]
            if s["topic"]<g["min_topic"]:flags.append("low_topic_proxy")
            if s["repeat"]>g["max_repeat"]:flags.append("high_repetition_proxy")
            out.append({"candidate":c,"score":float(value),"components":s,"warnings":flags})
        return sorted(out,key=lambda x:(-x["score"],x["candidate"].lines))
