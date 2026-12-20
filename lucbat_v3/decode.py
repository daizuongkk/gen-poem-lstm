"""V2-compatible and V3 hierarchical LSTM decoding; batched diverse constrained sampling."""
from __future__ import annotations
import math
import numpy as np
import torch
from lucbat_v2.decode import Candidate,Decoder,GenerationError
from lucbat_v2.data import BOS,EOS,NL,UNK,PAD
from lucbat_v2.poetics import tokenize,form_metrics
from .taxonomy import STAGES

class ControlDecoder(Decoder):
    def __init__(self,model,meta,device,subtopic="khác",keywords=(),plan=()):
        super().__init__(model,meta,device)
        self.v3=meta.get("schema_version")==3
        self.subtopic=subtopic;self.keywords=keywords;self.plan=list(plan);self.line=0
        self.keyids=list(dict.fromkeys(self.stoi[w] for s in keywords for w in tokenize(s) if w in self.stoi))[:16] or [PAD]
        self.oov_keywords=[w for s in keywords for w in tokenize(s) if w not in self.stoi]
    def controls(self,batch,steps,topic,line):
        p=torch.full((batch,),self.topic_id(topic),dtype=torch.long,device=self.device)
        s=torch.full((batch,),self.meta["subtopics"].index(self.subtopic),dtype=torch.long,device=self.device)
        k=torch.tensor([self.keyids]*batch,dtype=torch.long,device=self.device)
        stage=STAGES.index(self.plan[line]["stage"]) if line<len(self.plan) else 0
        z=torch.full((batch,steps),stage,dtype=torch.long,device=self.device)
        return p,s,k,z
    @torch.inference_mode()
    def _init(self,prefix,topic):
        self.line=0
        if not self.v3:return super()._init(prefix,topic)
        ids=[BOS]+[self.stoi.get(w,UNK) for w in prefix]
        x=torch.tensor([ids],device=self.device);logits,state=self.model(x,*self.controls(1,len(ids),topic,0))
        return logits[:,-1,:].float(),state
    @torch.inference_mode()
    def _advance(self,tokens,parents,state,topic):
        if not self.v3:return super()._advance(tokens,parents,state,topic)
        if all(t==NL for t in tokens):self.line+=1
        ix=torch.tensor(parents,dtype=torch.long,device=self.device)
        state=tuple(s.index_select(1,ix).contiguous() for s in state)
        x=torch.tensor(tokens,device=self.device).unsqueeze(1)
        logits,state=self.model(x,*self.controls(len(tokens),1,topic,self.line),hidden=state)
        return logits[:,-1,:].float(),state
    @staticmethod
    def soft_repeat(lines,word):
        hist=[w for l in lines for w in l]
        value=.15*hist.count(word)
        if hist and hist[-1]==word:value+=1.25
        for n in (2,3):
            if len(hist)>=n-1:
                gram=tuple(hist[-(n-1):]+[word]);count=sum(tuple(hist[i:i+n])==gram for i in range(len(hist)-n+1))
                value+=count*(.8 if n==2 else 1.5)
        return value
    @torch.inference_mode()
    def diverse_samples(self,topic,prefix="",n_lines=4,count=48,seed=42,temperatures=(.8,1.0,1.15),top_k=64,top_p=.94,repeat_weight=.65):
        if not 1<=count<=256 or not 0<top_p<=1 or top_k<1 or any(not math.isfinite(t) or t<=0 for t in temperatures) or not temperatures:raise ValueError("Invalid sampling parameters")
        init=self.validate(prefix,n_lines);logits,state=self._init(init,topic)
        logits=logits.expand(count,-1).contiguous();state=tuple(h.expand(-1,count,-1).contiguous() for h in state)
        tracks=[{"lines":[list(init)],"lp":0.,"steps":0,"rng":np.random.default_rng(seed+1009*i),"temp":temperatures[i%len(temperatures)]} for i in range(count)]
        failed=0
        for i in range(n_lines):
            if i:
                for tr in tracks:tr["lines"].append([])
            n=6+2*(i%2)
            for pos in range(len(init)+1 if i==0 else 1,n+1):
                raw=torch.log_softmax(logits,dim=-1).cpu().numpy();chosen=[];parents=[];kept=[]
                for j,tr in enumerate(tracks):
                    allowed=self.mask(tr["lines"],i,pos,n_lines);ids=np.flatnonzero(allowed)
                    if not len(ids):failed+=1;continue
                    # Top-k before applying soft phrase repetition penalty, then nucleus sampling.
                    ids=ids[np.argsort(-raw[j,ids],kind="stable")[:top_k]]
                    z=raw[j,ids].astype(float)/tr["temp"]-repeat_weight*np.array([self.soft_repeat(tr["lines"],self.vocab[k]) for k in ids])
                    order=np.argsort(-z,kind="stable");ids=ids[order];z=z[order];p=np.exp(z-z.max());p/=p.sum()
                    cutoff=min(len(p),int(np.searchsorted(np.cumsum(p),top_p,side="left"))+1)
                    p=p[:cutoff];p/=p.sum();idx=int(tr["rng"].choice(ids[:cutoff],p=p))
                    tr["lines"][-1].append(self.vocab[idx]);tr["lp"]+=float(raw[j,idx]);tr["steps"]+=1
                    chosen.append(idx);parents.append(j);kept.append(tr)
                tracks=kept
                if not tracks:return [],failed
                logits,state=self._advance(chosen,parents,state,topic)
            raw=torch.log_softmax(logits,dim=-1)[:,NL].cpu().numpy()
            for tr,lp in zip(tracks,raw):tr["lp"]+=float(lp);tr["steps"]+=1
            logits,state=self._advance([NL]*len(tracks),list(range(len(tracks))),state,topic)
        cands=[]
        for tr in tracks:
            ls=tuple(tuple(l) for l in tr["lines"])
            if form_metrics(ls,n_lines)["strict"]["passed"]!=1:failed+=1;continue
            cands.append(Candidate(ls,tr["lp"],tr["steps"],tr["lp"]))
        return cands,failed
    @torch.inference_mode()
    def rescore(self,candidates,topic,prefix=""):
        # Fair temperature-1 likelihood for every method; include NL and EOS, exclude supplied prefix.
        if not candidates:return []
        result=[]
        for start in range(0,len(candidates),32):
            chunk=candidates[start:start+32];seq=[];stage=[]
            for c in chunk:
                seq.append([BOS]+[v for l in c.lines for v in [*[self.stoi.get(w,UNK) for w in l],NL]]+[EOS])
                stage.append([STAGES.index(self.plan[i]["stage"]) if i<len(self.plan) else 0 for i,l in enumerate(c.lines) for _ in range(len(l)+1)]+[0])
            x=torch.tensor([s[:-1] for s in seq],device=self.device);y=torch.tensor([s[1:] for s in seq],device=self.device)
            p=torch.full((len(chunk),),self.topic_id(topic),dtype=torch.long,device=self.device)
            if self.v3:
                p,s,k,_=self.controls(len(chunk),x.shape[1],topic,0);z=torch.tensor(stage,device=self.device)
                logits,_=self.model(x,p,s,k,z)
            else:logits,_=self.model(x,p)
            n=len(tokenize(prefix));lp=torch.log_softmax(logits.float(),-1).gather(-1,y.unsqueeze(-1)).squeeze(-1)[:,n:]
            vals=lp.sum(1).cpu().tolist()
            result.extend(Candidate(c.lines,float(l),lp.shape[1],c.search_score) for c,l in zip(chunk,vals))
        return result
    def hybrid(self,topic,prefix="",n_lines=4,width=12,samples=48,seed=42):
        found={};sources={};failures=[]
        try:
            for c in self.beam(topic,prefix,n_lines,width=width,repeat_weight=.8,seed=seed):
                found[c.lines]=c;sources[c.lines]={"beam"}
        except GenerationError as e:failures.append(str(e))
        generated,failed=self.diverse_samples(topic,prefix,n_lines,count=samples,seed=seed)
        for c in generated:
            found[c.lines]=c;sources.setdefault(c.lines,set()).add("sample")
        if not found:raise GenerationError("No candidate satisfying all formal constraints")
        candidates=self.rescore(list(found.values()),topic,prefix)
        candidates.sort(key=lambda c:(-c.mean_logp,c.lines))
        return candidates,{"attempted_samples":samples,"failed_samples":failed,"beam_errors":failures,"unique_pool":len(candidates),"unique_beam":sum("beam" in s for s in sources.values()),"unique_sample":sum("sample" in s for s in sources.values())}
