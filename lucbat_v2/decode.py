"""Constrained beam search and comparable sampling. The LSTM is the only generator."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
import torch
from .data import SPECIAL,BOS,EOS,NL,UNK
from .poetics import tokenize,is_syllable,tone,tone_ok,rhyme,BANG,form_metrics

class GenerationError(ValueError):pass

@dataclass(frozen=True)
class Candidate:
    lines:tuple[tuple[str,...],...]
    logp:float
    steps:int
    search_score:float
    @property
    def text(self):return "\n".join(" ".join(l).capitalize() for l in self.lines)
    @property
    def mean_logp(self):return self.logp/max(1,self.steps)

class Decoder:
    def __init__(self,model,meta,device):
        self.model,self.meta,self.device=model,meta,device
        self.vocab=meta["vocab"];self.stoi={w:i for i,w in enumerate(self.vocab)};self.topics=meta["topics"]
        self.lex=np.array([i>=len(SPECIAL) and is_syllable(w) for i,w in enumerate(self.vocab)])
        self.tones=np.array([tone(w) for w in self.vocab]);self.bang=np.isin(self.tones,list(BANG))&self.lex
        self.trac=self.lex&~self.bang;self.rimes=np.array([rhyme(w) if self.lex[i] else "" for i,w in enumerate(self.vocab)])
    def validate(self,prompt,n_lines,strict=True):
        prefix=tuple(tokenize(prompt))
        if not 2<=n_lines<=16 or n_lines%2 or len(prefix)>5 or any(c.isdigit() for c in prompt) or not all(map(is_syllable,prefix)):
            raise GenerationError("Requires an even 2–16 lines and an optional prefix of 0–5 Vietnamese syllables.")
        if strict and any(not tone_ok(w,i) for i,w in enumerate(prefix,1)):
            raise GenerationError("Prefix violates strict tone position 2 or 4.")
        return prefix
    def topic_id(self,topic):
        if topic not in self.topics:raise GenerationError(f"Unknown topic: {topic}")
        return self.topics.index(topic)
    @torch.inference_mode()
    def _init(self,prefix,topic):
        ids=[BOS]+[self.stoi.get(w,UNK) for w in prefix]
        logits,state=self.model(torch.tensor([ids],device=self.device),torch.tensor([self.topic_id(topic)],device=self.device))
        return logits[:,-1,:].float(),state
    @torch.inference_mode()
    def _advance(self,tokens,parents,state,topic):
        idx=torch.tensor(parents,dtype=torch.long,device=self.device)
        h=tuple(s.index_select(1,idx).contiguous() for s in state)
        x=torch.tensor(tokens,dtype=torch.long,device=self.device).unsqueeze(1)
        t=torch.full((len(tokens),),self.topic_id(topic),dtype=torch.long,device=self.device)
        logits,new=self.model(x,t,h)
        return logits[:,-1,:].float(),new
    def mask(self,lines,i,pos,n_lines):
        allowed=self.lex.copy()
        if pos in (2,6,8):allowed &= self.bang
        if pos==4:allowed &= self.trac
        if pos==6 and i:
            ref=lines[i-1][5 if i%2 else 7]
            allowed &= self.rimes==rhyme(ref)
            # Rhyming with the identical lexical item is undesirable, but not a meter failure.
            avoid=self.stoi.get(ref)
            if avoid is not None and allowed.sum()>1:allowed[avoid]=False
        if pos==8:
            allowed &= self.tones!=tone(lines[i][5])
        return allowed
    @staticmethod
    def repetition(lines,word):
        words=[w for l in lines for w in l]
        # penalize immediate repeats and repeated within-line bigrams, not necessary rhyme.
        value=.18*words.count(word)
        if words and words[-1]==word:value+=.8
        if lines[-1] and any((a,b)==(lines[-1][-1],word) for l in lines for a,b in zip(l,l[1:])):value+=.35
        return value
    def beam(self,topic,prompt="",n_lines=4,width=16,branch=5,repeat_weight=.35,temperature=1.,seed=None):
        if not 1<=width<=128 or not 1<=branch<=128 or not math.isfinite(temperature) or temperature<=0:raise GenerationError("Invalid beam/search parameters")
        prefix=self.validate(prompt,n_lines);logits,state=self._init(prefix,topic)
        beams=[Candidate((prefix,),0.,0,0.)];rng=np.random.default_rng(seed)
        for i in range(n_lines):
            if i:beams=[Candidate(b.lines+((),),b.logp,b.steps,b.search_score) for b in beams]
            n=6+2*(i%2)
            for pos in range(len(beams[0].lines[-1])+1,n+1):
                logp=torch.log_softmax(logits/temperature,dim=-1).cpu().numpy()
                proposals=[]
                for j,b in enumerate(beams):
                    allowed=self.mask(b.lines,i,pos,n_lines)
                    ids=np.flatnonzero(allowed)
                    if not len(ids):continue
                    # top candidates on the full-model log probability; no mask-renormalization.
                    ids=ids[np.argsort(-logp[j,ids],kind="stable")[:branch]]
                    for id_ in ids:
                        w=self.vocab[id_];lp=float(logp[j,id_])
                        score=b.search_score+lp-repeat_weight*self.repetition(b.lines,w)
                        # Optional seeded low-amplitude stochastic search for diverse candidate pools.
                        if seed is not None:score+=float(rng.gumbel())*.10
                        child=Candidate(b.lines[:-1]+(b.lines[-1]+(w,),),b.logp+lp,b.steps+1,score)
                        proposals.append((child,j,int(id_)))
                if not proposals:raise GenerationError(f"No legal continuation at line {i+1} position {pos}")
                proposals.sort(key=lambda x:(-x[0].search_score,x[0].lines))
                # At most width beams; eliminate exact duplicates.
                chosen=[];seen=set()
                for p in proposals:
                    if p[0].lines not in seen:chosen.append(p);seen.add(p[0].lines)
                    if len(chosen)==width:break
                beams=[p[0] for p in chosen];logits,state=self._advance([p[2] for p in chosen],[p[1] for p in chosen],state,topic)
            # Forced line end scores the unmasked model likelihood too.
            lps=torch.log_softmax(logits,dim=-1)[:,NL].cpu().numpy()
            beams=[Candidate(b.lines,b.logp+float(lp),b.steps+1,b.search_score+float(lp)) for b,lp in zip(beams,lps)]
            logits,state=self._advance([NL]*len(beams),list(range(len(beams))),state,topic)
        # No hidden acceptance of invalid final output.
        valid=[b for b in beams if form_metrics(b.lines,n_lines)["strict"]["passed"]==1]
        if not valid:raise GenerationError("No complete candidate passes all hard rules")
        return sorted(valid,key=lambda b:-b.search_score)

    def sample(self,topic,prompt="",n_lines=4,constrained=True,seed=42,temperature=.85,top_k=50):
        if not math.isfinite(temperature) or temperature<=0 or top_k<1:raise GenerationError("Invalid sampling settings")
        prefix=self.validate(prompt,n_lines,constrained);logits,state=self._init(prefix,topic)
        rng=np.random.default_rng(seed);lines=[list(prefix)];lp=0.;steps=0
        def pick(allowed):
            nonlocal logits,state,lp,steps
            logp=torch.log_softmax(logits/temperature,dim=-1)[0].cpu().numpy()
            ids=np.flatnonzero(allowed)
            if not len(ids):raise GenerationError("Empty allowed token set")
            ids=ids[np.argsort(-logp[ids],kind="stable")[:top_k]]
            z=logp[ids].astype(float);p=np.exp(z-z.max());p/=p.sum();ix=int(rng.choice(ids,p=p))
            lp+=float(logp[ix]);steps+=1
            logits,state=self._advance([ix],[0],state,topic)
            return ix
        if constrained:
            for i in range(n_lines):
                if i:lines.append([])
                while len(lines[i])<6+2*(i%2):
                    ix=pick(self.mask(lines,i,len(lines[i])+1,n_lines));lines[i].append(self.vocab[ix])
                allowed=np.zeros(len(self.vocab),bool);allowed[NL]=True;pick(allowed)
        else:
            allowed=self.lex.copy();allowed[[EOS,NL]]=True
            for _ in range(n_lines*14):
                ix=pick(allowed)
                if ix==EOS:break
                if ix==NL:
                    if len(lines)==n_lines:break
                    lines.append([])
                else:lines[-1].append(self.vocab[ix])
        return Candidate(tuple(tuple(l) for l in lines),lp,steps,lp)

    def pool(self,topic,prompt="",n_lines=4,width=16,branch=5,pools=2,seed=42):
        if not 1<=pools<=10:raise GenerationError("pools must be 1–10")
        found={}
        for i in range(pools):
            for cand in self.beam(topic,prompt,n_lines,width,branch,seed=None if i==0 else seed+i):
                if cand.lines not in found or cand.search_score>found[cand.lines].search_score:found[cand.lines]=cand
        return sorted(found.values(),key=lambda c:-c.search_score)
