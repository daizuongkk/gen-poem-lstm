"""Generate with either V2 or V3 checkpoint; V3 always returns best legal candidate plus warnings."""
import argparse
from pathlib import Path
from lucbat_v2.common import read_json,sha256
from lucbat_v2.poetics import form_metrics
from .train import load
from .taxonomy import route,content_plan,default_keywords
from .decode import ControlDecoder
from .quality import QualityScorer,DEFAULT_WEIGHTS,DEFAULT_GATES
def profile_for(profile,run,backend,revision):
    if not profile:return DEFAULT_WEIGHTS,DEFAULT_GATES,"provisional_uncalibrated"
    p=read_json(profile)
    if p["checkpoint_sha256"]!=sha256(Path(run)/"best.pt") or p["backend"]!=backend or p["revision"]!=revision or p["split"]!="validation":raise ValueError("Quality profile not calibrated for this checkpoint/backend")
    return p["weights"],p["gates"],"human_validation_calibrated"
def settings(theme,topic,subtopic,keywords,lines):
    parent,sub=route(theme,topic,subtopic)
    words=list(keywords) or default_keywords(sub)
    return parent,sub,words,content_plan(theme,parent,sub,words,lines)
def generate(run,theme,topic=None,subtopic=None,prefix="",lines=4,keywords=(),device="auto",backend="embedding",local_only=False,seed=42,samples=48,width=12,profile=None):
    model,meta,dev=load(run,device);parent,sub,kw,plan=settings(theme,topic,subtopic,keywords,lines)
    d=ControlDecoder(model,meta,dev,sub,kw,plan)
    pool,info=d.hybrid(parent,prefix,lines,width,samples,seed);sc=QualityScorer(backend,local_only=local_only)
    weights,gates,status=profile_for(profile,run,backend,sc.revision)
    best=sc.rank(pool,theme,prefix,kw,plan,weights,gates)[0]
    warnings=list(best["warnings"])
    if status!="human_validation_calibrated":warnings.append("uncalibrated_quality_proxies; human quality not verified")
    if d.oov_keywords:warnings.append("Some keywords are OOV; used for scoring only: "+", ".join(d.oov_keywords))
    if not d.v3:warnings.append("V2 checkpoint: fine-grained conditions direct reranking only; LSTM receives parent topic")
    c=best["candidate"]
    return {"text":c.text,"lines":[list(l) for l in c.lines],"theme":theme,"topic":parent,"subtopic":sub,"keywords":kw,"plan":plan,"candidates":info,"score":best["score"],"components":best["components"],"warnings":warnings,"quality_profile":status,"form":form_metrics(c.lines,lines),"backend":backend}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--theme",required=True);p.add_argument("--topic");p.add_argument("--subtopic");p.add_argument("--prefix",default="");p.add_argument("--lines",type=int,default=4);p.add_argument("--keyword",action="append",default=[]);p.add_argument("--device",default="auto");p.add_argument("--backend",choices=["embedding","lexical"],default="embedding");p.add_argument("--local-only",action="store_true");p.add_argument("--seed",type=int,default=42);p.add_argument("--samples",type=int,default=48);p.add_argument("--width",type=int,default=12);p.add_argument("--profile");a=p.parse_args()
    r=generate(a.run,a.theme,a.topic,a.subtopic,a.prefix,a.lines,a.keyword,a.device,a.backend,a.local_only,a.seed,a.samples,a.width,a.profile)
    print(r["text"]);print("Topic:",r["topic"],"subtopic:",r["subtopic"]);print("Pool:",r["candidates"]);print("Plan:",r["plan"]);print("Form:",r["form"]);print("Score:",r["score"],r["components"]);print("Quality warnings:",r["warnings"] or ["No proxy thresholds violated; not a human guarantee"])
