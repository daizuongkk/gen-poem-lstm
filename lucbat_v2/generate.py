"""User CLI: theme/prefix, conditional LSTM, constrained decoding, semantic ranking."""
import argparse
from .train import load
from .decode import Decoder
from .semantic import SemanticScorer
from .topics import route_topic,plan,TOPIC_NAMES
from .poetics import form_metrics

def generate(run,theme,topic=None,prefix="",lines=4,keywords=(),mode="rerank",device="auto",backend="embedding",embed_device="cpu",local_only=False,width=16,pools=2,seed=42,use_plan=False,model_id=None,revision=None,min_topic_score=None,max_repeat=None):
    model,meta,dev=load(run,device);decoder=Decoder(model,meta,dev)
    selected=topic if topic else route_topic(theme)
    router={"method":"explicit" if topic else "keyword","topic":selected}
    ranker=None
    if mode=="rerank":
        kwargs={"model_id":model_id} if model_id else {}
        ranker=SemanticScorer(backend,model_device=embed_device,local_only=local_only,revision=revision,**kwargs)
        if topic is None and selected=="khác" and backend=="embedding":
            router={"method":"embedding",**ranker.infer_topic(theme)}
            selected=router["topic"]
    if selected not in TOPIC_NAMES:raise ValueError("Unknown topic")
    plan_lines=plan(selected,theme,keywords,lines) if use_plan else []
    if mode in ("free","sample"):
        c=decoder.sample(selected,prefix,lines,mode=="sample",seed)
        return {"topic":selected,"theme":theme,"plan":plan_lines,"candidate":c,"score":None,"candidates":1,"components":{}}
    if mode=="beam":
        pool=decoder.beam(selected,prefix,lines,width)
        return {"topic":selected,"theme":theme,"plan":plan_lines,"candidate":pool[0],"score":None,"candidates":len(pool),"components":{}}
    if mode!="rerank":raise ValueError("Invalid mode")
    pool=decoder.pool(selected,prefix,lines,width=width,pools=pools,seed=seed)
    ranked=ranker.rank(pool,theme,selected,keywords,plan_lines)
    for value in (min_topic_score,max_repeat):
        if value is not None and not 0<=value<=1:raise ValueError("Optional quality thresholds must be 0–1")
    eligible=[r for r in ranked if (min_topic_score is None or r["components"]["topic"]>=min_topic_score) and (max_repeat is None or r["components"]["repeat"]<=max_repeat)]
    if not eligible:raise ValueError("No candidate meets the requested proxy-quality threshold; increase search width or revise theme. Thresholds are not human quality guarantees.")
    best=eligible[0]
    return {"topic":selected,"theme":theme,"plan":plan_lines,"candidate":best["candidate"],"score":best["score"],"components":best["components"],"candidates":len(pool),"backend":backend,"routing":router}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True);p.add_argument("--theme",default="nỗi nhớ quê hương");p.add_argument("--topic",choices=TOPIC_NAMES);p.add_argument("--prefix",default="");p.add_argument("--lines",type=int,default=4);p.add_argument("--keyword",action="append",default=[]);p.add_argument("--mode",choices=["free","sample","beam","rerank"],default="rerank");p.add_argument("--device",default="auto");p.add_argument("--semantic-backend",choices=["embedding","lexical"],default="embedding");p.add_argument("--embed-device",default="cpu");p.add_argument("--local-only",action="store_true");p.add_argument("--width",type=int,default=16);p.add_argument("--pools",type=int,default=2);p.add_argument("--seed",type=int,default=42);p.add_argument("--plan",action="store_true");p.add_argument("--embedding-model");p.add_argument("--embedding-revision");p.add_argument("--min-topic-score",type=float);p.add_argument("--max-repeat",type=float)
    a=p.parse_args()
    r=generate(a.run,a.theme,a.topic,a.prefix,a.lines,a.keyword,a.mode,a.device,a.semantic_backend,a.embed_device,a.local_only,a.width,a.pools,a.seed,a.plan,a.embedding_model,a.embedding_revision,a.min_topic_score,a.max_repeat)
    if r["topic"]=="khác" and not a.topic:print("Theme routing uncertain: provide --topic explicitly for stronger conditioning.")
    print("Topic:",r["topic"],"| candidates:",r["candidates"],"| score:",r["score"])
    if r.get("routing"):print("Topic route:",r["routing"])
    if r["plan"]:print("Soft content plan:",r["plan"])
    print(r["candidate"].text);print("Form:",form_metrics(r["candidate"].lines,a.lines));print("Scoring:",r["components"])
if __name__=="__main__":main()
