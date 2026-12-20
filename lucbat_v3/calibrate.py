"""Fit a small predeclared ranking grid on human-rated validation candidates, never challenge."""
import argparse,csv,itertools,statistics
from collections import defaultdict
from pathlib import Path
from lucbat_v2.common import read_json,write_json
from .quality import DEFAULT_WEIGHTS,DEFAULT_GATES
DIMS=("fluency_1_5","coherence_1_5","theme_1_5","imagery_1_5")
def fit(evaluation,sheets,output):
    base=Path(evaluation);p=read_json(base/"evaluation.json")["protocol"];mapping=read_json(base/"human_review_key.json")
    if p["split"]!="validation" or mapping["split"]!="validation" or p["backend"]!="embedding":raise ValueError("Calibration requires embedding validation experiment")
    candidates={x["id"]:x for x in read_json(base/"candidate_scores.json")}
    scores=defaultdict(list);seen=set()
    for f in sheets:
        with open(f,encoding="utf-8-sig",newline="") as h:
            for r in csv.DictReader(h):
                v=[r[k].strip() for k in DIMS]
                if not any(v):continue
                if any(x not in "12345" or len(x)!=1 for x in v) or not r["reviewer"].strip():raise ValueError("All 4 scores 1–5 and reviewer ID required")
                id_=mapping["ids"][r["blind_id"]];key=(id_,r["reviewer"].strip())
                if key in seen:raise ValueError("Duplicate rating")
                seen.add(key);scores[id_].append([int(x) for x in v])
    # Human means per candidate; at least 3 independently named reviewers for inclusion.
    rated={k:[statistics.mean(v[i] for v in rs) for i in range(4)] for k,rs in scores.items() if len(rs)>=3}
    groups=defaultdict(list)
    for k,v in rated.items():
        c=candidates[k];groups[(c["prompt_id"],c["seed"])].append((c,statistics.mean(v),min(v)>=3))
    groups={k:v for k,v in groups.items() if len(v)>=2}
    if len(groups)<4 or len({k[0] for k in groups})<4 or len(rated)<12:raise ValueError("Need >=12 candidates, >=4 validation prompts with >=2 rated candidates each, >=3 reviewers per candidate")
    def rank_score(c,w):
        s=c["components"];return sum(w[k]*s[k] for k in ("lm","topic","coherence","plan","coverage","novelty"))-w["repeat"]*s["repeat"]-w["fragment"]*s["fragment"]
    grid=[]
    for lm,t,repeat in itertools.product([.10,.18,.25],[.30,.34,.42],[.22,.32,.45]):
        w={**DEFAULT_WEIGHTS,"lm":lm,"topic":t,"repeat":repeat}
        utility=statistics.mean(max(v,key=lambda z:rank_score(z[0],w))[1] for v in groups.values())
        grid.append((utility,w))
    utility,w=max(grid,key=lambda z:z[0])
    all_rated=[z for v in groups.values() for z in v]
    # Choose warning gates by balanced accuracy against human acceptability, not hard rejection.
    pos=sum(z[2] for z in all_rated);neg=len(all_rated)-pos
    if not pos or not neg:raise ValueError("Need human-acceptable and unacceptable validation examples to calibrate warning gates")
    gs=[]
    for t,r in itertools.product([.20,.30,.35,.40,.50],[.06,.10,.12,.18,.25]):
        decisions=[z[0]["components"]["topic"]>=t and z[0]["components"]["repeat"]<=r for z in all_rated]
        bal=.5*(sum(a and z[2] for a,z in zip(decisions,all_rated))/pos+sum(not a and not z[2] for a,z in zip(decisions,all_rated))/neg)
        gs.append((bal,{"min_topic":t,"max_repeat":r}))
    bal,g=max(gs,key=lambda z:z[0])
    write_json(output,{"split":"validation","checkpoint_sha256":p["checkpoint_sha256"],"backend":p["backend"],"revision":p["revision"],"prompt_bank_sha256":p["prompt_bank_sha256"],"weights":w,"gates":g,"rated_candidates":len(rated),"paired_groups":len(groups),"validation_top_mean_human":utility,"validation_gate_balanced_accuracy":bal,"limitations":"Fitted on reviewed subset of validation candidate pools; in-sample estimates, not held-out human quality. Warning only."})
if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--evaluation",required=True);a.add_argument("--sheets",nargs="+",required=True);a.add_argument("--output",required=True);x=a.parse_args();fit(x.evaluation,x.sheets,x.output)
