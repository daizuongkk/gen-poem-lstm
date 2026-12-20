"""Blind evaluation of outputs by mode, with duplicate poems shared across methods."""
import argparse,csv,random,statistics
from collections import defaultdict
from pathlib import Path
from lucbat_v2.common import read_json,write_json
DIMS=("fluency_1_5","coherence_1_5","theme_1_5","imagery_1_5")
def export_method_review(output,samples,split):
    out=Path(output);group={}
    for r in samples:
        if r["error"]:continue
        k=(r["prompt_id"],r["seed"],r["text"])
        if k not in group:group[k]={"theme":r["theme"],"prompt_id":r["prompt_id"],"seed":r["seed"],"text":r["text"],"modes":[]}
        group[k]["modes"].append(r["mode"])
    items=list(group.values());random.Random(735).shuffle(items);mapping={}
    with (out/"method_review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["blind_id","theme","poem","reviewer",*DIMS,"notes"])
        for i,z in enumerate(items,1):
            b=f"M{i:05d}";mapping[b]=z;w.writerow([b,z["theme"],z["text"],"","","","","",""])
    failures=[{"mode":r["mode"],"prompt_id":r["prompt_id"],"seed":r["seed"]} for r in samples if r["error"]]
    write_json(out/"method_review_key.json",{"split":split,"items":mapping,"failures":failures})
def aggregate(key,sheets,output):
    key=read_json(key);mapping=key["items"];ratings=defaultdict(list);seen=set()
    for p in sheets:
        with open(p,encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                v=[r[k].strip() for k in DIMS]
                if not any(v):continue
                b=r["blind_id"];rev=r["reviewer"].strip()
                if b not in mapping or not rev or any(x not in {"1","2","3","4","5"} for x in v):raise ValueError("Unknown ID or invalid reviewer/scores")
                if (b,rev) in seen:raise ValueError("Duplicate ID/reviewer")
                seen.add((b,rev));ratings[b].append(tuple(map(int,v)))
    if not ratings:raise ValueError("No human scores supplied. Do not invent ratings.")
    by=defaultdict(list)
    for id,r in mapping.items():
        for m in r["modes"]:by[m].append((id,r))
    result={"split":key["split"],"unique_reviewers":len({rev for _,rev in seen}),"rating_unit":"poem-average first; duplicate same poem/prompt/seed shared across modes; missing and generation errors reported", "modes":{}}
    for m,rows in by.items():
        present=[b for b,_ in rows if b in ratings]
        failures=sum(x["mode"]==m for x in key["failures"])
        a={"attempts":len(rows)+failures,"failed_generation":failures,"scored":len(present),"unscored":len(rows)-len(present),"scored_by_3_or_more":sum(len(ratings[b])>=3 for b in present),"dimensions":{}}
        for i,k in enumerate(DIMS):
            vals=[statistics.mean(z[i] for z in ratings[b]) for b in present]
            diffs=[abs(z[i]-other[i]) for b in present for j,z in enumerate(ratings[b]) for other in ratings[b][j+1:]]
            a["dimensions"][k]={"mean":statistics.mean(vals) if vals else None,"median":statistics.median(vals) if vals else None,"mean_absolute_reviewer_difference":statistics.mean(diffs) if diffs else None}
        result["modes"][m]=a
    write_json(output,result);return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--key",required=True);p.add_argument("--sheets",nargs="+",required=True);p.add_argument("--output",required=True);a=p.parse_args();print(aggregate(a.key,a.sheets,a.output))
