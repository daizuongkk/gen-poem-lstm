"""Create per-source quality audit sample; does not pretend human review occurred."""
import argparse,csv,random
from collections import defaultdict
from pathlib import Path
from .common import read_json,write_json
from .poetics import form_metrics

def audit(data="data/processed",seed=42,n=3):
    data=Path(data);rows=defaultdict(list)
    for split in ("train","val","test"):
        for s in read_json(data/f"{split}.json"):rows[s["source"]].append((split,s))
    rng=random.Random(seed);form=defaultdict(lambda:[0,0]);count=0
    with (data/"source_audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["source","split","line","id","text","strict_form","topic","label_status","human_accept","notes"])
        for k,items in sorted(rows.items()):
            for split,s in rng.sample(items,min(n,len(items))):
                metrics=form_metrics(s["lines"],len(s["lines"]))
                w.writerow([k,split,s["line"],s["id"],"\n".join(" ".join(l) for l in s["lines"]),metrics["strict"]["passed"],s["topic"],s["label"]["status"],"",""]);count+=1
            for _,s in items:
                for m,v in form_metrics(s["lines"],len(s["lines"])).items():
                    form[m][0]+=v["passed"];form[m][1]+=v["total"]
    result={"sampled_stanzas":count,"manual_review":"not conducted","source_count_with_accepted_stanzas":len(rows),"full_corpus_form":{k:{"passed":a,"total":b,"rate":a/b} for k,(a,b) in form.items() if b}}
    write_json(data/"audit_summary.json",result);return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="data/processed");a=p.parse_args();print(audit(a.data))
