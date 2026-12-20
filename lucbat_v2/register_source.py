"""Register an independently reviewed UTF-8 verse snapshot with explicit provenance."""
import argparse
from datetime import date
from pathlib import Path
import re
from .common import read_json,write_json,sha256

def register(manifest,input_path,id_,work,group,title,author,url,rights,evidence,license_url):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",id_):raise ValueError("Invalid source ID")
    if not all(str(x).strip() for x in (work,group,title,author,url,rights,evidence,license_url)):raise ValueError("All provenance fields required")
    m=Path(manifest);obj=read_json(m)
    if any(s["id"]==id_ for s in obj["sources"]):raise ValueError("Source ID already exists")
    text=Path(input_path).read_text(encoding="utf-8-sig")
    if not text.strip():raise ValueError("Empty input")
    dest=m.parent/"raw"/f"{id_}.txt"
    if dest.exists():raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(text.encode())
    obj["sources"].append({"id":id_,"work":work,"group":group,"title":title,"author":author,"url":url,"rights":rights,"evidence":evidence,
      "license_url":license_url,"retrieved":date.today().isoformat(),"file":f"raw/{id_}.txt","sha256":sha256(dest),"adapter":"reviewed_local_snapshot"})
    write_json(m,obj);print("Registered",id_,sha256(dest))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",default="data/sources.json")
    for k in ("input","id","work","group","title","author","url","rights","evidence","license-url"):p.add_argument("--"+k,required=True)
    a=p.parse_args();register(a.manifest,a.input,a.id,a.work,a.group,a.title,a.author,a.url,a.rights,a.evidence,a.license_url)
