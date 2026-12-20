"""Register a rights-verified UTF-8 source for V3 additions; user must provide evidence."""
import argparse
from pathlib import Path
from lucbat_v2.register_source import register
from lucbat_v2.common import read_json,write_json
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",default="data/sources.json");p.add_argument("--locked",default="data/v2_locked")
    for x in ("input","id","work","group","title","author","url","rights","evidence","license-url"):p.add_argument("--"+x,required=True)
    p.add_argument("--genre",choices=["lyrical","folklore","narrative"],required=True);a=p.parse_args()
    groups={r["group"] for split in ("val","test") for r in read_json(Path(a.locked)/f"{split}.json")}
    if a.group in groups or a.group in {"mai_dinh","tre_coc"}:raise ValueError("Group is reserved for validation/test")
    register(a.manifest,a.input,a.id,a.work,a.group,a.title,a.author,a.url,a.rights,a.evidence,a.license_url)
    m=read_json(a.manifest);r=next(s for s in m["sources"] if s["id"]==a.id);r.update(source_version="v3",genre=a.genre,split_preference="train");write_json(a.manifest,m)
if __name__=="__main__":main()
