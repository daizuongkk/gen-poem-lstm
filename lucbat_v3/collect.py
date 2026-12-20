"""Register verified single-poem snapshots from Tản Đà, 1925; pinned source URLs."""
import argparse,hashlib
from pathlib import Path
from lucbat_v2.common import read_json,write_json
from lucbat_v2.corpus import fetch,parse_page,revision_url,public_domain_evidence,extract
PARENT="https://vi.wikisource.org/w/index.php?title=Th%C6%A1_T%E1%BA%A3n_%C4%90%C3%A0&oldid=146020"
PAGES={17:("Thề non nước",146175),18:("Nói truyện với bóng",146195),19:("Chơi Huế",146210),20:("Trông giăng cảm tưởng",146215)}
def collect(manifest,cache=None):
    p=Path(manifest);m=read_json(p);entries=m["sources"]
    parent=(Path(cache)/"v3_wiki_0.html").read_bytes() if cache else fetch(PARENT)
    root,_=parse_page(parent);evidence=public_domain_evidence(root)
    if not evidence or revision_url(root)!=PARENT:raise ValueError("Parent rights/revision not verified")
    for n,(title,rev) in PAGES.items():
        sid=f"tan_da_{n}"
        if any(s["id"]==sid for s in entries):continue
        url=f"https://vi.wikisource.org/w/index.php?title=Th%C6%A1_T%E1%BA%A3n_%C4%90%C3%A0/{n}&oldid={rev}"
        blob=(Path(cache)/f"v3_wiki_{n}.html").read_bytes() if cache else fetch(url)
        r,_=parse_page(blob)
        if revision_url(r)!=url:raise ValueError("Unexpected revision")
        # Each of these four pages is one named poem in the source's explicit lục bát section.
        # Collapse DOM paragraph separators within that verified single poem only; no cross-poem joining.
        raw="\n".join(l for l in extract(blob).splitlines() if l.strip())+"\n"
        file=f"raw/{sid}.txt"; (p.parent/file).write_text(raw,encoding="utf-8",newline="\n")
        entries.append({"id":sid,"title":title,"author":"Tản Đà (1889–1939)","group":"tan_da","work":title,
            "url":url,"parent_url":PARENT,"rights":"Public-domain original (1925 edition; author died 1939); Wikisource transcription CC BY-SA; attribution required",
            "evidence":evidence+" Parent edition 1925; parent TOC explicitly lists this poem under Điệu lục bát.",
            "sha256":hashlib.sha256(raw.encode()).hexdigest(),"file":file,"adapter":"single_poem_snapshot",
            "genre":"lyrical","split_preference":"train","source_version":"v3"})
        print("Registered",sid,len(raw.splitlines()),"lines")
    write_json(p,m)
if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--manifest",default="data/sources.json");x=a.parse_args();collect(x.manifest)
