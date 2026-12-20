"""Pinned Wikisource corpus, conservative DOM-based verse extraction."""
from __future__ import annotations
import argparse
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import quote,urljoin
from lxml import html
from .common import read_json,write_json,sha256

BASE="https://vi.wikisource.org"
UA="LucBat-LSTM-V2/1.0 (educational research; low-rate pinned downloads)"
def fetch(url):
    with urlopen(Request(url,headers={"User-Agent":UA}),timeout=60) as r:
        payload=r.read(15_000_001)
    if len(payload)>15_000_000: raise ValueError("Page exceeds size bound")
    return payload
def parse_page(payload):
    root=html.fromstring(payload)
    return root,root.xpath('//*[@id="mw-content-text"]')[0]
def revision_url(root):
    links=root.xpath('//a[contains(@href,"oldid=")]/@href')
    if not links: raise ValueError("Missing permalink")
    return urljoin(BASE,links[0])
def public_domain_evidence(root):
    texts=[" ".join(p.text_content().split()) for p in root.xpath('//*[@id="mw-content-text"]//p')]
    return next((p for p in texts if "phạm vi công cộng" in p.lower()),None)
def extract(payload, min_lines=2, largest_only=False):
    """Only verse blocks with explicit BR; remove structural references by DOM, not arbitrary digits."""
    root,div=parse_page(payload)
    blocks=[]
    for p in div.xpath('.//p[.//br]'):
        if p.xpath('ancestor::*[contains(@class,"reflist") or contains(@class,"references") or contains(@class,"navbox")]'):
            continue
        # Ignore annotation-only blocks, remove superscript references and counters while keeping tails.
        if len(p.xpath('.//br'))+1<min_lines: continue
        for el in p.xpath('.//sup | .//span[contains(concat(" ",normalize-space(@class)," ")," OptionText ")] | .//span[@title="Số thứ tự"]'):
            if el.getparent() is not None: el.drop_tree()
        for br in p.xpath('.//br'):
            tail=br.tail or ""
            br.tail="\n"+tail.lstrip("\r\n")
        ls=[line.strip() for line in p.text_content().splitlines()]
        while ls and not ls[0]:ls.pop(0)
        while ls and not ls[-1]:ls.pop()
        if len(ls)>=min_lines:
            blocks.append(ls)
    if not blocks: raise ValueError("No verse block")
    if largest_only: blocks=[max(blocks,key=len)]
    return "\n\n".join("\n".join(b) for b in blocks)+"\n"

def verify(manifest="data/sources.json",refresh=False):
    manifest=Path(manifest)
    entries=read_json(manifest)["sources"]
    if len({s["id"] for s in entries})!=len(entries):raise ValueError("duplicate IDs")
    for s in entries:
        for key in ("id","group","title","author","url","rights","evidence","sha256","file"):
            if not s.get(key):raise ValueError(f"{s.get('id')}: missing {key}")
        path=manifest.parent/s["file"]
        if (refresh and s.get("adapter")=="wiki_br") or not path.exists():
            if s.get("adapter")!="wiki_br":
                raise ValueError(f"{s['id']}: existing historical snapshot is required")
            text=extract(fetch(s["url"]),s["min_lines"],s.get("largest_only",False))
            import hashlib
            if hashlib.sha256(text.encode()).hexdigest()!=s["sha256"]:raise ValueError(f"{s['id']}: refreshed bytes changed; review!")
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(text.encode())
        if sha256(path)!=s["sha256"]:raise ValueError(f"Checksum mismatch: {path}")
    return entries

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",default="data/sources.json");p.add_argument("--refresh",action="store_true")
    a=p.parse_args();entries=verify(a.manifest,a.refresh);print(f"Verified {len(entries)} pinned sources")
if __name__=="__main__":main()
