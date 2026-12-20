"""Full V2 pipeline with same-data vanilla baseline, conditional model and paired evaluation."""
import argparse
from pathlib import Path
from .common import read_json
from .data import prepare
from .train import train
from .evaluate import evaluate

from .semantic import DEFAULT_REVISION

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",default="configs/gpu_6gb.json");p.add_argument("--manifest",default="data/sources.json");p.add_argument("--data",default="data/processed");p.add_argument("--run",required=True);p.add_argument("--device",default="auto");p.add_argument("--reviews");p.add_argument("--require-reviewed",action="store_true");p.add_argument("--lexical-labels-only",action="store_true");p.add_argument("--semantic-backend",choices=["embedding","lexical"],default="embedding");p.add_argument("--local-only",action="store_true");p.add_argument("--quick",action="store_true");p.add_argument("--embedding-revision",default=DEFAULT_REVISION);p.add_argument("--reuse-prepared",action="store_true")
    a=p.parse_args();cfg=read_json(a.config);root=Path(a.run)
    if not a.reuse_prepared:prepare(a.manifest,a.data,cfg["seed"],cfg["min_freq"],cfg["min_tone"],a.reviews,a.require_reviewed,not a.lexical_labels_only,a.local_only,a.embedding_revision)
    elif a.reviews or a.require_reviewed:raise ValueError("Cannot apply reviews when reusing prepared data")
    train(a.config,a.data,root/"vanilla",a.device,False)
    train(a.config,a.data,root/"conditional",a.device,True)
    evaluate(root/"conditional",root/"vanilla",a.data,root/"evaluation",a.device,a.semantic_backend,a.quick,a.local_only,a.embedding_revision)
if __name__=="__main__":main()
