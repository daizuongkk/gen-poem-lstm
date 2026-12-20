"""Train matched V3 baselines and evaluate locked token test + validation/challenge prompts."""
import argparse
from pathlib import Path
from lucbat_v2.common import read_json,write_json
from .data import prepare
from .train import train,test
from .benchmark import benchmark
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--config",default="configs/gpu_6gb.json");a.add_argument("--run",required=True);a.add_argument("--device",default="auto");a.add_argument("--data",default="data/processed");a.add_argument("--reviews");a.add_argument("--prepare",action="store_true");a.add_argument("--embedding-labels",action="store_true");a.add_argument("--embedding-device",choices=["cpu","cuda"],default="cpu");a.add_argument("--backend",choices=["embedding","lexical"],default="embedding");a.add_argument("--local-only",action="store_true");a.add_argument("--quick",action="store_true");a.add_argument("--parent-baseline",action="store_true");a.add_argument("--challenge",action="store_true");a.add_argument("--skip-generation",action="store_true");a.add_argument("--benchmark-baselines",action="store_true");x=a.parse_args()
    c=read_json(x.config);root=Path(x.run)
    if x.prepare:prepare(output=x.data,seed=c["seed"],min_freq=c["min_freq"],min_tone=c["min_tone"],reviews=x.reviews,embedding=x.embedding_labels,local_only=x.local_only,embedding_device=x.embedding_device)
    elif x.reviews or x.embedding_labels:raise ValueError("Use --prepare to change labels")
    modes=["vanilla"]+(["parent"] if x.parent_baseline else [])+["hierarchical"]
    for mode in modes:train(x.config,x.data,root/mode,x.device,mode)
    result={mode:test(root/mode,x.data,x.device) for mode in modes};write_json(root/"language_test.json",{"metrics":result,"protocol":"Same V3 vocab/text targets. Unknown and parent-only controls are matching-input views; oracle uses target-derived weak labels/keywords/intents; never interpret as unconditional perplexity."})
    if not x.skip_generation:
        for mode in modes if x.benchmark_baselines else ["hierarchical"]:
            benchmark(root/mode,root/("validation_"+mode),split="validation",device=x.device,backend=x.backend,local_only=x.local_only,quick=x.quick)
            if x.challenge:benchmark(root/mode,root/("challenge_"+mode),split="challenge",device=x.device,backend=x.backend,local_only=x.local_only,quick=x.quick)
if __name__=="__main__":main()
