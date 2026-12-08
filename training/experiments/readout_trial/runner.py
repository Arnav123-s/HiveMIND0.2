"""Run the paired switch-machine trial; full grid is deliberately opt-in."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from .trial import Config, run_seed
from .report import render


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true",help="one seed, small scenario sizes")
    mode.add_argument("--full",action="store_true",help="at least ten paired seeds, specified grid")
    parser.add_argument("--seeds",type=int,default=10)
    parser.add_argument("--start-seed",type=int,default=31000)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args(argv)
    if args.full and args.seeds < 10:
        parser.error("--full requires at least ten paired seeds")
    config = Config(12,64,8,4,48) if args.smoke else Config()
    data = {"mode":"smoke" if args.smoke else "full","config":asdict(config),"seeds":[]}
    args.output.mkdir(parents=True,exist_ok=True)
    for seed in range(args.start_seed,args.start_seed+(1 if args.smoke else args.seeds)):
        result = run_seed(seed,config)
        data["seeds"].append(result)
        # Preserve each fully paired seed even if a long full run is interrupted.
        temp = args.output/"results.json.tmp"
        temp.write_text(json.dumps(data,indent=2)+"\n")
        temp.replace(args.output/"results.json")
        (args.output/"report.md").write_text(render(data))
        print(f"seed {seed}: "+", ".join(f"{a}={r['accuracy']:.4f}" for a,r in result["arms"].items()),flush=True)
    print(f"Wrote {args.output/'results.json'} and {args.output/'report.md'}",flush=True)


if __name__ == "__main__":
    main()
