"""Discover a refusal circuit with IBCircuit, without running fine-tuning."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from compare_individual import refusal_ib_scores
from run import save


def discover(args):
    run_dir = args.run_dir.resolve()
    required = [run_dir / name for name in ("config.json", "splits.json")]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Run {run_dir} is missing {', '.join(missing)}")
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads(required[0].read_text(encoding="utf-8"))
    data = json.loads(required[1].read_text(encoding="utf-8"))
    if "refusal_sft" not in data:
        raise ValueError("This run has no refusal_sft split for clean-only refusal IBCircuit")
    defaults = dict(config.get("refusal_discovery", {}))
    if defaults.get("scorer", "ibcircuit") != "ibcircuit":
        defaults = {}
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    step = args.checkpoint_step if args.checkpoint_step is not None else config["steps"]
    checkpoint = run_dir / args.arm / f"step-{step}"
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"No saved checkpoint at {checkpoint}")
    discovery = {
        "scope": args.scope or defaults.get("scope", "both"),
        "answer_scope": args.answer_scope or defaults.get("answer_scope", "full"),
        "loss": args.loss or defaults.get("loss", "ce"),
        "examples": args.examples or defaults.get("examples", min(64, len(data["refusal_sft"]["train"]))),
        "batch_size": args.batch_size or defaults.get("batch_size", 4),
        "steps": args.steps or defaults.get("steps", 100),
        "lr": args.lr or defaults.get("lr", 0.05),
        "beta": args.beta or defaults.get("beta", 0.01),
    }
    top_k = args.top_k or defaults.get("top_k", config.get("top_k", 2))
    gpu = torch.device(device).type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    experiment = SimpleNamespace(c=config, data=data, device=torch.device(device))
    result = refusal_ib_scores(experiment, checkpoint, discovery, top_k, args.output)
    if gpu:
        torch.cuda.synchronize(device)
    result.update(arm=args.arm, checkpoint_step=step, device=device,
                  seconds=time.perf_counter() - start)
    result["gpu_hours"] = result["seconds"] / 3600 if gpu else 0.0
    save(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("base", "sql_only", "refusal_only", "joint"), default="base")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scope", choices=("mlp", "heads", "both"))
    parser.add_argument("--answer-scope", choices=("single", "full"))
    parser.add_argument("--loss", choices=("ce", "kl"))
    parser.add_argument("--examples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    try:
        discover(args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
