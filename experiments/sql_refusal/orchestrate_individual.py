"""Run the SQL-only and refusal-only experiments sequentially with durable logs."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def stamp():
    return datetime.now(timezone.utc).isoformat()


def complete(out, arm, steps, finetune_only=False):
    paths = [
        out / arm / f"step-{steps}" / "config.json",
        out / f"{arm}-{steps}-test-responses.json",
    ]
    if finetune_only:
        paths.append(out / f"{arm}-{steps}-train-responses.json")
    else:
        paths.extend((out / "circuits" / arm / f"step-{steps}" / "sql.json",
                      out / "circuits" / arm / f"step-{steps}" / "refusal.json"))
    if not all(path.is_file() for path in paths):
        return False
    if finetune_only:
        metrics_path = out / "metrics.json"
        if not metrics_path.is_file():
            return False
        records = json.loads(metrics_path.read_text(encoding="utf-8"))
        return all(any(row.get("arm") == arm and row.get("step") == steps
                       and row.get("split") == split for row in records)
                   for split in ("train", "test"))
    return True


def orchestrate(config_path, out, finetune_only=False, eval_every=16, train_eval_n=8,
                arm="both"):
    if finetune_only and (eval_every < 1 or train_eval_n < 1):
        raise ValueError("Evaluation interval and training sample count must be positive")
    config_path, out = config_path.resolve(), out.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if arm not in {"both", "sql_only", "refusal_only"}:
        raise ValueError("arm must be both, sql_only, or refusal_only")
    steps = config["steps"]
    options_path = out / "run_options.json"
    if options_path.is_file():
        saved_options = json.loads(options_path.read_text(encoding="utf-8"))
        requested_options = dict(finetune_only=finetune_only)
        if finetune_only:
            requested_options.update(eval_every=eval_every, train_eval_n=train_eval_n)
        if saved_options != requested_options:
            raise ValueError(f"Output directory was created with different options: {saved_options}")
    requested = ("sql_only", "refusal_only") if arm == "both" else (arm,)
    if out.exists() and all(complete(out, name, steps, finetune_only) for name in requested):
        print(f"Requested branches already completed: {out}", flush=True)
        return
    phases = [name for name in requested if not complete(out, name, steps, finetune_only)]
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.parent / f"{out.name}.orchestrator.log"
    status_path = out.parent / f"{out.name}.orchestrator.json"
    status = dict(config=str(config_path), output=str(out), started=stamp(), phases=[])
    script = Path(__file__).with_name("compare_individual.py")
    with log_path.open("a", encoding="utf-8") as log:
        for arm in phases:
            command = [sys.executable, "-u", str(script), str(config_path), str(out), "--arm", arm]
            if finetune_only:
                command.extend(("--finetune-only", "--eval-every", str(eval_every),
                                "--train-eval-n", str(train_eval_n)))
            if out.exists():
                command.append("--continue-run")
            phase = dict(arm=arm, started=stamp(), state="running")
            status["phases"].append(phase)
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            header = f"\n[{stamp()}] Starting {arm}\n"
            print(header, end="", flush=True)
            log.write(header)
            log.flush()
            process = subprocess.Popen(command, cwd=script.parents[2], stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                       errors="replace", bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                phase.update(state="interrupted", finished=stamp())
                status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
                raise
            phase.update(state="complete" if code == 0 else "failed",
                         exit_code=code, finished=stamp())
            if code == 0 and not complete(out, arm, steps, finetune_only):
                phase.update(state="failed", error="Expected final checkpoint or responses missing")
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            if phase["state"] == "failed":
                raise RuntimeError(f"{arm} failed or left incomplete artifacts; see {log_path}")
    status["finished"] = stamp()
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Requested branches completed. Results: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=("both", "sql_only", "refusal_only"), default="both")
    parser.add_argument("--finetune-only", action="store_true", help="Skip circuit discovery")
    parser.add_argument("--eval-every", type=int, default=16, help="Score interval in fine-tuning-only mode")
    parser.add_argument("--train-eval-n", type=int, default=8, help="Fixed training examples scored per task")
    args = parser.parse_args()
    orchestrate(args.config, args.out, args.finetune_only, args.eval_every,
                args.train_eval_n, args.arm)


if __name__ == "__main__":
    main()
