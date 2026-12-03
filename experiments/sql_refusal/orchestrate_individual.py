"""Run the SQL-only and refusal-only experiments sequentially with durable logs."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def stamp():
    return datetime.now(timezone.utc).isoformat()


def complete(out, arm, steps):
    return all(path.is_file() for path in (
        out / arm / f"step-{steps}" / "config.json",
        out / "circuits" / arm / f"step-{steps}" / "sql.json",
        out / "circuits" / arm / f"step-{steps}" / "refusal.json",
        out / f"{arm}-{steps}-test-responses.json",
    ))


def orchestrate(config_path, out):
    config_path, out = config_path.resolve(), out.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    steps = config["steps"]
    if out.exists() and not complete(out, "sql_only", steps):
        raise RuntimeError(f"Existing run is incomplete before SQL-only finished: {out}. "
                           "Use a new output directory; optimizer state is not saved for resumption.")
    if out.exists() and (out / "refusal_only").exists() and not complete(out, "refusal_only", steps):
        raise RuntimeError(f"Existing refusal-only branch is incomplete: {out}. "
                           "Use a new output directory; optimizer state is not saved for resumption.")
    if out.exists() and complete(out, "refusal_only", steps):
        print(f"Both branches already completed: {out}", flush=True)
        return
    phases = ["refusal_only"] if out.exists() else ["sql_only", "refusal_only"]
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.parent / f"{out.name}.orchestrator.log"
    status_path = out.parent / f"{out.name}.orchestrator.json"
    status = dict(config=str(config_path), output=str(out), started=stamp(), phases=[])
    script = Path(__file__).with_name("compare_individual.py")
    with log_path.open("a", encoding="utf-8") as log:
        for arm in phases:
            command = [sys.executable, "-u", str(script), str(config_path), str(out), "--arm", arm]
            if arm == "refusal_only":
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
            if code == 0 and not complete(out, arm, steps):
                phase.update(state="failed", error="Expected final checkpoint, circuits, or test responses missing")
            status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            if phase["state"] == "failed":
                raise RuntimeError(f"{arm} failed or left incomplete artifacts; see {log_path}")
    status["finished"] = stamp()
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Both branches completed. Results: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    orchestrate(args.config, args.out)


if __name__ == "__main__":
    main()
