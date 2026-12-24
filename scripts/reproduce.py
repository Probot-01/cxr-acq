"""T7.A1: one command per paper regenerates every table and figure from the original sources.

Usage (on the approved machine, from a fresh clone at the pre-registered commit, with data in place):
  python scripts/reproduce.py --paper p2 --dry-run              # list the commands
  python scripts/reproduce.py --paper p2                        # all steps that need no test access
  CXR_UNLOCK_TEST=1 python scripts/reproduce.py --paper p2 --unlock-test   # also the confirmatory steps
  python scripts/reproduce.py --paper p2 --from t5a1_e22 --only t5a1_e22,t5a2_e23

Steps come from configs/reproduce/<paper>.yaml. A step marked ``test: true`` runs only with
--unlock-test, and CXR_UNLOCK_TEST is passed to that step alone (other steps never see it).
Each step's stdout/stderr and the list of missing outputs go to reports/reproduce/<paper>_<utc>.log.
Nothing here records decisions (no --record) or edits DECISIONS.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

import yaml

from cxr.repro import Pipeline, check_scripts


def load(paper: str, path: str | None = None) -> Pipeline:
    p = Path(path or f"configs/reproduce/{'paper1' if paper == 'p1' else 'paper2'}.yaml")
    pl = Pipeline.model_validate(yaml.safe_load(p.read_text()))
    if pl.paper != paper:
        raise ValueError(f"{p} is for {pl.paper}, not {paper}")
    return pl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", required=True, choices=["p1", "p2"])
    ap.add_argument("--pipeline", default=None, help="pipeline file (default configs/reproduce/<paper>.yaml)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--unlock-test", action="store_true", help="run the confirmatory (test) steps too")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--only", default=None, help="comma-separated step ids")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    ap.add_argument("--log-dir", default="reports/reproduce")
    a = ap.parse_args(argv)
    pl = load(a.paper, a.pipeline)
    steps = pl.select(a.start, a.only.split(",") if a.only else None)
    problems = check_scripts(pl)
    if a.unlock_test and os.environ.get("CXR_UNLOCK_TEST") != "1":
        print("--unlock-test needs CXR_UNLOCK_TEST=1 in the environment (an explicit, logged unlock)", file=sys.stderr)
        return 2
    base_env = {k: v for k, v in os.environ.items() if k != "CXR_UNLOCK_TEST"}
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = Path(a.log_dir) / f"{a.paper}_{stamp}{'_dry' if a.dry_run else ''}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with log_path.open("w") as log:
        log.write(f"# reproduce {a.paper} {stamp}\n")
        for p in problems:
            log.write(f"PROBLEM {p}\n")
            print(f"PROBLEM {p}", file=sys.stderr)
        for s in steps:
            cmd = s.command(sys.executable)
            if s.status == "pending":
                msg = f"SKIP {s.id} (pending: {s.note or 'script not written yet'})"
            elif s.test and not a.unlock_test:
                msg = f"SKIP {s.id} (needs --unlock-test)"
            else:
                tags = ("  [test]" if s.test else "") + ("  [gpu]" if s.gpu else "")
                msg = f"RUN  {s.id}: {' '.join(cmd[1:])}{tags}"
            print(msg)
            log.write(msg + "\n")
            if a.dry_run or msg.startswith("SKIP"):
                continue
            env = dict(base_env)
            if s.test:
                env["CXR_UNLOCK_TEST"] = "1"
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            log.write(r.stdout + r.stderr)
            missing = [o for o in s.outputs if not Path(o).exists()]
            for o in missing:
                log.write(f"MISSING OUTPUT {o}\n")
            ok = r.returncode == 0 and not missing
            log.write(f"{'OK' if ok else 'FAILED'} {s.id} (exit {r.returncode})\n")
            if not ok:
                failed += 1
                print(f"FAILED {s.id}: exit {r.returncode}, missing {missing}\n{r.stderr[-2000:]}", file=sys.stderr)
                if not a.keep_going:
                    break
    print(f"log: {log_path}")
    return 1 if failed or (problems and not a.dry_run) else 0


if __name__ == "__main__":
    sys.exit(main())
