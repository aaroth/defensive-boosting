"""Print or run ICLR experiments in a separate, resumable workspace."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "iclr2027/reference"


def commands(args):
    common = ["--minutes", str(args.minutes), "--workers", str(args.workers)]
    base = "experiments/out/mechanisms/"
    jobs = []
    def run(module, *options):
        jobs.append([sys.executable, "-m", "experiments."+module, *options])
    if args.suite == "smoke":
        run("run_mechanisms", "--datasets", "majority", "probabilities",
            "--rounds", "200", "--seeds", "10", "--counts", "2",
            "--out", base+"smoke", *common)
    elif args.suite == "stationary":
        for folder, counts in [("finite_v2", ["20"]), ("finite_counts", ["5", "100"])]:
            run("run_mechanisms", "--counts", *counts, "--out", base+folder, *common)
        run("run_ogb_sensitivity", "--workers", str(args.workers))
        run("report_followup", "--stationary-only")
    elif args.suite == "mixed":
        families = ["defensive", "adaptive_defensive", "logistic", "squared",
                    "restart_logistic", "restart_squared", "dyadic_squared"]
        for folder, names in [("mixed_v1", families), ("mixed_logistic", ["dyadic_logistic"])]:
            run("run_followup", "--suite", "mixed", "--families", *names,
                "--out", base+folder, *common)
        run("report_followup", "--mixed-only")
        for suite in ["controls", "ensembles"]:
            run("run_turnover", "--suite", suite, "--out", base+"turnover_"+suite, *common)
        run("report_turnover")
        run("run_mixed_classifiers", "--workers", str(args.workers))
        run("report_mixed_classifiers")
    elif args.suite == "trees":
        run("run_matched_trees", "--out", base+"matched_v1", *common)
        run("run_followup", "--suite", "trees", "--out", base+"tree_ensembles", *common)
        run("run_trees", "--datasets", "bands_majority", "--rounds", "15000",
            "--seeds", "0", "1", "2", "3", "4", "--depths", "4", "--graces", "50",
            "--families", "defensive_hard", "defensive_soft", "defensive_adaptive",
            "--workers", str(args.workers), "--out", "experiments/out/trees/bands_repeats")
        run("replay_tree_regret")
        run("report_followup", "--trees-only")
    elif args.suite == "timings":
        run("benchmark_mixed_classifiers")
    else:
        # Replay every recorded real-data protocol, not a test-selected subset.
        source = REFERENCE if REFERENCE.is_dir() else ROOT
        configs = sorted((source/"experiments/out/revision").glob("*/run_config.json"))
        configs = [p for p in configs if not p.parent.name.startswith("smoke")]
        if not configs:
            raise RuntimeError("Archived real-data configurations are missing")
        for path in configs:
            config = json.loads(path.read_text())
            options = []
            for key, value in config.items():
                if key == "code_sha256" or value is None or value is False:
                    continue
                options.append("--"+key.replace("_", "-"))
                if value is not True:
                    options += list(map(str, value if isinstance(value, list) else [value]))
            run("run_revision", *options)
        run("report_revision", *(str(p.parent.relative_to(source)) for p in configs),
            "--out", "experiments/out/revision/report")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True,
                        choices=["smoke", "stationary", "mixed", "real", "trees", "timings"])
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--minutes", default=1440., type=float)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    work = args.workdir.resolve()
    if args.workers < 1 or args.minutes <= 0:
        parser.error("--workers and --minutes must be positive")
    if work == ROOT or ROOT in work.parents or work in ROOT.parents:
        parser.error("Choose a work directory outside the archive")
    jobs = commands(args)
    for job in jobs:
        print(shlex.join(job), flush=True)
    if not args.execute:
        return
    marker = work / ".defensive-boosting"
    if work.exists() and not marker.is_file() and any(work.iterdir()):
        parser.error("Choose an empty directory or a previous reproduction workspace")
    if args.suite == "timings" and not (work/"experiments/out/mechanisms/mixed_classifiers/seed_metrics.csv").is_file():
        parser.error("Run --suite mixed in this work directory before timing")
    work.mkdir(parents=True, exist_ok=True)
    marker.touch()
    package = work/"experiments"
    package.mkdir(exist_ok=True)
    for source in (ROOT/"experiments").glob("*.py"):
        destination = package/source.name
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise RuntimeError("Code changed; choose a fresh work directory")
        shutil.copyfile(source, destination)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MPLCONFIGDIR=str(work/".mplconfig"))
    for job in jobs:
        result = subprocess.run(job, cwd=work, env=env)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
