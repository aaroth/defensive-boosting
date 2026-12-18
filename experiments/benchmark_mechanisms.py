"""Isolated replay timings for selected finite-class models; exact trace checks."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .run_mechanisms import finite_data, run_model, write_json, BudgetStop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("experiments/out/mechanisms/finite_v2/majority_seed10"))
    parser.add_argument("--minutes", type=float, default=1.5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    manifest = json.loads((args.directory/"manifest.json").read_text())
    X, y, _, _, _ = finite_data(manifest["name"], manifest["rounds"], manifest["seed"])
    deadline = time.time()+60*args.minutes
    output = args.directory.parent.parent/"report"/"isolated_timing.json"
    results = []
    try:
        for path in sorted((args.directory/"evaluation").glob("*.json")):
            row = json.loads(path.read_text())
            with np.load(path.with_suffix(".npz")) as trace:
                expected = trace["scores"].copy()
            seconds = []
            for _ in range(args.repeats):
                scores, _, duration, _ = run_model(row["specification"], X, y, len(y), deadline)
                np.testing.assert_array_equal(scores, expected)
                seconds.append(duration)
            results.append(dict(group=row["group"], specification=row["specification"],
                           seconds=seconds, microseconds_per_round=1e6*float(np.median(seconds))/len(y),
                           estimated_peak_state_bytes=max(v for _, v in row["state_bytes_samples"])))
            write_json(output, dict(stream=manifest["name"], seed=manifest["seed"], results=results,
                       note="Isolated full-history predict/update and two-value logging; loading, diagnostics and memory sampling excluded."))
            print(row["group"], results[-1]["microseconds_per_round"], flush=True)
    except BudgetStop:
        print("Timing budget reached; completed methods preserved.")


if __name__ == "__main__":
    main()
