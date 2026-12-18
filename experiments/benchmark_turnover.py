"""Isolated common-timer replays of the final mixed-stream comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from .adaptive_mechanisms import mixed_data
from .benchmark_followup import replay
from .run_followup import build as build_original
from .run_mechanisms import write_json
from .turnover_algorithms import build


def selected_jobs(root, include_references=True):
    previous = json.loads((root/"report"/"mixed.json").read_text())
    jobs = [(r["group"], Path(r["source"]), r["specification"], False)
            for r in previous if r["rounds"] == 30000 and r["seed"] == 10
            and r["group"] in {"defensive", "adaptive_defensive", "dyadic_logistic", "dyadic_squared", "logistic"}]
    directory = root/"turnover_ensembles"/"mixed_T30000_seed10"
    choices = json.loads((directory/"selection.json").read_text())
    # Selected and fixed-default aliases share a replay if their states coincide.
    by_id = {}
    entries = {**choices["selected"], **(choices["references"] if include_references else {})}
    for group, row in entries.items():
        by_id.setdefault(row["id"], [row, []])[1].append(group)
    for identifier, (row, groups) in by_id.items():
        jobs.append(("; ".join(groups), directory/"evaluation"/(identifier+".json"), row["specification"], True))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = Path("experiments/out/mechanisms")
    X, y, _, _ = mixed_data(30000, 10)
    jobs = selected_jobs(root)
    output = []
    for group, path, spec, new in jobs:
        with np.load(path.with_suffix(".npz")) as trace:
            expected = trace["scores"].copy()
        factory = lambda s=spec, new=new: (build if new else build_original)(s, X.shape[1], len(y))
        result = dict(group=group, specification=spec, source=str(path),
                      **replay(factory, X, y, expected, args.repeats))
        output.append(result)
        write_json(root/"report"/"turnover_timing.json", dict(results=output,
          note="Seed 10, T=30000, isolated median of three full-stream replays. Shared features; "
               "predict/update and one-score logging timed. State is deduplicated retained Python/NumPy "
               "object size, not RSS. Exact equality to the saved forecast trace is required."))
        print(group, result["microseconds_per_round"], result["final_state_bytes"][0], flush=True)


if __name__ == "__main__":
    main()
