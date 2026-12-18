"""Isolated cross-suite replays with a common timer and model-state sampler."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .adaptive_mechanisms import mixed_data
from .matched_trees import MatchedTree, drift_data
from .mechanism_algorithms import state_bytes
from .run_followup import build as followup_build
from .run_mechanisms import build as finite_build, finite_data, write_json


def replay(factory, X, y, expected, repeats):
    durations, sizes = [], []
    for _ in range(repeats):
        model = factory()
        scores = np.empty(len(y))
        start = time.perf_counter()
        for t, (x, label) in enumerate(zip(X, y)):
            scores[t] = model.step(x, int(label))["score"]
        durations.append(time.perf_counter()-start)
        np.testing.assert_array_equal(scores, expected)
        sizes.append(state_bytes(model))
    return dict(seconds=durations, microseconds_per_round=1e6*float(np.median(durations))/len(y),
                final_state_bytes=sizes)


def selected_path(directory, family, split=None):
    choices = json.loads((directory/"selection.json").read_text())
    if split is not None:
        choices = choices[str(split)]
    for row in choices:
        if row["specification"].get("family") == family:
            return directory/"evaluation"/(row["id"]+".json")
    raise ValueError((directory, family))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/out/mechanisms"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    jobs = []
    X, y, _, _, _ = finite_data("majority", 20000, 10)
    for suite in ["finite_v2", "finite_counts"]:
        directory = args.root/suite/"majority_seed10"
        for path in sorted((directory/"evaluation").glob("*.json")):
            row = json.loads(path.read_text())
            if row["group"].startswith("ogb_") or (suite == "finite_v2" and row["group"] in {"defensive", "logistic", "squared"}):
                jobs.append(("finite_majority", row["group"], path, X, y,
                             lambda s=row["specification"]: finite_build(s, X.shape[1])))
    mixed_X, mixed_y, _, _ = mixed_data(30000, 10)
    for family in ["defensive", "adaptive_defensive", "dyadic_squared", "logistic", "restart_logistic", "dyadic_logistic"]:
        suite = "mixed_logistic" if family == "dyadic_logistic" else "mixed_v1"
        path = selected_path(args.root/suite/"mixed_T30000_seed10", family, 12437)
        spec = json.loads(path.read_text())["specification"]
        jobs.append(("mixed", family, path, mixed_X, mixed_y,
                     lambda s=spec: followup_build(s, mixed_X.shape[1], len(mixed_y))))
    tree_X, tree_y, _ = drift_data("sign", 16000, 10)
    directory = args.root/"matched_v1"/"sign_seed10"
    choices = json.loads((directory/"selection.json").read_text())["8000"]
    for row in choices:
        spec = row["specification"]
        if spec["signal"] == "hard" and not spec["restart"]:
            path = directory/"evaluation"/(row["id"]+".json")
            jobs.append(("tree_sign", spec["training"]+"_"+spec["readout"], path, tree_X, tree_y,
                         lambda s=spec: MatchedTree(**s)))
    for family in ["ogb_soft", "osboost"]:
        path = selected_path(args.root/"tree_ensembles"/"sign_T16000_seed10", family, 8000)
        spec = json.loads(path.read_text())["specification"]
        jobs.append(("tree_sign", family+"_N=20", path, tree_X, tree_y,
                     lambda s=spec: followup_build(s, 0, len(tree_y))))
    rows = []
    for suite, group, path, contexts, labels, factory in jobs:
        with np.load(path.with_suffix(".npz")) as data:
            expected = data["scores"].copy()
        row = dict(suite=suite, group=group, source=str(path),
                   **replay(factory, contexts, labels, expected, args.repeats))
        rows.append(row)
        write_json(args.root/"report"/"followup_timing.json", dict(results=rows,
              note="Isolated seed-10 replays. Full-history prediction/update and one-score logging. "
                   "Loading, features and state sampling excluded. State is a deduplicated Python/NumPy "
                   "object-graph estimate, not RSS; opaque external buffers may be undercounted."))
        print(suite, group, row["microseconds_per_round"], row["final_state_bytes"][0], flush=True)


if __name__ == "__main__":
    main()
