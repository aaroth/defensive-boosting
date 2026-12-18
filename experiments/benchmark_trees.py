"""Replay selected tree models in isolation, checking forecasts while timing."""

import argparse
import json
from pathlib import Path

import numpy as np

from .report_trees import chosen, audit_dataset
from .run_trees import predict
from .run_revision import write_json
from .tree_streams import load_tree_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--groups", nargs="+", help="specific selection groups instead of category winners")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text())
    config = json.loads((args.dataset_dir.parent / "run_config.json").read_text())
    data = load_tree_data(manifest["name"], seed=manifest["seed"], rounds=config["rounds"],
                          max_rows=config["max_rows"], validation_fraction=config["validation_fraction"])
    if data.metadata["data_sha256"] != manifest["metadata"]["data_sha256"]:
        raise AssertionError("benchmark data changed")
    rows = audit_dataset(args.dataset_dir)
    if args.groups and set(args.groups) - {row["selection_group"] for row in rows}:
        parser.error("requested selection group is absent from this dataset")
    categories = [["defensive_hard", "defensive_soft", "defensive_adaptive"],
                  ["tree"], ["calibrated_tree"], ["logistic"], ["squared_ogd"],
                  ["ogb_hard", "ogb_soft", "ogb_adaptive"], ["osboost"], ["bbm"], ["adaboost_ol"]]
    choices = ([row for row in rows if row["selection_group"] in args.groups]
               if args.groups else [chosen(rows, families) for families in categories])
    records = []
    for row in choices:
        if row is None:
            continue
        reference = np.load(Path(row["path"]).with_suffix(".npz"))["scores"]
        times = []
        for _ in range(args.repeats):
            scores, _, seconds, state = predict(row["specification"], data, len(data.y), data.validation_end)
            np.testing.assert_array_equal(reference, scores)
            times.append(seconds)
        record = dict(specification=row["specification"], times_seconds=times,
                      evaluation_microseconds_per_round=1e6*float(np.median(times))/(len(data.y)-data.validation_end),
                      tree_statistics=state, predictions_verified=True,
                      brier=row["evaluation"]["mse"])
        records.append(record)
        print(record, flush=True)
        write_json(args.out, dict(dataset=str(args.dataset_dir), results=records,
                                 repeats=args.repeats, completed=False,
                                 timing_scope="predict/update and score logging; input loading excluded"))
    write_json(args.out, dict(dataset=str(args.dataset_dir), results=records,
                             repeats=args.repeats, completed=True,
                             timing_scope="predict/update and score logging; input loading excluded"))


if __name__ == "__main__":
    main()
