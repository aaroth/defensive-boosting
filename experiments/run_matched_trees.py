"""Budgeted matched-tree study, with both validation protocols retained."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .matched_trees import MatchedTree, drift_data, specifications, group
from .mechanism_algorithms import state_bytes
from .run_mechanisms import BudgetStop, check_completed, write_json
from .run_revision import metrics, specification_id


def predict(spec, X, y, stop, deadline):
    model = MatchedTree(**spec)
    scores = np.empty(stop)
    for t in range(stop):
        if t % 100 == 0 and time.time() >= deadline:
            raise BudgetStop
        scores[t] = model.step(X[t], int(y[t]))["score"]
    return scores, state_bytes(model)


def run_one(job):
    name, seed, args, deadline, digest = job
    if time.time() >= deadline:
        return f"not started {name}/{seed}"
    X, y, metadata = drift_data(name, args.rounds, seed)
    output = args.out / f"{name}_seed{seed}"
    start, splits = len(y)//10, [len(y)//5, len(y)//2]
    write_json(output / "manifest.json", dict(metadata=metadata, code_sha256=digest,
               initialization_end=start, validation_ends=splits, specs=specifications()))
    selected = {split: {} for split in splits}
    try:
        for spec in specifications():
            identifier = specification_id({"family": "matched", **spec})
            path = output / "validation" / (identifier+".json")
            if path.exists():
                row = json.loads(path.read_text())
            else:
                scores, _ = predict(spec, X, y, max(splits), deadline)
                row = dict(id=identifier, specification=spec,
                           validation={str(s): metrics(scores[start:s], y[start:s], True) for s in splits})
                write_json(path, row)
            for split in splits:
                key = row["validation"][str(split)]["mse"], identifier
                if group(spec) not in selected[split] or key < selected[split][group(spec)][0]:
                    selected[split][group(spec)] = key, row
        choices = {str(split): [selected[split][key][1] for key in sorted(selected[split])]
                   for split in splits}
        write_json(output / "selection.json", choices)
        union = {row["id"]: row for rows in choices.values() for row in rows}
        for identifier, row in union.items():
            path = output / "evaluation" / (identifier+".json")
            trace = path.with_suffix(".npz")
            if path.exists() and trace.exists():
                continue
            scores, memory = predict(row["specification"], X, y, len(y), deadline)
            for split in splits:
                if abs(metrics(scores[start:split], y[start:split], True)["mse"]-row["validation"][str(split)]["mse"]) > 1e-12:
                    raise AssertionError("validation replay failed")
            result = dict(**row, stream=name, seed=seed, group=group(row["specification"]),
                          evaluation={str(s): metrics(scores[s:], y[s:], True) for s in splits},
                          state_bytes=memory,
                          blocks=[dict(start=lo, end=min(lo+1000, len(y)),
                                  **metrics(scores[lo:lo+1000], y[lo:lo+1000], True))
                                  for lo in range(0, len(y), 1000)])
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = trace.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, scores=scores, y=y)
            temporary.replace(trace)
            write_json(path, result)
            print(f"{name}/{seed} {result['group']} tail={result['evaluation'][str(splits[-1])]['mse']:.5f}", flush=True)
        return f"complete {name}/{seed}"
    except BudgetStop:
        return f"paused {name}/{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["sign", "coordinates", "stationary"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    parser.add_argument("--rounds", type=int, default=16000)
    parser.add_argument("--minutes", type=float, default=60.)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 100 or args.minutes <= 0 or args.workers < 1:
        parser.error("invalid run parameters")
    sources = [Path(__file__).with_name(name) for name in ["run_matched_trees.py", "matched_trees.py",
               "tree_oracles.py", "mechanism_algorithms.py", "run_mechanisms.py", "run_revision.py",
               "revision_baselines.py", "weak_learners.py", "algorithms.py"]]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    config = {k: v for k, v in vars(args).items() if k not in {"minutes", "workers"}}
    config.update(out=str(args.out), code_sha256=digest)
    path = args.out / "run_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("configuration/source changed; use a new output directory")
    write_json(path, config)
    for source in sources:
        destination = args.out / "source" / source.name
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(source.read_bytes())
    deadline = time.time()+60*args.minutes
    jobs = [(name, seed, args, deadline, digest) for seed in args.seeds for name in args.datasets]
    with ProcessPoolExecutor(args.workers) as pool:
        check_completed(pool.map(run_one, jobs))


if __name__ == "__main__":
    main()
