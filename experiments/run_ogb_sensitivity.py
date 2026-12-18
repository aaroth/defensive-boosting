"""Evaluate all already-declared OGB rates; never select by test performance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .run_mechanisms import finite_data, run_model, write_json
from .run_revision import metrics


def run_one(job):
    directory, output = map(Path, job)
    manifest = json.loads((directory/"manifest.json").read_text())
    X, y, _, _, _ = finite_data(manifest["name"], manifest["rounds"], manifest["seed"])
    split, start = manifest["validation_end"], manifest["initialization_end"]
    rows = []
    for path in sorted((directory/"validation").glob("ogb_*.json")):
        row = json.loads(path.read_text())
        spec = row["specification"]
        destination = output/directory.name/(row["id"]+".json")
        if destination.exists():
            rows.append(json.loads(destination.read_text()))
            continue
        original = directory/"evaluation"/(row["id"]+".npz")
        if original.exists():
            with np.load(original) as data:
                scores = data["scores"].copy()
        else:
            scores, _, _, _ = run_model(spec, X, y, len(y), time.time()+600)
            original = destination.with_suffix(".npz")
            original.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(original, scores=scores, y=y)
        assert abs(metrics(scores[start:split], y[start:split], True)["mse"]-row["validation"]["mse"]) < 1e-12
        result = dict(stream=manifest["name"], seed=manifest["seed"], specification=spec,
                      validation=row["validation"], evaluation=metrics(scores[split:], y[split:], True),
                      default_rate=abs(spec["eta"]-math.log(spec["N"])/spec["N"]) < 1e-12,
                      trace=str(original), trace_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                      selection="none: evaluate every originally declared stage rate, report default separately")
        write_json(destination, result)
        rows.append(result)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = Path("experiments/out/mechanisms")
    output = root/"ogb_rates"
    names = ["run_ogb_sensitivity.py", "run_mechanisms.py", "mechanism_algorithms.py",
             "algorithms.py", "weak_learners.py", "revision_baselines.py", "streams.py", "run_revision.py"]
    sources = [Path(__file__).with_name(n) for n in names]
    manifest = dict(source_order=names, code_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest(),
                    note="Post-exploration diagnostic: all stage sizes, not test-selected best rates.")
    path = output/"manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("source changed")
    write_json(path, manifest)
    for source in sources:
        dest = output/"source"/source.name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(source.read_bytes())
    jobs = [(str(d), str(output)) for suite in ["finite_v2", "finite_counts"]
            for d in sorted((root/suite).glob("*_seed*"))]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for batch in pool.map(run_one, jobs):
            rows += batch
            print(f"Audited/evaluated {len(rows)} rate configurations", flush=True)
    for row in rows:
        path = Path(row["trace"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["trace_sha256"]
        with np.load(path) as data:
            scores, y = data["scores"], data["y"]
        for key, value in metrics(scores[len(y)//5:], y[len(y)//5:], True).items():
            np.testing.assert_allclose(value, row["evaluation"][key], atol=1e-12)
    write_json(root/"report"/"ogb_rates.json", rows)
    print("All rate configurations completed and audited.")


if __name__ == "__main__":
    main()
