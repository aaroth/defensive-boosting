"""Time all methods in the changing-stream timing table in one serial session."""

import json
import os
import platform
from hashlib import sha256
from pathlib import Path

import numpy as np

from .adaptive_mechanisms import mixed_data
from .batched_classifiers import BatchedFiniteClassifierBoost
from .benchmark_followup import replay
from .benchmark_turnover import selected_jobs
from .run_followup import build as build_direct
from .run_mechanisms import write_json
from .run_revision import metrics, specification_id
from .turnover_algorithms import build as build_ogb


def main():
    limits = {k: os.environ.get(k) for k in
              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    if set(limits.values()) != {"1"}:
        raise SystemExit("Set each numerical library thread limit to 1 for this benchmark.")
    root = Path("experiments/out/mechanisms/mixed_classifiers")
    rounds, seed, count, repeats = 30000, 10, 100, 3
    X, y, _, meta = mixed_data(rounds, seed)
    digest = sha256(X.tobytes() + y.tobytes()).hexdigest()
    rows = []
    for family in ("osboost", "bbm", "adaboost_ol"):
        folder = root / f"mixed_T{rounds}_seed{seed}" / f"{family}_{count}"
        record = json.loads((folder / "result.json").read_text())
        spec = record["selected"]
        choice = min(record["validation"], key=lambda v:
                     (v["metrics"]["mse"], specification_id(v["spec"])))
        assert spec == choice["spec"] and (spec["family"], spec["N"]) == (family, count)
        assert digest == record["data_sha256"] and record["test_start"] == meta["validation_end"]
        with np.load(folder / "trace.npz", allow_pickle=False) as data:
            expected = data["scores"].copy()
            np.testing.assert_array_equal(data["y"], y)
        split = record["test_start"]
        assert metrics(expected[split:], y[split:], True) == record["evaluation"]
        print(f"Timing {family}-{count}: {repeats} full-stream replays", flush=True)
        timed = replay(lambda: BatchedFiniteClassifierBoost(spec, X.shape[1]), X, y, expected, repeats)
        rows.append(dict(group=family, specification=spec, test_brier=record["evaluation"]["mse"],
                         source=str(folder / "result.json"), **timed))
        print(f"{family}: {timed['microseconds_per_round']:.1f} us/round", flush=True)
    # Use the same selected models and saved forecasts as the original timing
    # table. Only the published rows, not the extra fixed-rate control, are timed.
    baseline_jobs = selected_jobs(root.parent, include_references=False)
    comparisons = []
    for group, path, spec, is_ogb in baseline_jobs:
        factory = build_ogb if is_ogb else build_direct
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            expected = data["scores"].copy()
        print(f"Timing {group}: {repeats} full-stream replays", flush=True)
        timed = replay(lambda: factory(spec, X.shape[1], rounds), X, y, expected, repeats)
        comparisons.append(dict(group=group, specification=spec, source=str(path), **timed))
        print(f"{group}: {timed['microseconds_per_round']:.1f} us/round", flush=True)
    assert len(comparisons) == 9
    write_json(root / "timing.json", dict(rounds=rounds, seed=seed, repeats=repeats,
               data_sha256=digest, thread_limits=limits, python=platform.python_version(),
               numpy=np.__version__, machine=platform.machine(), results=rows,
               classification_implementation="batched finite Hedge", comparison_results=comparisons))


if __name__ == "__main__":
    main()
