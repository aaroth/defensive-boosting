"""Matched mixed-stream comparison with the three classification boosters."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .adaptive_mechanisms import mixed_data
from .batched_classifiers import BatchedFiniteClassifierBoost
from .run_mechanisms import specifications, write_json
from .run_revision import metrics, specification_id


ROOT = Path(__file__).resolve().parent / "out" / "mechanisms"
FAMILIES = ("osboost", "bbm", "adaboost_ol")


def play(model, X, y, start, stop):
    scores = np.fromiter((model.step(X[t], int(y[t]))["score"]
                          for t in range(start, stop)), float, count=stop-start)
    if not np.isfinite(scores).all() or np.any(abs(scores) > 1):
        raise ValueError("invalid forecast")
    return scores


def run_job(out, original, rounds, seed, n, family, verify_cached=False):
    name = f"mixed_T{rounds}_seed{seed}"
    dest = out / name / f"{family}_{n}"
    result = dest / "result.json"
    X, y, truth, meta = mixed_data(rounds, seed)
    digest = sha256(X.tobytes()+y.tobytes()).hexdigest()
    manifest = json.loads((original / name / "manifest.json").read_text())
    if digest != manifest["data_sha256"] or meta != manifest["metadata"]:
        raise ValueError(f"{name}: stream differs from published comparison")
    specs = [s for s in specifications([n]) if s["family"] == family]
    if result.exists() and (dest / "trace.npz").exists():
        saved = json.loads(result.read_text())
        if saved["data_sha256"] != digest or specs != [v["spec"] for v in saved["validation"]]:
            raise ValueError(f"incompatible cached run: {result}")
        if verify_cached:
            model = BatchedFiniteClassifierBoost(saved["selected"], X.shape[1])
            with np.load(dest / "trace.npz", allow_pickle=False) as trace:
                np.testing.assert_array_equal(trace["y"], y)
                np.testing.assert_array_equal(trace["scores"], play(model, X, y, 0, rounds))
            return f"Verified {name} {family}-{n}"
        return str(result)
    if verify_cached:
        raise FileNotFoundError(f"No saved run to verify: {dest}")
    start, split = meta["initialization_end"], meta["validation_end"]
    best, chosen, candidates = None, None, []
    for spec in specs:
        model = BatchedFiniteClassifierBoost(spec, X.shape[1])
        prefix = play(model, X, y, 0, split)
        validation = metrics(prefix[start:], y[start:split], True)
        candidates.append(dict(spec=spec, metrics=validation))
        key = validation["mse"], specification_id(spec)
        if best is None or key < best:
            best, chosen = key, (spec, model, prefix)
    spec, model, prefix = chosen
    scores = np.concatenate((prefix, play(model, X, y, split, rounds)))
    phases = {p["regime"]: metrics(scores[p["start"]:p["end"]], y[p["start"]:p["end"]], True)
              for p in meta["phases"] if p["start"] >= split}
    dest.mkdir(parents=True, exist_ok=True)
    temp = dest / "trace.tmp.npz"
    np.savez_compressed(temp, scores=scores, y=y, truth=truth)
    temp.replace(dest / "trace.npz")
    write_json(result, dict(rounds=rounds, seed=seed, family=family, stages=n, data_sha256=digest,
                            test_start=split, validation=candidates, selected=spec, phases=phases,
                            evaluation=metrics(scores[split:], y[split:], True)))
    return f"{name} {family}-{n} complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"mixed_classifiers")
    parser.add_argument("--original", type=Path, default=ROOT/"mixed_v1")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-cached", action="store_true",
                        help="Replay each selected model and compare every score to its stored trace.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 15)))
    parser.add_argument("--rounds", type=int, nargs="+", default=[30000, 18000])
    parser.add_argument("--counts", type=int, nargs="+", default=[100, 20])
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_job, args.out, args.original, t, seed, n, family, args.verify_cached)
                   for n in args.counts for t in args.rounds
                   for seed in args.seeds for family in FAMILIES]
        for f in as_completed(futures):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
