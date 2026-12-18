"""Resumable mixed-regime and matched-tree ensemble follow-ups."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np

from .adaptive_mechanisms import (DyadicSquaredRegressor, RestartedDirect,
                                 mixed_data, interval_diagnostic)
from .algorithms import (DefensiveBooster, StronglyAdaptiveDefensiveBooster,
                         OnlineGradientBoosting, OnlineSmoothBoost)
from .matched_trees import drift_data
from .mechanism_algorithms import state_bytes
from .revision_baselines import LogisticAdaGrad, AdaptiveSquaredRegressor
from .run_mechanisms import BudgetStop, check_completed, write_json
from .run_revision import metrics, specification_id
from .tree_oracles import TreeOracle
from .weak_learners import FiniteSecondOrderLinearOracle, DyadicFiniteSecondOrderLinearOracle


def specifications(suite):
    if suite == "trees":
        return ([dict(family="ogb_"+signal, N=20, eta=eta) for signal in ["hard", "soft"]
                 for eta in [math.log(20)/20, 4*math.log(20)/20, 1.]]
                + [dict(family="osboost", N=20, gamma=g) for g in [.025, .1, .2]])
    result = [dict(family=f) for f in ["defensive", "adaptive_defensive"]]
    for family, parameters in [("logistic", [.03, .1, .3, 1., 3.]),
                                ("squared", [1., 3., 10., 30.])]:
        result += [dict(family=family, parameter=p) for p in parameters]
        result += [dict(family="restart_"+family, parameter=p, period=period)
                   for p in parameters for period in [1000, 3000, 8000]]
    result += [dict(family="dyadic_squared", parameter=p) for p in [1., 3., 10., 30.]]
    result += [dict(family="dyadic_logistic", parameter=p) for p in [.03, .1, .3, 1., 3.]]
    return result


def build(spec, dimension, horizon):
    family = spec["family"]
    if family == "defensive":
        return DefensiveBooster(lambda: FiniteSecondOrderLinearOracle(dimension))
    if family == "adaptive_defensive":
        return StronglyAdaptiveDefensiveBooster(DyadicFiniteSecondOrderLinearOracle(dimension, horizon), horizon)
    if family == "logistic":
        return LogisticAdaGrad(dimension, spec["parameter"])
    if family == "squared":
        return AdaptiveSquaredRegressor(dimension, spec["parameter"])
    if family == "dyadic_squared":
        return DyadicSquaredRegressor(dimension, horizon, spec["parameter"])
    if family == "dyadic_logistic":
        from .dyadic_logistic import DyadicLogisticRegressor
        return DyadicLogisticRegressor(dimension, horizon, spec["parameter"])
    if family.startswith("restart_"):
        return RestartedDirect(dimension, family.removeprefix("restart_"), spec["parameter"], spec["period"])
    if family.startswith("ogb_"):
        return OnlineGradientBoosting(lambda: TreeOracle(depth=4, grace=50, output=family.removeprefix("ogb_")),
                                      spec["N"], spec["eta"])
    if family == "osboost":
        return OnlineSmoothBoost(lambda: TreeOracle(depth=4, grace=50), spec["N"], spec["gamma"])
    raise ValueError(family)


def data_for(suite, name, rounds, seed):
    if suite == "mixed":
        X, y, truth, metadata = mixed_data(rounds, seed)
        return X, y, truth, metadata, metadata["initialization_end"], [metadata["validation_end"]]
    X, y, metadata = drift_data(name, rounds, seed)
    return X, y, (y+1)/2, metadata, rounds//10, [rounds//5, rounds//2]


def predict(spec, X, y, stop, deadline, memory=False):
    dimension = X.shape[1] if isinstance(X, np.ndarray) else 0
    model = build(spec, dimension, len(y))
    scores, h = np.empty(stop), np.full(stop, np.nan)
    samples = []
    begin = time.perf_counter()
    for t in range(stop):
        if t % 100 == 0 and time.time() >= deadline:
            raise BudgetStop
        result = model.step(X[t], int(y[t]))
        scores[t] = result["score"]
        h[t] = result.get("extra", {}).get("h_hat", np.nan)
        if memory and ((t+1) % 2000 == 0 or t == stop-1):
            samples.append([t+1, state_bytes(model)])
    if not np.isfinite(scores).all() or np.max(abs(scores)) > 1+1e-12:
        raise AssertionError("invalid forecast")
    return scores, h, time.perf_counter()-begin, samples


def data_hash(X, y):
    contexts = X.tobytes() if isinstance(X, np.ndarray) else json.dumps(X, sort_keys=True).encode()
    return hashlib.sha256(contexts+y.tobytes()).hexdigest()


def run_one(job):
    name, seed, rounds, args, deadline, digest = job
    if time.time() >= deadline:
        return "not started: budget exhausted"
    X, y, truth, metadata, start, splits = data_for(args.suite, name, rounds, seed)
    specs = [spec for spec in specifications(args.suite)
             if not args.families or spec["family"] in args.families]
    if not specs:
        raise ValueError("no matching families")
    output = args.out/f"{name}_T{rounds}_seed{seed}"
    write_json(output/"manifest.json", dict(suite=args.suite, name=name, seed=seed, rounds=rounds,
               metadata=metadata, initialization_end=start, validation_ends=splits,
               specs=specs, data_sha256=data_hash(X, y), code_sha256=digest))
    selected = {split: {} for split in splits}
    try:
        for spec in specs:
            identifier = specification_id(spec)
            path = output/"validation"/(identifier+".json")
            if path.exists():
                row = json.loads(path.read_text())
            else:
                scores, _, seconds, _ = predict(spec, X, y, max(splits), deadline)
                row = dict(id=identifier, specification=spec, validation_seconds=seconds,
                      validation={str(s): metrics(scores[start:s], y[start:s], True) for s in splits})
                write_json(path, row)
            for split in splits:
                key = row["validation"][str(split)]["mse"], identifier
                family = spec["family"]
                if family not in selected[split] or key < selected[split][family][0]:
                    selected[split][family] = key, row
        choices = {str(split): [selected[split][k][1] for k in sorted(selected[split])] for split in splits}
        write_json(output/"selection.json", choices)
        union = {r["id"]: r for rows in choices.values() for r in rows}
        for identifier, choice in union.items():
            path = output/"evaluation"/(identifier+".json")
            trace = path.with_suffix(".npz")
            if path.exists() and trace.exists():
                continue
            scores, h, seconds, memory = predict(choice["specification"], X, y, len(y), deadline, memory=True)
            for split in splits:
                if abs(metrics(scores[start:split], y[start:split], True)["mse"]-choice["validation"][str(split)]["mse"]) > 1e-12:
                    raise AssertionError("prefix replay changed")
            row = dict(**choice, stream=name, seed=seed, rounds=rounds, seconds=seconds,
                       evaluation={str(s): metrics(scores[s:], y[s:], True) for s in splits},
                       state_bytes_samples=memory)
            if args.suite == "mixed":
                row["phases"] = [{**phase, **interval_diagnostic(X, y, scores, truth, phase["start"], phase["end"])}
                                 for phase in metadata["phases"]]
                row["windows"] = [interval_diagnostic(X, y, scores, truth, hi-1000, hi)
                                  for hi in range(1000, len(y)+1, 200)]
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = trace.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, scores=scores, h_hat=h, y=y, truth=truth)
            temporary.replace(trace)
            write_json(path, row)
            print(f"{name}/{rounds}/{seed} {choice['specification']['family']} "
                  f"{row['evaluation'][str(splits[-1])]['mse']:.6f}", flush=True)
        return f"complete {name}/{rounds}/{seed}"
    except BudgetStop:
        return f"paused {name}/{rounds}/{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["mixed", "trees"], required=True)
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13, 14])
    parser.add_argument("--rounds", type=int, nargs="+")
    parser.add_argument("--minutes", type=float, default=60.)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.rounds = args.rounds or ([18000, 30000] if args.suite == "mixed" else [16000])
    if min(args.rounds) < 100 or args.workers < 1 or args.minutes <= 0:
        parser.error("invalid run parameters")
    names = ["run_followup.py", "adaptive_mechanisms.py", "algorithms.py", "weak_learners.py",
             "matched_trees.py", "mechanism_algorithms.py", "revision_baselines.py", "run_mechanisms.py",
             "run_revision.py", "tree_oracles.py", "streams.py", "dyadic_logistic.py"]
    sources = [Path(__file__).with_name(n) for n in names]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    config = {k: v for k, v in vars(args).items() if k not in {"minutes", "workers"}}
    config.update(out=str(args.out), code_sha256=digest, source_order=names)
    path = args.out/"run_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("configuration/source changed; use a new output directory")
    write_json(path, config)
    for source in sources:
        destination = args.out/"source"/source.name
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(source.read_bytes())
    write_json(args.out/"environment.json", dict(python=platform.python_version(), platform=platform.platform(),
               packages={p: importlib.metadata.version(p) for p in ["numpy", "scipy", "river"]},
               thread_limits={k: os.environ.get(k) for k in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}))
    deadline = time.time()+60*args.minutes
    names = ["mixed"] if args.suite == "mixed" else ["sign", "coordinates", "stationary"]
    jobs = [(name, seed, rounds, args, deadline, digest) for seed in args.seeds for rounds in args.rounds for name in names]
    with ProcessPoolExecutor(args.workers) as pool:
        check_completed(pool.map(run_one, jobs))


if __name__ == "__main__":
    main()
