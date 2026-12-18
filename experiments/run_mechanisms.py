"""Resumable finite-oracle diagnostics.

Each validation fit and selected trajectory is saved independently. --minutes
sets a wall-clock budget, checked every 100 rounds. An interrupted configuration
is rerun; completed configurations are preserved and verified on resume.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np

from .algorithms import (DefensiveBooster, OnlineSquaredLossRegressor,
                         OnlineSmoothBoost, OnlineBBM, AdaBoostOL)
from .mechanism_algorithms import MultiaccuracyOnly, BatchedFiniteOGB, state_bytes
from .revision_baselines import LogisticAdaGrad, AdaptiveSquaredRegressor
from .run_revision import metrics, specification_id
from .streams import binary_aggregation
from .weak_learners import FiniteSecondOrderLinearOracle, FiniteHedgeClassifier


class BudgetStop(Exception):
    pass


def check_completed(results):
    """Do not run the next stage on incomplete predictions after a pause."""
    incomplete = False
    for result in results:
        print(result, flush=True)
        if not result.startswith("complete "):
            incomplete = True
    if incomplete:
        raise SystemExit("Time budget exhausted. Rerun with the same output directory to resume.")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def finite_data(name, rounds, seed):
    rng = np.random.default_rng(seed)
    if name == "binary_aggregation":
        original = binary_aggregation(rounds, seed=seed)
        # Remove exactly opposite duplicate columns before symmetric closure.
        columns = []
        signatures = set()
        for col in original.X.T:
            canonical = np.asarray(col * col[0], dtype=np.int8).tobytes()
            if canonical not in signatures:
                columns.append(col)
                signatures.add(canonical)
        X = np.column_stack([np.ones(rounds), *columns])
        return X, original.y, (original.y+1)/2, X[:, 1:], {
            "edge": .16, "base_dimension": X.shape[1],
            "dictionary": "original opposite pairs deduplicated, plus constant",
            "unclipped_span_floor": None}
    raw = rng.uniform(-1, 1, (rounds, 12))
    planted = np.where(abs(raw[:, :3]) < .5, 1., -1.)
    bands = [(-.5, .5), (-.75, .25), (-.25, .75), (-.25, .25), (-.75, .75)]
    X = np.column_stack([np.ones(rounds)] + [
        np.where((raw[:, j] > lo) & (raw[:, j] < hi), 1., -1.)
        for j in range(12) for lo, hi in bands])
    hiding = np.random.default_rng(seed + 100000)
    X = X[:, hiding.permutation(X.shape[1])] * hiding.choice([-1., 1.], X.shape[1])
    if name == "majority":
        truth = (planted.sum(axis=1) > 0).astype(float)
    elif name == "probabilities":
        truth = .5 + .1*planted.sum(axis=1)
    elif name == "coins":
        truth = np.full(rounds, .5)
    else:
        raise ValueError(name)
    y = np.where(rng.random(rounds) < truth, 1, -1)
    return X, y, truth, planted, {
        "edge": 1/3 if name == "majority" else None,
        "base_dimension": X.shape[1], "bands": bands,
        "unclipped_span_floor": 1/16 if name == "majority" else None,
        "floor_scope": "population, additive single-coordinate span, without clipping/link"}


def specifications(counts):
    specs = [dict(family=f) for f in ["defensive", "multiaccuracy_only", "single_oracle"]]
    specs += [dict(family="logistic", rate=r) for r in [.03, .1, .3, 1., 3.]]
    specs += [dict(family="squared", radius=r) for r in [1., 3., 10., 30.]]
    for n in counts:
        specs += [dict(family="ogb", N=n, eta=r) for r in sorted({
            1. if n == 1 else math.log(n)/n, min(1., 4*math.log(n)/n), 1.})]
        for family in ["osboost", "bbm"]:
            specs += [dict(family=family, N=n, gamma=g) for g in [.025, .1, .2]]
        specs.append(dict(family="adaboost_ol", N=n))
    return specs


def group(spec):
    return spec["family"] + (f"_N={spec['N']}" if "N" in spec else "")


def build(spec, dim):
    family = spec["family"]
    oracle = lambda: FiniteSecondOrderLinearOracle(dim)
    classifier = lambda: FiniteHedgeClassifier(dim, symmetric=True)
    if family == "defensive":
        return DefensiveBooster(oracle)
    if family == "multiaccuracy_only":
        return MultiaccuracyOnly(dim)
    if family == "single_oracle":
        return OnlineSquaredLossRegressor(oracle)
    if family == "logistic":
        return LogisticAdaGrad(dim, spec["rate"])
    if family == "squared":
        return AdaptiveSquaredRegressor(dim, spec["radius"])
    if family == "ogb":
        return BatchedFiniteOGB(dim, spec["N"], spec["eta"])
    if family == "osboost":
        return OnlineSmoothBoost(classifier, spec["N"], spec["gamma"])
    if family == "bbm":
        return OnlineBBM(classifier, spec["N"], spec["gamma"])
    if family == "adaboost_ol":
        return AdaBoostOL(classifier, spec["N"])
    raise ValueError(family)


def run_model(spec, X, y, stop, deadline, memory=False):
    model = build(spec, X.shape[1])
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
    duration = time.perf_counter() - begin
    if not np.isfinite(scores).all() or np.max(abs(scores)) > 1+1e-12:
        raise AssertionError("invalid forecast")
    return scores, h, duration, samples


def diagnostics(X, y, scores, h, planted, start=0):
    r = y - scores
    w = abs(r)/2
    indices = np.unique(np.r_[np.arange(199, len(y), 200), len(y)-1])
    corr = np.cumsum(X * r[:, None], axis=0)
    ma = np.max(abs(corr), axis=1)
    self_corr = np.cumsum(scores*r)
    W, S = np.cumsum(w), np.cumsum(r*r)
    data = dict(t=(indices+1).tolist(), multiaccuracy=(ma[indices]/(indices+1)).tolist(),
                self_orthogonality=(abs(self_corr[indices])/(indices+1)).tolist(),
                density=(W[indices]/(indices+1)).tolist(),
                edge=[float(ma[i]/(2*W[i])) if W[i] else None for i in indices],
                S=S[indices].tolist())
    if np.isfinite(h).all():
        gain = np.cumsum(h*r)
        subclass = np.max(abs(np.cumsum(planted*r[:, None], axis=0)), axis=1)
        regret = subclass-gain
        data.update(oracle_regret=regret[indices].tolist(),
                    oracle_regret_over_sqrt=(regret[indices]/(1+np.sqrt(S[indices]))).tolist(),
                    full_class_oracle_regret=(ma[indices]-gain[indices]).tolist(),
                    oracle_gain=gain[indices].tolist(),
                    scalar_gain_envelope=(4*np.sqrt(S[indices])+8).tolist(),
                    margin_regret_lower_bound=(2*W[indices]/3-4*np.sqrt(S[indices])-8).tolist())
    chunks = []
    for lo in range(start, len(y), 2000):
        hi = min(lo+2000, len(y))
        correlation = float(np.max(abs(X[lo:hi].T @ r[lo:hi])))
        density = float(w[lo:hi].mean())
        chunks.append(dict(start=lo, end=hi, density=density,
                           edge=correlation/(2*w[lo:hi].sum()) if density else None,
                           multiaccuracy=correlation/(hi-lo),
                           self_orthogonality=float(abs(scores[lo:hi]@r[lo:hi])/(hi-lo)),
                           **metrics(scores[lo:hi], y[lo:hi], True)))
    data["windows"] = chunks
    return data


def run_one(job):
    name, seed, args, deadline, digest = job
    output = args.out / f"{name}_seed{seed}"
    X, y, truth, planted, metadata = finite_data(name, args.rounds, seed)
    start, split = len(y)//10, len(y)//5
    specs = specifications(args.counts)
    manifest = dict(name=name, seed=seed, metadata=metadata, rounds=len(y),
                    initialization_end=start, validation_end=split,
                    specs=specs, code_sha256=digest,
                    data_sha256=hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest())
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("changed manifest; choose a new output directory")
    write_json(path, manifest)
    selected = {}
    try:
        for spec in specs:
            identifier = specification_id(spec)
            path = output / "validation" / (identifier + ".json")
            if path.exists():
                row = json.loads(path.read_text())
            else:
                scores, _, seconds, _ = run_model(spec, X, y, split, deadline)
                row = dict(id=identifier, specification=spec, seconds=seconds,
                           validation=metrics(scores[start:], y[start:split], True))
                write_json(path, row)
                print(f"{name}/{seed} VALID {group(spec)} {row['validation']['mse']:.6f}", flush=True)
            key = row["validation"]["mse"], identifier
            if group(spec) not in selected or key < selected[group(spec)][0]:
                selected[group(spec)] = key, row
        choices = [selected[k][1] for k in sorted(selected)]
        write_json(output / "selection.json", choices)
        for choice in choices:
            spec, identifier = choice["specification"], choice["id"]
            path = output / "evaluation" / (identifier + ".json")
            trace = path.with_suffix(".npz")
            if path.exists() and trace.exists():
                continue
            scores, h, duration, memory = run_model(spec, X, y, len(y), deadline, memory=True)
            replay = metrics(scores[start:split], y[start:split], True)
            if abs(replay["mse"]-choice["validation"]["mse"]) > 1e-12:
                raise AssertionError("validation replay disagrees")
            diagnostic = diagnostics(X, y, scores, h, planted, split)
            if spec["family"] == "defensive":
                if np.max(np.asarray(diagnostic["oracle_gain"])-np.asarray(diagnostic["scalar_gain_envelope"])) > 1e-7:
                    raise AssertionError("scalar gain inequality failed")
                if name == "majority" and np.min(np.asarray(diagnostic["oracle_regret"])-np.asarray(diagnostic["margin_regret_lower_bound"])) < -1e-7:
                    raise AssertionError("margin regret inequality failed")
            result = dict(**{k: v for k, v in choice.items() if k != "seconds"},
                          validation_seconds=choice["seconds"], group=group(spec), stream=name, seed=seed,
                          evaluation=metrics(scores[split:], y[split:], True),
                          full_history=metrics(scores, y, True),
                          probability_mse=float(np.mean(((scores[split:]+1)/2-truth[split:])**2)),
                          bayes_expected_brier=float(np.mean(truth[split:]*(1-truth[split:]))),
                          seconds=duration, state_bytes_samples=memory, diagnostics=diagnostic)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = trace.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, scores=scores, h_hat=h, y=y, truth=truth,
                                validation_end=split, initialization_end=start)
            temporary.replace(trace)
            write_json(path, result)
            print(f"{name}/{seed} TEST {group(spec)} {result['evaluation']['mse']:.6f}", flush=True)
        return f"complete {name}/{seed}"
    except BudgetStop:
        return f"paused {name}/{seed}; completed configurations preserved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["majority", "probabilities", "coins", "binary_aggregation"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    parser.add_argument("--rounds", type=int, default=20000)
    parser.add_argument("--counts", nargs="+", type=int, default=[20])
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 100 or args.workers < 1 or args.minutes <= 0 or min(args.counts) < 1:
        parser.error("invalid budget or count")
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).with_name(n) for n in ["run_mechanisms.py", "mechanism_algorithms.py",
               "algorithms.py", "weak_learners.py", "revision_baselines.py", "streams.py", "run_revision.py"]]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    config = {k: v for k, v in vars(args).items() if k not in {"minutes", "workers"}}
    config.update(out=str(args.out), code_sha256=digest)
    path = args.out / "run_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("configuration or source changed; use a new output directory")
    write_json(path, config)
    source_dir = args.out / "source"
    source_dir.mkdir(exist_ok=True)
    for path in sources:
        (source_dir/path.name).write_bytes(path.read_bytes())
    write_json(args.out / "environment.json", dict(python=platform.python_version(), numpy=np.__version__,
               platform=platform.platform(), thread_limits={k: os.environ.get(k) for k in [
                   "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}))
    deadline = time.time()+60*args.minutes
    jobs = [(name, seed, args, deadline, digest) for seed in args.seeds for name in args.datasets]
    if args.workers == 1:
        check_completed(map(run_one, jobs))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            check_completed(pool.map(run_one, jobs))


if __name__ == "__main__":
    main()
