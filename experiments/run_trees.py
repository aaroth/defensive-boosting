"""Exploratory weighted-tree experiments, with prefix-only model selection."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np

from .algorithms import (AdaBoostOL, DefensiveBooster, OnlineBBM,
                         OnlineGradientBoosting, OnlineSmoothBoost)
from .revision_baselines import LogisticAdaGrad, AdaptiveSquaredRegressor
from .run_revision import write_json, metrics, reliability_bins, specification_id
from .tree_oracles import TreeOracle, DirectTree, tree_statistics
from .tree_streams import load_tree_data


def group(spec):
    return spec["family"] + (f"_N={spec['N']}" if "N" in spec else "")


def specifications(args):
    result = []
    tree_options = [dict(depth=d, grace=g, kind=args.kind)
                    for d in args.depths for g in args.graces]
    for family in args.families:
        if family == "logistic":
            result += [dict(family=family, learning_rate=rate, l2=penalty)
                       for rate in [.03, .1, .3, 1., 3., 10.]
                       for penalty in [0., .001]]
            continue
        if family == "squared_ogd":
            result += [dict(family=family, radius=r) for r in [1., 3., 10., 30., 100.]]
            continue
        for tree_parameters in tree_options:
            base = dict(family=family, **tree_parameters)
            if family in {"defensive_hard", "defensive_soft", "tree"}:
                result.append(base)
            elif family == "defensive_adaptive":
                result += [{**base, "gain_rate": rate} for rate in [.25, 1., 4.]]
            elif family == "calibrated_tree":
                result += [{**base, "calibration_rate": rate} for rate in [.1, 1., 3.]]
            elif family in {"ogb_hard", "ogb_soft", "ogb_adaptive"}:
                for count in args.counts:
                    rates = sorted({min(1., math.log(count) / count),
                                    min(1., 4 * math.log(count) / count), 1.}) if count > 1 else [1.]
                    result += [{**base, "N": count, "eta": rate, **extra}
                               for rate in rates for extra in (
                                   [{"gain_rate": r} for r in [.25, 1., 4.]]
                                   if family == "ogb_adaptive" else [{}])]
            elif family in {"osboost", "bbm"}:
                result += [{**base, "N": n, "gamma": gamma}
                           for n in args.counts for gamma in [.025, .1, .2]]
            elif family == "adaboost_ol":
                result += [{**base, "N": n} for n in args.counts]
            else:
                raise ValueError(f"unknown family {family}")
    return result


def build(spec, dimension, seed):
    family = spec["family"]
    if family == "logistic":
        return LogisticAdaGrad(dimension, spec["learning_rate"], spec["l2"])
    if family == "squared_ogd":
        return AdaptiveSquaredRegressor(dimension, spec["radius"])
    params = {key: spec[key] for key in ("depth", "grace", "kind")}
    mode = "adaptive" if family.endswith("adaptive") else "soft" if family.endswith("soft") else "hard"
    factory = lambda: TreeOracle(**params, output=mode, gain_rate=spec.get("gain_rate", 1.), seed=seed)
    if family.startswith("defensive_"):
        return DefensiveBooster(factory)
    if family == "tree":
        return DirectTree(factory())
    if family == "calibrated_tree":
        return DirectTree(factory(), spec["calibration_rate"])
    if family.startswith("ogb_"):
        return OnlineGradientBoosting(factory, spec["N"], spec["eta"])
    if family == "osboost":
        return OnlineSmoothBoost(factory, spec["N"], spec["gamma"])
    if family == "bbm":
        return OnlineBBM(factory, spec["N"], spec["gamma"])
    if family == "adaboost_ol":
        return AdaBoostOL(factory, spec["N"])
    raise ValueError(family)


def predict(spec, data, stop, timing_start):
    algorithm = build(spec, data.linear_X.shape[1], data.metadata["seed"])
    X = data.linear_X if spec["family"] in {"logistic", "squared_ogd"} else data.X
    scores = np.empty(stop)
    started = time.perf_counter()
    timer = started
    for t in range(stop):
        if t == timing_start:
            timer = time.perf_counter()
        scores[t] = algorithm.step(X[t], int(data.y[t]))["score"]
    ended = time.perf_counter()
    if not np.all(np.isfinite(scores)) or np.max(np.abs(scores)) > 1 + 1e-12:
        raise AssertionError("invalid forecasts")
    return scores, ended - started, ended - timer, tree_statistics(algorithm)


def run_one(name, seed, args, digest):
    data = load_tree_data(name, seed=seed, rounds=args.rounds, max_rows=args.max_rows,
                          validation_fraction=args.validation_fraction)
    output = args.out / f"{name}_seed{seed}"
    output.mkdir(parents=True, exist_ok=True)
    specs = specifications(args)
    manifest = dict(name=name, seed=seed, rounds=len(data.y),
                    initialization_end=data.initialization_end, validation_end=data.validation_end,
                    specifications=specs, metadata=data.metadata, code_sha256=digest,
                    selection="minimum prefix Brier by family and ensemble count",
                    oracle_guarantee="heuristic; no worst-case regret guarantee over short trees")
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"manifest mismatch in {output}")
    write_json(path, manifest)
    selected = {}
    for i, spec in enumerate(specs):
        identifier = specification_id(spec)
        path = output / "validation" / f"{identifier}.json"
        if path.exists():
            row = json.loads(path.read_text())
        else:
            scores, elapsed, _, state = predict(spec, data, data.validation_end, data.initialization_end)
            row = dict(id=identifier, specification=spec,
                       validation=metrics(scores[data.initialization_end:],
                                          data.y[data.initialization_end:data.validation_end], True),
                       search_seconds=elapsed, tree_statistics=state)
            write_json(path, row)
        key = (row["validation"]["mse"], identifier)
        if group(spec) not in selected or key < selected[group(spec)][0]:
            selected[group(spec)] = key, row
        if (i + 1) % 10 == 0 or i == len(specs) - 1:
            print(f"{name}/{seed} validation {i+1}/{len(specs)}", flush=True)
    choices = [selected[key][1] for key in sorted(selected)]
    write_json(output / "selection.json", choices)
    for row in choices:
        spec, identifier = row["specification"], row["id"]
        path = output / "evaluation" / f"{identifier}.json"
        trace = path.with_suffix(".npz")
        if path.exists() and trace.exists():
            continue
        scores, elapsed, seconds, state = predict(spec, data, len(data.y), data.validation_end)
        replay = metrics(scores[data.initialization_end:data.validation_end],
                         data.y[data.initialization_end:data.validation_end], True)
        if abs(replay["mse"] - row["validation"]["mse"]) > 1e-12:
            raise AssertionError("validation replay changed")
        start = data.validation_end
        evaluation = metrics(scores[start:], data.y[start:], True)
        if data.truth is not None:
            evaluation["probability_mse"] = float(np.mean(((scores[start:]+1)/2-data.truth[start:])**2))
            evaluation["bayes_brier_expectation"] = float(np.mean(data.truth[start:]*(1-data.truth[start:])))
        blocks = [dict(start=int(indices[0]), end=int(indices[-1])+1,
                       **metrics(scores[indices], data.y[indices], True))
                  for indices in np.array_split(np.arange(start, len(data.y)), 10)]
        times = [seconds]
        for _ in range(args.timing_repeats - 1):
            repeated, _, duration, _ = predict(spec, data, len(data.y), start)
            np.testing.assert_array_equal(scores, repeated)
            times.append(duration)
        result = dict(**{k: v for k, v in row.items() if k != "tree_statistics"},
                      stream=name, seed=seed, selection_group=group(spec),
                      evaluation=evaluation, elapsed_seconds=elapsed,
                      evaluation_timing_seconds=times,
                      evaluation_microseconds_per_round=1e6*float(np.median(times))/(len(data.y)-start),
                      timing_note="predict/update and score logging; parallel search timings are exploratory",
                      tree_statistics=state, chronological_blocks=blocks,
                      reliability=reliability_bins(scores[start:], data.y[start:]))
        path.parent.mkdir(parents=True, exist_ok=True)
        trace_data = dict(scores=scores, y=data.y, initialization_end=data.initialization_end,
                          validation_end=data.validation_end)
        if data.truth is not None:
            trace_data["truth"] = data.truth
        np.savez_compressed(trace, **trace_data)
        write_json(path, result)
        print(f"{name}/{seed} TEST {group(spec)} MSE={evaluation['mse']:.6f} "
              f"error={evaluation['classification_error']:.4f} nodes={state['nodes']}", flush=True)
    return str(output)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["electricity", "bank", "occupancy"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--rounds", type=int, default=15000)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--graces", type=int, nargs="+", default=[50, 200])
    parser.add_argument("--kind", choices=["ht", "efdt", "hat"], default="ht")
    parser.add_argument("--counts", type=int, nargs="+", default=[5, 20])
    parser.add_argument("--families", nargs="+", default=["defensive_hard", "defensive_soft",
                        "tree", "calibrated_tree", "logistic", "squared_ogd", "ogb_hard",
                        "ogb_soft", "osboost", "bbm", "adaboost_ol"])
    parser.add_argument("--validation-fraction", type=float, default=.2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timing-repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not .1 < args.validation_fraction < 1 or min(args.depths + args.graces + args.counts) < 1:
        parser.error("invalid split or positive integer parameter")
    if args.workers < 1 or args.timing_repeats < 1 or args.rounds < 100:
        parser.error("invalid worker/repetition count or stream length")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), *[Path(__file__).with_name(name) for name in (
        "tree_oracles.py", "tree_streams.py", "algorithms.py", "weak_learners.py",
        "revision_baselines.py", "revision_stumps.py", "run_revision.py", "real_streams.py")]]
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()
    configuration = {**vars(args), "out": str(args.out), "code_sha256": digest}
    path = args.out / "run_config.json"
    if path.exists() and json.loads(path.read_text()) != configuration:
        raise ValueError("configuration changed; use a new output directory")
    write_json(path, configuration)
    snapshot = args.out / "source"
    snapshot.mkdir(exist_ok=True)
    for source in sources:
        (snapshot / source.name).write_bytes(source.read_bytes())
    write_json(args.out / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in (
            "river", "numpy", "scipy", "pandas", "matplotlib", "requests")},
        "thread_limits": {key: os.environ.get(key) for key in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}})
    jobs = [(name, seed) for name in args.datasets
            for seed in ([0] if name in {"electricity", "bank", "occupancy", "airlines"}
                         or name.startswith("insects_") else args.seeds)]
    if args.workers == 1:
        for name, seed in jobs:
            run_one(name, seed, args, digest)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_one, name, seed, args, digest) for name, seed in jobs]
            for future in as_completed(futures):
                print("Completed " + future.result(), flush=True)
    print(f"Finished: {args.out}", flush=True)


if __name__ == "__main__":
    main()
