"""Chronologically validated, resumable experiments addressing the ICLR reviews.

Example: python3 -m experiments.run_revision --datasets electricity occupancy
         --families defensive unboosted ridge vaw logistic squared_ogd ogb
         --out experiments/out/revision/linear
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .algorithms import (
    AdaBoostOL, DefensiveBooster, OnlineBBM, OnlineGradientBoosting,
    OnlineSmoothBoost, OnlineSquaredLossRegressor,
)
from .real_streams import real_streams
from .regression_streams import regression_streams
from .revision_baselines import (
    AdaptiveSquaredRegressor, BatchedLinearOGB, LogisticAdaGrad, RecursiveRidge,
    ScaledFiniteOracle,
)
from .revision_stumps import StumpDictionary, raw_sensor_stream
from .run import environment_metadata
from .weak_learners import (
    FiniteHedgeClassifier, FiniteSecondOrderLinearOracle, LinearPerceptronClassifier,
    LinearSecondOrderOracle, ScalarAdaptiveOGD,
)


@dataclass
class RevisionData:
    name: str
    X: np.ndarray
    y: np.ndarray
    binary: bool
    weak_type: str
    initialization_end: int
    validation_end: int
    metadata: dict


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def specification_id(specification: dict) -> str:
    serialized = json.dumps(specification, sort_keys=True)
    return specification["family"] + "_" + hashlib.sha256(serialized.encode()).hexdigest()[:12]


def selection_group(specification: dict) -> str:
    family = specification["family"]
    return f"{family}_N={specification['N']}" if "N" in specification else family


def select_candidates(rows: list[dict]) -> list[dict]:
    """Selection reads validation MSE only, never evaluation metrics."""
    selected = {}
    for row in rows:
        group = selection_group(row["specification"])
        key = (row["validation"]["mse"], row["id"])
        if group not in selected or key < selected[group][0]:
            selected[group] = (key, row)
    return [selected[key][1] for key in sorted(selected)]


def candidate_specifications(families: list[str], counts: list[int], binary: bool,
                             compact: bool = False, extended_controls: bool = False,
                             oracle_rates: tuple[float, ...] = (1.0,)) -> list[dict]:
    specifications = []
    for family in families:
        if family in {"defensive", "unboosted"}:
            specifications.append({"family": family})
        elif family in {"ridge", "vaw"}:
            values = [0.1, 1.0] if compact else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
            specifications.extend({"family": family, "regularization": v} for v in values)
        elif family == "logistic" and binary:
            rates = [0.1, 1.0] if compact else [0.03, 0.1, 0.3, 1.0, 3.0]
            if extended_controls and not compact:
                rates += [10.0, 30.0]
            penalties = [0.0] if compact else [0.0, 1e-4, 1e-2]
            specifications.extend({"family": family, "learning_rate": rate, "l2": l2}
                                  for rate in rates for l2 in penalties)
        elif family == "squared_ogd":
            values = [1.0, 10.0] if compact else [1.0, 3.0, 10.0, 30.0]
            if extended_controls and not compact:
                values += [100.0, 300.0]
            specifications.extend({"family": family, "radius": v} for v in values)
        elif family == "ogb":
            for count in counts:
                base = 1.0 if count == 1 else math.log(count) / count
                multipliers = [1.0, 4.0] if compact else [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
                rates = {min(1.0, max(1.0 / count, base * m)) for m in multipliers}
                rates.add(1.0)
                specifications.extend({"family": family, "N": count, "eta": eta}
                                      for eta in sorted(rates))
        elif family in {"bbm", "osboost"} and binary:
            for count in counts:
                for gamma in ([0.1] if compact else [0.025, 0.1, 0.2]):
                    specifications.append({"family": family, "N": count, "gamma": gamma})
        elif family == "adaboost_ol" and binary:
            specifications.extend({"family": family, "N": n} for n in counts)
        elif family not in {"logistic", "bbm", "osboost", "adaboost_ol"}:
            raise ValueError(f"unknown family {family}")
    if oracle_rates == (1.0,):
        return specifications
    return [{**spec, "oracle_rate": rate} if spec["family"] in {
        "defensive", "unboosted", "ogb"} else spec
        for spec in specifications
        for rate in (oracle_rates if spec["family"] in {"defensive", "unboosted", "ogb"} else (1.0,))]


def build_algorithm(spec: dict, data: RevisionData):
    dim = data.X.shape[1]
    oracle_rate = spec.get("oracle_rate", 1.0)
    if data.weak_type == "finite":
        gain = lambda: ScaledFiniteOracle(base_dim=dim, rate_multiplier=oracle_rate)
        # The horizon is a declared prefix length, not the future test length.
        rate = min(0.5, math.sqrt(8.0 * math.log(2 * dim) / data.validation_end))
        classifier = lambda: FiniteHedgeClassifier(base_dim=dim, eta=rate, symmetric=True)
    else:
        gain = lambda: LinearSecondOrderOracle(dim=dim, eta_scale=0.5 * oracle_rate)
        classifier = lambda: LinearPerceptronClassifier(dim=dim)
    family = spec["family"]
    if family == "defensive":
        return DefensiveBooster(gain)
    if family == "unboosted":
        return OnlineSquaredLossRegressor(gain)
    if family in {"ridge", "vaw"}:
        return RecursiveRidge(dim, spec["regularization"], family == "vaw", name=family)
    if family == "logistic":
        return LogisticAdaGrad(dim, spec["learning_rate"], spec["l2"])
    if family == "squared_ogd":
        return AdaptiveSquaredRegressor(dim, spec["radius"])
    if family == "ogb":
        if data.weak_type == "linear":
            return BatchedLinearOGB(dim, spec["N"], spec["eta"], oracle_rate=oracle_rate)
        return OnlineGradientBoosting(gain, spec["N"], spec["eta"])
    if family == "bbm":
        return OnlineBBM(classifier, spec["N"], spec["gamma"])
    if family == "adaboost_ol":
        return AdaBoostOL(classifier, spec["N"])
    if family == "osboost":
        return OnlineSmoothBoost(classifier, spec["N"], spec["gamma"], combiner="ocp")
    raise ValueError(f"unknown family {family}")


def metrics(scores: np.ndarray, y: np.ndarray, binary: bool) -> dict:
    if len(scores) == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("metrics require finite nonempty scores")
    result = {"mse": float(np.mean((0.5 * (scores - y)) ** 2)), "rounds": len(y)}
    if binary:
        result["classification_error"] = float(np.mean((scores >= 0) != (y >= 0)))
        result["randomized_error"] = float(np.mean(0.5 * (1 - y * scores)))
    return result


def reliability_bins(scores: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    probabilities = 0.5 * (scores + 1)
    labels = 0.5 * (y + 1)
    indices = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    result = []
    for index in range(n_bins):
        mask = indices == index
        result.append({
            "bin": index, "count": int(mask.sum()),
            "mean_prediction": float(probabilities[mask].mean()) if mask.any() else None,
            "positive_fraction": float(labels[mask].mean()) if mask.any() else None,
        })
    return result


def root_diagnostics(scores: np.ndarray, y: np.ndarray, h: np.ndarray,
                     weights: np.ndarray, start: int) -> dict:
    scalar = ScalarAdaptiveOGD()
    counts = {key: 0 for key in ("zero_slope", "zero_function", "positive_slope",
                                "interior", "boundary", "differs_from_clipped_root")}
    for t, score in enumerate(scores):
        a = 0.5 * (1 + weights[t]) * h[t]
        b = 0.5 * (1 - weights[t]) * scalar.predict()
        if t >= start:
            counts["zero_slope"] += int(abs(b) < 1e-12)
            counts["zero_function"] += int(abs(a) < 1e-12 and abs(b) < 1e-12)
            counts["positive_slope"] += int(b > 1e-12)
            counts["interior"] += int(abs(score) < 1 - 1e-12)
            counts["boundary"] += int(abs(score) >= 1 - 1e-12)
            if abs(b) >= 1e-12:
                counts["differs_from_clipped_root"] += int(abs(score - np.clip(-a / b, -1, 1)) > 1e-10)
        scalar.update_gain(float(score * (y[t] - score)))
    return {"rounds": len(scores) - start,
            **{key + "_fraction": value / (len(scores) - start) for key, value in counts.items()}}


def run_predictions(algorithm, data: RevisionData, stop: int,
                    timing_start: int, diagnostics: bool = False) -> tuple:
    scores = np.empty(stop)
    h = np.full(stop, np.nan) if diagnostics else None
    weights = np.full(stop, np.nan) if diagnostics else None
    started = time.perf_counter()
    evaluation_started = started
    for t in range(stop):
        if t == timing_start:
            evaluation_started = time.perf_counter()
        result = algorithm.step(data.X[t], float(data.y[t]))
        scores[t] = result["score"]
        if diagnostics:
            h[t] = result["extra"]["h_hat"]
            weights[t] = result["extra"]["lambda"]
    finished = time.perf_counter()
    if not np.all(np.isfinite(scores)) or np.max(np.abs(scores)) > 1 + 1e-10:
        raise FloatingPointError("invalid forecast")
    return scores, finished - started, finished - evaluation_started, h, weights


def prepare_data(args) -> list[RevisionData]:
    raw = []
    filters = tuple(args.datasets)
    if args.features == "stumps":
        for name in ("real_moa_electricity", "real_uci_occupancy"):
            if not any(f in name for f in filters):
                continue
            X, y, names = raw_sensor_stream(name)
            X, y = X[:args.max_rows], y[:args.max_rows]
            warm = int(len(y) * args.initialization_fraction)
            dictionary = StumpDictionary.fit(X[:warm], names, args.stump_quantiles)
            started = time.perf_counter()
            values = dictionary.transform(X)
            transform_seconds = time.perf_counter() - started
            raw.append((name, values, y, True, "finite", {
                "dictionary": dictionary.metadata(), "dictionary_fit_rounds": warm,
                "dictionary_transform_us_per_round": 1e6 * transform_seconds / len(y),
                "dictionary_timing_note": "batch precomputation, shared across methods; not streaming latency",
            }))
    else:
        for stream in real_streams(dim=args.dim, name_filters=filters, progress=True):
            raw.append((stream.name, stream.X[:args.max_rows], stream.y[:args.max_rows],
                        True, "linear", {"description": stream.description}))
        if any(any(token in f for token in ("regression", "appliances", "bike", "traffic")) for f in filters):
            for stream in regression_streams(dim=args.dim, progress=True):
                if not any(f in stream.name for f in filters):
                    continue
                X = np.concatenate((stream.X_init, stream.X))[:args.max_rows]
                y = 2 * np.concatenate((stream.y_init, stream.y))[:args.max_rows] - 1
                raw.append((stream.name, X, y, False, "linear", {
                    "target_min": stream.target_min, "target_max": stream.target_max,
                    "description": stream.description,
                }))
    result = []
    for name, X, y, binary, weak_type, metadata in raw:
        initialization_end = int(len(y) * args.initialization_fraction)
        validation_end = int(len(y) * args.validation_end_fraction)
        if not 0 < initialization_end < validation_end < len(y):
            raise ValueError("invalid chronological split")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("nonfinite data")
        result.append(RevisionData(name, X, y, binary, weak_type,
                                   initialization_end, validation_end, metadata))
    if not result:
        raise ValueError("no datasets matched")
    return result


def run_dataset(data: RevisionData, args, code_digest: str) -> None:
    output = args.out / data.name
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(data.X).tobytes())
    digest.update(np.ascontiguousarray(data.y).tobytes())
    specifications = candidate_specifications(args.families, args.counts, data.binary,
                                               args.compact_grid, args.extended_controls,
                                               tuple(args.oracle_rates))
    manifest = {
        "name": data.name, "rounds": len(data.y), "dimension": data.X.shape[1],
        "binary": data.binary, "weak_type": data.weak_type,
        "initialization_end": data.initialization_end, "validation_end": data.validation_end,
        "data_sha256": digest.hexdigest(), "code_sha256": code_digest,
        "specifications": specifications, "metadata": data.metadata,
        "selection_metric": "validation MSE", "timing_repeats": args.timing_repeats,
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"manifest mismatch in {output}; use a new output directory")
    write_json(manifest_path, manifest)
    candidates = []
    for index, specification in enumerate(specifications):
        identifier = specification_id(specification)
        path = output / "validation" / f"{identifier}.json"
        if path.exists():
            row = json.loads(path.read_text())
        else:
            scores, elapsed, _, _, _ = run_predictions(
                build_algorithm(specification, data), data, data.validation_end,
                data.initialization_end,
            )
            row = {"id": identifier, "specification": specification,
                   "validation": metrics(scores[data.initialization_end:],
                                         data.y[data.initialization_end:data.validation_end], data.binary),
                   "search_seconds": elapsed}
            write_json(path, row)
        candidates.append(row)
        print(f"{data.name} validation {index+1}/{len(specifications)} {specification} "
              f"MSE={row['validation']['mse']:.6f}", flush=True)
    selected = select_candidates(candidates)
    # Freeze selections on disk before revealing any evaluation results.
    write_json(output / "selection.json", selected)
    for row in selected:
        identifier, specification = row["id"], row["specification"]
        result_path = output / "evaluation" / f"{identifier}.json"
        trace_path = result_path.with_suffix(".npz")
        if result_path.exists() and trace_path.exists():
            continue
        algorithm = build_algorithm(specification, data)
        capture = specification["family"] == "defensive"
        scores, elapsed, evaluation_seconds, h, weights = run_predictions(
            algorithm, data, len(data.y), data.validation_end, capture,
        )
        replay_validation = metrics(scores[data.initialization_end:data.validation_end],
                                    data.y[data.initialization_end:data.validation_end], data.binary)
        if abs(replay_validation["mse"] - row["validation"]["mse"]) > 1e-12:
            raise AssertionError("validation replay changed")
        start = data.validation_end
        evaluation = metrics(scores[start:], data.y[start:], data.binary)
        # Diagnostics are computed afterward; timing excludes calibration and witnesses.
        diagnostics = {}
        if data.binary:
            diagnostics["reliability"] = reliability_bins(scores[start:], data.y[start:])
        if capture:
            diagnostics["root"] = root_diagnostics(scores, data.y, h, weights, start)
        blocks = []
        for indices in np.array_split(np.arange(start, len(scores)), 10):
            blocks.append({"start": int(indices[0]), "end": int(indices[-1]) + 1,
                           **metrics(scores[indices], data.y[indices], data.binary)})
        times = [evaluation_seconds]
        for _ in range(args.timing_repeats - 1):
            replay, _, seconds, _, _ = run_predictions(build_algorithm(specification, data),
                                                       data, len(data.y), start, capture)
            np.testing.assert_array_equal(scores, replay)
            times.append(seconds)
        result = {
            **row, "stream": data.name, "selection_group": selection_group(specification),
            "evaluation": evaluation, "elapsed_seconds": elapsed,
            "evaluation_microseconds_per_round": float(1e6 * np.median(times) / (len(scores) - start)),
            "evaluation_timing_seconds": times, "diagnostics": diagnostics,
            "chronological_blocks": blocks,
            "timing_note": "prediction/update plus common score logging; diagnostics excluded; exploratory timing",
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace_path, scores=scores, y=data.y,
                            validation_end=start, initialization_end=data.initialization_end)
        write_json(result_path, result)
        print(f"{data.name} EVALUATION {selection_group(specification)} "
              f"MSE={evaluation['mse']:.6f}, "
              f"{result['evaluation_microseconds_per_round']:.1f} us/round", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["electricity", "occupancy"])
    parser.add_argument("--features", choices=["linear", "stumps"], default="linear")
    parser.add_argument("--families", nargs="+", default=[
        "defensive", "unboosted", "ridge", "vaw", "logistic", "squared_ogd", "ogb"])
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 5, 20, 100])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--initialization-fraction", type=float, default=0.1)
    parser.add_argument("--validation-end-fraction", type=float, default=0.2)
    parser.add_argument("--stump-quantiles", type=int, default=9)
    parser.add_argument("--timing-repeats", type=int, default=1)
    parser.add_argument("--compact-grid", action="store_true")
    parser.add_argument("--extended-controls", action="store_true",
                        help="also test logistic rates 10,30 and squared OGD radii 100,300")
    parser.add_argument("--oracle-rates", nargs="+", type=float, default=[1.0],
                        help="shared weak-oracle rate multipliers for defensive, unboosted and OGB")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.initialization_fraction < args.validation_end_fraction < 1:
        parser.error("require 0 < initialization fraction < validation end fraction < 1")
    if args.timing_repeats < 1 or min(args.counts) < 1:
        parser.error("counts and timing repeats must be positive")
    if min(args.oracle_rates) <= 0 or len(set(args.oracle_rates)) != len(args.oracle_rates):
        parser.error("oracle rate multipliers must be distinct and positive")
    if args.max_rows is not None and args.max_rows < 100:
        parser.error("max rows must be at least 100")
    return args


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), *[Path(__file__).with_name(name) for name in (
        "revision_baselines.py", "revision_stumps.py", "algorithms.py", "weak_learners.py",
        "real_streams.py", "regression_streams.py",
    )]]
    code_digest = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()
    configuration = {**vars(args), "out": str(args.out), "code_sha256": code_digest}
    config_path = args.out / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != configuration:
        raise ValueError("configuration changed: use a new output directory")
    write_json(config_path, configuration)
    source_dir = args.out / "source"
    source_dir.mkdir(exist_ok=True)
    for path in sources:
        (source_dir / path.name).write_bytes(path.read_bytes())
    environment_path = args.out / "environment.json"
    if not environment_path.exists():
        write_json(environment_path, {**environment_metadata(), "thread_limits": {
            key: os.environ.get(key) for key in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}})
    for data in prepare_data(args):
        run_dataset(data, args, code_digest)
    print(f"Finished. Complete results and all validation candidates: {args.out}", flush=True)


if __name__ == "__main__":
    main()
