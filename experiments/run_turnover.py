"""Frozen final diagnostics: dyadic turnover, fixed offset, and adaptive OGB."""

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

from .adaptive_mechanisms import mixed_data, interval_diagnostic
from .run_followup import data_hash
from .run_mechanisms import BudgetStop, check_completed, write_json
from .run_revision import metrics, specification_id
from .turnover_algorithms import build, observations


ROOT = Path("experiments/out/mechanisms")


def prior_choice(family, rounds, seed):
    folder = ROOT/("mixed_logistic" if family == "dyadic_logistic" else "mixed_v1")/f"mixed_T{rounds}_seed{seed}"
    selection = json.loads((folder/"selection.json").read_text())
    rows = next(iter(selection.values()))
    row = next(r for r in rows if r["specification"]["family"] == family)
    return row, folder/"evaluation"/(row["id"]+".npz")


def specifications(suite, rounds, seed):
    if suite == "ensembles":
        return [dict(family=family, N=n, eta=eta, group=f"{family}_N{n}")
                for family in ["ogb", "dyadic_ogb"] for n in [20, 100]
                for eta in [math.log(n)/n, min(1., 4*math.log(n)/n), 1.]]
    result = []
    for family, grid in [("adaptive_defensive", [None]),
                         ("dyadic_logistic", [.03, .1, .3, 1., 3.]),
                         ("dyadic_squared", [1., 3., 10., 30.])]:
        old, _ = prior_choice(family, rounds, seed)
        result.append(dict(**old["specification"], offset=0, group=family+"_original"))
        for parameter in grid:
            spec = dict(family=family, offset=1024, group=family+"_shifted")
            if parameter is not None:
                spec["parameter"] = parameter
            result.append(spec)
    return result


def predict(spec, X, y, start, stop, deadline, recording=False):
    model = build(spec, X.shape[1], len(y), recording)
    scores = np.empty(stop-start)
    diagnostics = {}
    begin = time.perf_counter()
    for t in range(start, stop):
        if t % 100 == 0 and time.time() >= deadline:
            raise BudgetStop
        scores[t-start] = model.step(X[t], int(y[t]))["score"]
        if recording:
            for key, value in observations(model).items():
                if key not in diagnostics:
                    diagnostics[key] = np.empty((stop-start, *value.shape), dtype=value.dtype)
                diagnostics[key][t-start] = value
    if not np.isfinite(scores).all() or np.max(abs(scores)) > 1+1e-12:
        raise AssertionError("invalid forecast")
    return scores, diagnostics, time.perf_counter()-begin


def save_trace(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(job):
    rounds, seed, args, deadline, digest = job
    X, y, truth, metadata = mixed_data(rounds, seed)
    start, split = metadata["initialization_end"], metadata["validation_end"]
    specs = specifications(args.suite, rounds, seed)
    output = args.out/f"mixed_T{rounds}_seed{seed}"
    write_json(output/"manifest.json", dict(rounds=rounds, seed=seed, suite=args.suite,
               metadata=metadata, specifications=specs, data_sha256=data_hash(X, y), code_sha256=digest))
    try:
        selected, all_rows = {}, {}
        for spec in specs:
            identifier = specification_id(spec)
            path = output/"validation"/(identifier+".json")
            if path.exists():
                row = json.loads(path.read_text())
            else:
                scores, _, seconds = predict(spec, X, y, 0, split, deadline)
                row = dict(id=identifier, specification=spec, validation_seconds=seconds,
                           validation=metrics(scores[start:split], y[start:split], True))
                write_json(path, row)
            all_rows[identifier] = row
            key = row["validation"]["mse"], identifier
            group = spec["group"]
            if group not in selected or key < selected[group][0]:
                selected[group] = key, row
        choices = {group: row for group, (_, row) in selected.items()}
        references = {}
        for row in all_rows.values():
            spec = row["specification"]
            if args.suite == "ensembles":
                if spec["eta"] == math.log(spec["N"])/spec["N"]:
                    references[spec["group"]+"_fixed_default"] = row
            elif spec["offset"]:
                prior, _ = prior_choice(spec["family"], rounds, seed)
                if spec.get("parameter") == prior["specification"].get("parameter"):
                    references[spec["group"]+"_original_parameter"] = row
        write_json(output/"selection.json", dict(selected=choices, references=references))
        union = {row["id"]: row for row in list(choices.values())+list(references.values())}
        for identifier, row in union.items():
            spec = row["specification"]
            path = output/"evaluation"/(identifier+".json")
            trace = path.with_suffix(".npz")
            if path.exists() and trace.exists():
                continue
            scores, diagnostic, seconds = predict(spec, X, y, 0, rounds, deadline,
                                                  recording=args.suite == "controls")
            if abs(metrics(scores[start:split], y[start:split], True)["mse"]-row["validation"]["mse"]) > 1e-12:
                raise AssertionError("validation replay changed")
            prior_error = None
            if args.suite == "controls" and spec["offset"] == 0:
                _, prior_path = prior_choice(spec["family"], rounds, seed)
                with np.load(prior_path) as prior:
                    prior_error = float(np.max(abs(scores-prior["scores"])))
                    np.testing.assert_array_equal(y, prior["y"])
                if prior_error > 1e-12:
                    raise AssertionError("original trajectory changed")
            sha = save_trace(trace, scores=scores, y=y, truth=truth, **diagnostic)
            result = dict(**row, seed=seed, rounds=rounds, seconds=seconds, trace_sha256=sha,
                original_replay_max_error=prior_error, test=metrics(scores[split:], y[split:], True),
                phases=[{**p, **interval_diagnostic(X, y, scores, truth, p["start"], p["end"])}
                        for p in metadata["phases"]])
            write_json(path, result)
            print(f"{rounds}/{seed} {spec} test={result['test']['mse']:.6f}", flush=True)
        if args.suite == "controls":
            phase = metadata["phases"][3]
            lo, hi = phase["start"], phase["end"]
            for family in ["logistic", "dyadic_logistic"]:
                prior, _ = prior_choice(family, rounds, seed)
                spec = dict(family="logistic", parameter=prior["specification"]["parameter"],
                            group="boundary_restart_"+family)
                identifier = specification_id(spec)
                path = output/"diagnostic"/(identifier+".json")
                if path.exists() and path.with_suffix(".npz").exists():
                    continue
                scores, _, seconds = predict(spec, X, y, lo, hi, deadline)
                sha = save_trace(path.with_suffix(".npz"), scores=scores, y=y[lo:hi], truth=truth[lo:hi])
                write_json(path, dict(id=identifier, specification=spec, start=lo, end=hi,
                    seed=seed, rounds=rounds, seconds=seconds, trace_sha256=sha,
                    phase=metrics(scores, y[lo:hi], True), boundary_aware=True))
        return f"complete {args.suite}/{rounds}/{seed}"
    except BudgetStop:
        return f"paused {args.suite}/{rounds}/{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["controls", "ensembles"], required=True)
    parser.add_argument("--rounds", nargs="+", type=int, default=[18000, 30000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=90.)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.minutes <= 0:
        parser.error("invalid worker count or budget")
    names = ["run_turnover.py", "turnover_algorithms.py", "run_followup.py", "adaptive_mechanisms.py",
             "dyadic_logistic.py", "algorithms.py", "weak_learners.py", "mechanism_algorithms.py",
             "revision_baselines.py", "run_mechanisms.py", "run_revision.py", "streams.py"]
    sources = [Path(__file__).with_name(n) for n in names]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    config = {k: v for k, v in vars(args).items() if k not in {"workers", "minutes"}}
    config.update(out=str(args.out), source_order=names, code_sha256=digest)
    path = args.out/"run_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("source or parameters changed; use a fresh output directory")
    write_json(path, config)
    for source in sources:
        destination = args.out/"source"/source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    write_json(args.out/"environment.json", dict(python=platform.python_version(), platform=platform.platform(),
        numpy=np.__version__, thread_limits={k: os.environ.get(k) for k in
          ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}))
    deadline = time.time()+60*args.minutes
    jobs = [(n, seed, args, deadline, digest) for seed in args.seeds for n in args.rounds]
    with ProcessPoolExecutor(args.workers) as pool:
        check_completed(pool.map(run_one, jobs))


if __name__ == "__main__":
    main()
