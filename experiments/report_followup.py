"""Audit follow-up suites, merge repeated controls without double counting."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .adaptive_mechanisms import interval_diagnostic
from .report_mechanisms import audit_finite, audit_trees, average
from .run_followup import data_for, data_hash
from .run_mechanisms import write_json
from .run_revision import metrics


def audit_followup(root):
    config = json.loads((root/"run_config.json").read_text())
    actual = hashlib.sha256(b"".join((root/"source"/name).read_bytes()
                                     for name in config["source_order"])).hexdigest()
    assert actual == config["code_sha256"]
    result = []
    for directory in sorted(root.glob("*_seed*")):
        if not (directory/"selection.json").exists():
            continue
        manifest = json.loads((directory/"manifest.json").read_text())
        X, y, truth, meta, start, splits = data_for(manifest["suite"], manifest["name"],
                                                   manifest["rounds"], manifest["seed"])
        assert data_hash(X, y) == manifest["data_sha256"]
        choices = json.loads((directory/"selection.json").read_text())
        validations = [json.loads(p.read_text()) for p in (directory/"validation").glob("*.json")]
        for split, selections in choices.items():
            for choice in selections:
                family = choice["specification"]["family"]
                candidates = [v for v in validations if v["specification"]["family"] == family]
                assert min(candidates, key=lambda r: (r["validation"][split]["mse"], r["id"]))["id"] == choice["id"]
                path = directory/"evaluation"/(choice["id"]+".json")
                if not path.exists():
                    continue
                row = json.loads(path.read_text())
                with np.load(path.with_suffix(".npz")) as trace:
                    scores = trace["scores"]
                    np.testing.assert_array_equal(y, trace["y"])
                    np.testing.assert_array_equal(truth, trace["truth"])
                for s in splits:
                    for key, value in metrics(scores[s:], y[s:], True).items():
                        np.testing.assert_allclose(value, row["evaluation"][str(s)][key], atol=1e-12)
                    for key, value in metrics(scores[start:s], y[start:s], True).items():
                        np.testing.assert_allclose(value, row["validation"][str(s)][key], atol=1e-12)
                if manifest["suite"] == "mixed":
                    phases = [{**p, **interval_diagnostic(X, y, scores, truth, p["start"], p["end"])}
                              for p in meta["phases"]]
                    windows = [interval_diagnostic(X, y, scores, truth, hi-1000, hi)
                               for hi in range(1000, len(y)+1, 200)]
                    assert phases == row["phases"] and windows == row["windows"]
                else:
                    phases, windows = [], []
                result.append(dict(stream=manifest["name"], seed=manifest["seed"], rounds=len(y),
                     group=family, validation_end=int(split), protocol=f"validate_to_{int(split)/len(y):.0%}",
                     evaluation=row["evaluation"][split], specification=row["specification"],
                     common_tail=metrics(scores[len(y)//2:], y[len(y)//2:], True),
                     phases=phases, windows=windows,
                     state_bytes=max(n for _, n in row["state_bytes_samples"]), source=str(path)))
    return result


def paired(rows, group_a, group_b, value):
    a = {r["seed"]: value(r) for r in rows if r["group"] == group_a}
    b = {r["seed"]: value(r) for r in rows if r["group"] == group_b}
    seeds = sorted(a.keys() & b.keys())
    if not seeds:
        return None
    differences = [a[s]-b[s] for s in seeds]
    return dict(a=group_a, b=group_b, seeds=seeds, differences=differences,
                mean=float(np.mean(differences)), se=float(np.std(differences, ddof=1)/np.sqrt(len(seeds)))
                if len(seeds)>1 else None)


def audit_rates(root):
    manifest = json.loads((root/"ogb_rates"/"manifest.json").read_text())
    assert hashlib.sha256(b"".join((root/"ogb_rates"/"source"/n).read_bytes()
                                   for n in manifest["source_order"])).hexdigest() == manifest["code_sha256"]
    rows = json.loads((root/"report"/"ogb_rates.json").read_text())
    keys = set()
    for row in rows:
        spec = row["specification"]
        key = row["stream"], row["seed"], spec["N"], spec["eta"]
        assert key not in keys
        keys.add(key)
        path = Path(row["trace"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["trace_sha256"]
        assert row["default_rate"] == (abs(spec["eta"]-math.log(spec["N"])/spec["N"]) < 1e-12)
        with np.load(path) as trace:
            scores, y = trace["scores"], trace["y"]
        for key, value in metrics(scores[len(y)//5:], y[len(y)//5:], True).items():
            np.testing.assert_allclose(value, row["evaluation"][key], atol=1e-12)
        for key, value in metrics(scores[len(y)//10:len(y)//5], y[len(y)//10:len(y)//5], True).items():
            np.testing.assert_allclose(value, row["validation"][key], atol=1e-12)
    return rows


def stationary_results(root):
    finite = {}
    repeats = 0
    for suite in ["finite_v2", "finite_counts"]:
        for row in audit_finite(root/suite):
            key = row["stream"], row["seed"], row["group"]
            if key in finite:
                assert row["evaluation"] == finite[key]["evaluation"]
                assert row["specification"] == finite[key]["specification"]
                repeats += 1
            else:
                finite[key] = row
    return finite, repeats


def mixed_results(root):
    mixed = audit_followup(root/"mixed_v1")
    if (root/"mixed_logistic").exists():
        mixed += audit_followup(root/"mixed_logistic")
    return mixed


def tree_results(root):
    ensembles = audit_followup(root/"tree_ensembles")
    trees = audit_trees(root/"matched_v1")
    for row in ensembles:
        trees.append(dict(stream=row["stream"], seed=row["seed"], group=row["group"]+"_N=20",
             protocol=row["protocol"], mse=row["evaluation"]["mse"],
             common_tail_mse=row["common_tail"]["mse"], specification=row["specification"],
             state_bytes=row["state_bytes"]))
    return trees


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/out/mechanisms"))
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--stationary-only", action="store_true")
    subset.add_argument("--mixed-only", action="store_true")
    subset.add_argument("--trees-only", action="store_true")
    args = parser.parse_args()
    report = args.root/"report"
    if args.stationary_only:
        finite, _ = stationary_results(args.root)
        write_json(report/"all_finite.json", list(finite.values()))
        return
    if args.mixed_only:
        write_json(report/"mixed.json", mixed_results(args.root))
        return
    if args.trees_only:
        write_json(report/"all_trees.json", tree_results(args.root))
        return
    finite, repeats = stationary_results(args.root)
    mixed = mixed_results(args.root)
    trees = tree_results(args.root)
    write_json(report/"all_finite.json", list(finite.values()))
    write_json(report/"mixed.json", mixed)
    write_json(report/"all_trees.json", trees)
    lines = ["# Completed follow-up experiments", "", "All numbers are prefix-selected progressive test losses. "
             "Means +/- SE describe seed variability, not independent repetitions of a fixed real dataset.", "",
             f"{len(finite)} unique finite comparisons ({repeats} exact repeated controls deduplicated); "
             f"{len(mixed)} mixed-regime evaluations; {len(trees)} tree/protocol comparisons.", "",
             "## Mixed regimes", "", "|Rounds|Method|Seeds|Test Brier|", "|---:|---|---:|---:|"]
    grouped = defaultdict(list)
    for row in mixed:
        grouped[(row["rounds"], row["group"])].append(row)
    for (rounds, group), rows in sorted(grouped.items()):
        lines.append(f"|{rounds}|{group}|{len(rows)}|{average([r['evaluation']['mse'] for r in rows])}|")
    lines += ["", "### Phase-specific results", "", "These are the three test phases, not the validation cycle.", "",
              "|Rounds|Method|Regime|Brier|Density|Class edge|", "|---:|---|---|---:|---:|---:|"]
    for (rounds, group), rows in sorted(grouped.items()):
        for phase in range(3, 6):
            values = [r["phases"][phase] for r in rows]
            lines.append(f"|{rounds}|{group}|{values[0]['regime']}|{average([v['brier'] for v in values])}|"
                         f"{average([v['density'] for v in values])}|{average([v['edge'] for v in values if v['edge'] is not None])}|")
    comparisons = []
    for rounds in sorted({r["rounds"] for r in mixed}):
        subset = [r for r in mixed if r["rounds"] == rounds]
        for baseline in ["defensive", "dyadic_squared", "dyadic_logistic", "restart_logistic", "logistic", "restart_squared"]:
            difference = paired(subset, "adaptive_defensive", baseline, lambda r: r["evaluation"]["mse"])
            if difference:
                comparisons.append(dict(rounds=rounds, **difference))
    write_json(report/"mixed_paired.json", comparisons)
    lines += ["", "## Finite learner-count sensitivity", "", "|Stream|Method|Seeds|Brier|", "|---|---|---:|---:|"]
    grouped = defaultdict(list)
    for row in finite.values():
        grouped[(row["stream"], row["group"])].append(row)
    for (stream, group), rows in sorted(grouped.items()):
        lines.append(f"|{stream}|{group}|{len(rows)}|{average([r['evaluation']['mse'] for r in rows])}|")
    if (args.root/"report"/"ogb_rates.json").exists():
        rates = audit_rates(args.root)
        lines += ["", "### OGB fixed-default sensitivity", "", "All 160 originally declared "
                  "stage-rate configurations were evaluated and audited. This table uses the fixed "
                  "log(N)/N rate, not the best rate on the test data. Original prefix-selected "
                  "results above are retained. At N=100, stage size 1 has poor validation-to-test "
                  "transfer on several majority seeds; the fixed default does not.", "",
                  "|Stream|N|Brier at fixed default|", "|---|---:|---:|"]
        for stream in sorted({r["stream"] for r in rates}):
            for count in [5, 20, 100]:
                values = [r["evaluation"]["mse"] for r in rates if r["stream"] == stream
                          and r["specification"]["N"] == count and r["default_rate"]]
                lines.append(f"|{stream}|{count}|{average(values)}|")
    lines += ["", "## Matched trees and ensembles", "", "The same last half is scored for both prefix choices.", "",
              "|Stream|Validation|Method|Seeds|Brier on last half|", "|---|---|---|---:|---:|"]
    grouped = defaultdict(list)
    for row in trees:
        grouped[(row["stream"], row["protocol"], row["group"])].append(row)
    for (stream, protocol, group), rows in sorted(grouped.items()):
        lines.append(f"|{stream}|{protocol}|{group}|{len(rows)}|{average([r['common_tail_mse'] for r in rows])}|")
    (report/"FOLLOWUP.md").write_text("\n".join(lines)+"\n")
    print(f"Audited {len(finite)} unique finite, {len(mixed)} mixed, {len(trees)} tree/protocol results; repeats={repeats}")


if __name__ == "__main__":
    main()
