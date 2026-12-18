"""Audit saved mechanism experiments and report complete selected evaluations."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .run_mechanisms import finite_data, diagnostics, group, write_json
from .matched_trees import group as tree_group, drift_data
from .run_revision import metrics


def average(values):
    a = np.array(values, dtype=float)
    return f"{a.mean():.5f} +/- {a.std(ddof=1)/np.sqrt(len(a)):.5f}" if len(a)>1 else f"{a[0]:.5f} (one seed)"


def check_selection(directory, choices, split=None):
    validations = [json.loads(p.read_text()) for p in (directory/"validation").glob("*.json")]
    for choice in choices:
        key = tree_group(choice["specification"]) if split is not None else group(choice["specification"])
        candidates = [r for r in validations if (
            tree_group(r["specification"]) if split is not None else group(r["specification"])) == key]
        def value(r):
            return (r["validation"][str(split)]["mse"] if split is not None else r["validation"]["mse"], r["id"])
        assert min(candidates, key=value)["id"] == choice["id"]


def audit_finite(root):
    rows = []
    config = json.loads((root/"run_config.json").read_text())
    names = ["run_mechanisms.py", "mechanism_algorithms.py", "algorithms.py", "weak_learners.py",
             "revision_baselines.py", "streams.py", "run_revision.py"]
    digest = hashlib.sha256(b"".join((root/"source"/n).read_bytes() for n in names)).hexdigest()
    assert digest == config["code_sha256"]
    for directory in sorted(root.glob("*_seed*")):
        if not (directory/"selection.json").exists():
            continue
        manifest = json.loads((directory/"manifest.json").read_text())
        X, y, truth, planted, _ = finite_data(manifest["name"], manifest["rounds"], manifest["seed"])
        assert hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest() == manifest["data_sha256"]
        choices = json.loads((directory/"selection.json").read_text())
        check_selection(directory, choices)
        for choice in choices:
            path = directory/"evaluation"/(choice["id"]+".json")
            if not path.exists():
                continue
            row = json.loads(path.read_text())
            with np.load(path.with_suffix(".npz")) as trace:
                scores, h = trace["scores"], trace["h_hat"]
                np.testing.assert_array_equal(y, trace["y"])
                np.testing.assert_array_equal(truth, trace["truth"])
            split = manifest["validation_end"]
            for key, value in metrics(scores[split:], y[split:], True).items():
                np.testing.assert_allclose(value, row["evaluation"][key], atol=1e-12)
            audited = diagnostics(X, y, scores, h, planted, split)
            assert audited == row["diagnostics"]
            rows.append({k: v for k, v in row.items() if k != "diagnostics"})
    return rows


def audit_trees(root):
    rows = []
    if not root.exists():
        return rows
    config = json.loads((root/"run_config.json").read_text())
    names = ["run_matched_trees.py", "matched_trees.py", "tree_oracles.py", "mechanism_algorithms.py",
             "run_mechanisms.py", "run_revision.py", "revision_baselines.py", "weak_learners.py", "algorithms.py"]
    assert hashlib.sha256(b"".join((root/"source"/n).read_bytes() for n in names)).hexdigest() == config["code_sha256"]
    for directory in sorted(root.glob("*_seed*")):
        if not (directory/"selection.json").exists():
            continue
        manifest = json.loads((directory/"manifest.json").read_text())
        metadata = manifest["metadata"]
        _, expected_y, _ = drift_data(metadata["generator"], metadata["rounds"], metadata["seed"])
        choices = json.loads((directory/"selection.json").read_text())
        for split, selections in choices.items():
            check_selection(directory, selections, int(split))
            for choice in selections:
                path = directory/"evaluation"/(choice["id"]+".json")
                if not path.exists():
                    continue
                row = json.loads(path.read_text())
                with np.load(path.with_suffix(".npz")) as trace:
                    scores, y = trace["scores"], trace["y"]
                np.testing.assert_array_equal(y, expected_y)
                for s in row["evaluation"]:
                    for key, value in metrics(scores[int(s):], y[int(s):], True).items():
                        np.testing.assert_allclose(value, row["evaluation"][s][key], atol=1e-12)
                rows.append(dict(stream=row["stream"], seed=row["seed"], group=row["group"],
                     protocol=f"validate_to_{int(split)/len(y):.0%}",
                     mse=row["evaluation"][split]["mse"],
                     common_tail_mse=metrics(scores[len(y)//2:], y[len(y)//2:], True)["mse"],
                     specification=row["specification"], state_bytes=row["state_bytes"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/out/mechanisms"))
    args = parser.parse_args()
    finite = audit_finite(args.root/"finite_v2")
    trees = audit_trees(args.root/"matched_v1")
    report = args.root/"report"
    write_json(report/"audited_finite.json", finite)
    write_json(report/"audited_trees.json", trees)
    lines = ["# Mechanism experiment results", "", "Exploratory, prefix-selected results. "
             "Means +/- standard errors across synthetic seeds; completed evaluations only. "
             "Any pending comparisons are not counted as failures or successes.", "",
             f"Audited {len(finite)} finite-class evaluations and {len(trees)} tree/protocol selections.", "",
             "## Finite class", "", "|Stream|Method|Seeds|Brier|Randomized error|", "|---|---|---:|---:|---:|"]
    groups = defaultdict(list)
    for row in finite:
        groups[(row["stream"], row["group"])].append(row)
    for (stream, method), rows in sorted(groups.items()):
        lines.append(f"|{stream}|{method}|{len(rows)}|{average([r['evaluation']['mse'] for r in rows])}|"
                     f"{average([r['evaluation']['randomized_error'] for r in rows])}|")
    lines += ["", "## Matched tree interventions", "", "The same hard/soft pre-update tree value is "
              "given to both readouts. Each residual update uses its own forecast. Restart "
              "period is selected from 1000/3000. The last-half column permits comparisons "
              "between validation protocols on the same evaluation interval.", "",
              "|Stream|Validation|Method|Seeds|Brier|Last-half Brier|", "|---|---|---|---:|---:|---:|"]
    grouped = defaultdict(list)
    for row in trees:
        grouped[(row["stream"], row["protocol"], row["group"])].append(row)
    for (stream, protocol, method), rows in sorted(grouped.items()):
        lines.append(f"|{stream}|{protocol}|{method}|{len(rows)}|{average([r['mse'] for r in rows])}|"
                     f"{average([r['common_tail_mse'] for r in rows])}|")
    (report/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(f"Audited finite={len(finite)}, tree/protocol selections={len(trees)}; {report}")


if __name__ == "__main__":
    main()
