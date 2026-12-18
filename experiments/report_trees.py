"""Audit saved traces and summarize all exploratory tree runs, including losses."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .run_revision import metrics, write_json
from .run_trees import group


LABELS = {"defensive_hard": "DB (hard tree)", "defensive_soft": "DB (soft tree)",
          "defensive_adaptive": "DB (evidence-scaled leaf)", "ogb_adaptive": "OGB (evidence-scaled leaf)",
          "tree": "Native tree", "calibrated_tree": "Calibrated tree", "logistic": "Logistic",
          "squared_ogd": "Squared OGD", "ogb_hard": "OGB (hard tree)",
          "ogb_soft": "OGB (soft tree)", "bbm": "Online BBM", "osboost": "OSBoost",
          "adaboost_ol": "AdaBoost.OL"}


def audit_dataset(directory: Path) -> list[dict]:
    manifest = json.loads((directory / "manifest.json").read_text())
    validations = [json.loads(path.read_text()) for path in (directory / "validation").glob("*.json")]
    if not (directory / "selection.json").exists():
        return []
    selections = json.loads((directory / "selection.json").read_text())
    for selected in selections:
        candidates = [v for v in validations if group(v["specification"]) == group(selected["specification"])]
        best = min(candidates, key=lambda v: (v["validation"]["mse"], v["id"]))
        if best["id"] != selected["id"]:
            raise AssertionError("selection did not minimize validation Brier")
    rows = []
    for path in sorted((directory / "evaluation").glob("*.json")):
        row = json.loads(path.read_text())
        trace = np.load(path.with_suffix(".npz"))
        start, initial = int(trace["validation_end"]), int(trace["initialization_end"])
        if (start, initial) != (manifest["validation_end"], manifest["initialization_end"]):
            raise AssertionError("split mismatch")
        for field, interval in [("evaluation", slice(start, None)), ("validation", slice(initial, start))]:
            checked = metrics(trace["scores"][interval], trace["y"][interval], True)
            for key, value in checked.items():
                if not np.isclose(row[field][key], value, rtol=0, atol=1e-12):
                    raise AssertionError(f"metric mismatch: {path} {field} {key}")
        if row["id"] not in {s["id"] for s in selections}:
            raise AssertionError("test result not in frozen selections")
        if "truth" in trace:
            excess = np.mean(((trace["scores"][start:]+1)/2-trace["truth"][start:])**2)
            if not np.isclose(row["evaluation"]["probability_mse"], excess, atol=1e-12):
                raise AssertionError("incorrect probability error")
        row.update(run=directory.parent.name, path=str(path),
                   validation_end=start, rounds=len(trace["y"]),
                   data_sha256=manifest["metadata"]["data_sha256"])
        rows.append(row)
    return rows


def chosen(rows, families):
    candidates = [row for row in rows if row["specification"]["family"] in families]
    return min(candidates, key=lambda row: (row["validation"]["mse"], row["id"])) if candidates else None


def display_name(row):
    spec = row["specification"]
    label = LABELS[spec["family"]]
    return label + (f", N={spec['N']}" if "N" in spec else "")


def curve_plot(rows, output):
    streams = sorted({row["stream"] for row in rows})
    if not streams:
        return
    ncols = min(3, len(streams))
    nrows = (len(streams) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0*ncols, 3.8*nrows), squeeze=False)
    categories = [(["defensive_hard", "defensive_soft", "defensive_adaptive"], "Defensive Booster", "#00796b"),
                  (["tree"], "Native tree", "#333333"),
                  (["calibrated_tree"], "Calibrated tree", "#8c564b"),
                  (["logistic"], "Logistic", "#c62828"),
                  (["squared_ogd"], "Squared OGD", "#d17a00"),
                  (["ogb_hard", "ogb_soft", "ogb_adaptive"], "OGB", "#1565c0"),
                  (["bbm", "osboost", "adaboost_ol"], "Classification booster", "#8e44ad")]
    for ax, stream in zip(axes.flat, streams):
        subset = [row for row in rows if row["stream"] == stream]
        seeds = sorted({row["seed"] for row in subset})
        for families, label, color in categories:
            curves, times = [], None
            for seed in seeds:
                row = chosen([r for r in subset if r["seed"] == seed], families)
                if row is None:
                    continue
                trace = np.load(Path(row["path"]).with_suffix(".npz"))
                start = row["validation_end"]
                losses = ((trace["scores"][start:]-trace["y"][start:])/2)**2
                indices = np.unique(np.linspace(0, len(losses)-1, min(300, len(losses))).astype(int))
                curves.append((np.cumsum(losses)/np.arange(1, len(losses)+1))[indices])
                times = start + indices + 1
            if curves:
                array = np.asarray(curves)
                mean = array.mean(axis=0)
                # First 5% of evaluation omitted from drawing only, to prevent
                # single-example running means from determining the y scale.
                mask = times >= times[0] + .05*(times[-1]-times[0])
                ax.plot(times[mask], mean[mask], color=color, label=label, lw=1.6)
                if len(array) > 1:
                    se = array.std(axis=0, ddof=1)/np.sqrt(len(array))
                    ax.fill_between(times[mask], (mean-se)[mask], (mean+se)[mask], color=color, alpha=.14)
        ax.set_title(stream.replace("_", " ").title(), fontsize=11)
        ax.set_xlabel("Round")
        ax.set_ylabel("Cumulative evaluation Brier")
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(streams):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def report(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    excluded = []
    snapshots_checked = set()
    for manifest in sorted(root.glob("*/*/manifest.json")):
        if "smoke" not in str(manifest):
            if (manifest.parent.parent / "FAILED.md").exists():
                excluded.append(manifest.parent.parent.name)
                continue
            run_directory = manifest.parent.parent
            if run_directory not in snapshots_checked:
                sources = ["run_trees.py", "tree_oracles.py", "tree_streams.py", "algorithms.py",
                           "weak_learners.py", "revision_baselines.py", "revision_stumps.py",
                           "run_revision.py", "real_streams.py"]
                digest = hashlib.sha256(b"".join((run_directory/"source"/name).read_bytes()
                                                for name in sources)).hexdigest()
                config = json.loads((run_directory/"run_config.json").read_text())
                if digest != config["code_sha256"]:
                    raise AssertionError("source snapshot hash mismatch")
                snapshots_checked.add(run_directory)
            rows.extend(audit_dataset(manifest.parent))
    write_json(output / "audited_results.json", rows)
    lines = ["# Exploratory nonlinear-oracle results", "",
             "All parameter choices use the chronological validation prefix. This is an exploratory",
             "search, not confirmatory testing; no unsuccessful run is removed. Tree oracles are",
             "heuristic. Soft leaves do not acquire a worst-case regret guarantee. Timings from",
             "concurrent jobs are provisional. Native and calibrated trees are essential controls.", "",
             f"Audited {len(rows)} evaluation traces against their raw predictions and validation selections.", ""]
    lines += [f"Verified source snapshot hashes for {len(snapshots_checked)} runs.", "",
              "Metadata erratum: early runs recorded six irrelevant attributes for all non-band",
              "synthetics. The correct counts are ten for tree_single, tree_probabilities, and",
              "logistic_probabilities, and eleven for affine_probabilities. The actual arrays,",
              "predictions, and scores are unaffected; original manifests are retained unchanged.", ""]
    if excluded:
        lines += ["Implementation-failed runs retained but excluded: " + ", ".join(sorted(set(excluded))) + ".", ""]
    groups = defaultdict(list)
    for row in rows:
        groups[(row["run"], row["stream"], row["selection_group"])].append(row)
    flat = []
    previous = None
    for (run, stream, family), records in sorted(groups.items()):
        if previous != (run, stream):
            lines += [f"## {run}: {stream}", "",
                      "Mean +/- SE across independent synthetic seeds; real streams have one chronological run.", "",
                      "| Method | Runs | Brier | Hard error | Randomized error | us/round | Nodes |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            previous = run, stream
        values = np.array([r["evaluation"]["mse"] for r in records])
        se = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
        brier = f"{values.mean():.6f}" + (f" +/- {se:.6f}" if se is not None else "")
        error = np.mean([r["evaluation"]["classification_error"] for r in records])
        randomized = np.mean([r["evaluation"]["randomized_error"] for r in records])
        runtime = np.mean([r["evaluation_microseconds_per_round"] for r in records])
        nodes = np.mean([r["tree_statistics"]["nodes"] for r in records])
        lines.append(f"| {family} | {len(values)} | {brier} | {error:.5f} | {randomized:.5f} | {runtime:.1f} | {nodes:.1f} |")
        flat.append(dict(run=run, stream=stream, method=family, seeds=len(values),
                         brier=float(values.mean()), se=se, error=error, randomized_error=randomized,
                         microseconds=runtime, nodes=nodes))
    lines += ["", "## Compact comparisons", "",
              "Each category below chooses its variant/count by validation Brier, separately for each seed.",
              "It does not choose the lowest test score. DB chooses among available leaf-output variants; OGB also chooses N;",
              "classification chooses BBM/OSBoost/AdaBoost.OL and N. This is additional exploratory selection.", "",
              "| Run / stream | DB | Native tree | Calibrated tree | Logistic | Squared OGD | OGB | Classification |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    categories = [["defensive_hard", "defensive_soft", "defensive_adaptive"], ["tree"], ["calibrated_tree"],
                  ["logistic"], ["squared_ogd"], ["ogb_hard", "ogb_soft", "ogb_adaptive"], ["bbm", "osboost", "adaboost_ol"]]
    for run, stream in sorted({(r["run"], r["stream"]) for r in rows}):
        subset = [r for r in rows if r["run"] == run and r["stream"] == stream]
        cells = []
        for families in categories:
            selected = [chosen([r for r in subset if r["seed"] == seed], families)
                        for seed in sorted({r["seed"] for r in subset})]
            values = [r["evaluation"]["mse"] for r in selected if r is not None]
            cells.append(f"{np.mean(values):.5f}" if values else "-")
        lines.append(f"| {run} / {stream} | " + " | ".join(cells) + " |")
    (output / "REPORT.md").write_text("\n".join(lines)+"\n")
    if flat:
        with (output / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    for run in sorted({r["run"] for r in rows}):
        subset = [r for r in rows if r["run"] == run]
        curve_plot(subset, output / f"{run}_curves.png")
    focus_plot([r for r in rows if r["run"] == "bands_repeats"], output)
    print(f"Audited {len(rows)} results. Report: {output / 'REPORT.md'}")


def focus_plot(rows, output):
    if not rows:
        return
    # Fixed, explicitly named variants avoid making OGB look weak because one
    # larger-ensemble configuration had poor validation-to-test transfer.
    categories = [("defensive_hard", "Defensive Booster (1 tree)", "#00796b"),
                  ("ogb_adaptive_N=5", "OGB (5 trees, evidence-scaled)", "#1565c0"),
                  ("osboost_N=20", "OSBoost (20 trees)", "#8e44ad"),
                  ("calibrated_tree", "Calibrated tree", "#333333"),
                  ("logistic", "Logistic regression", "#c62828")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    selected_records = []
    for ax, stream, title in zip(axes, ["bands_majority", "bands_drift"],
                                  ["Stationary nonlinear rules", "Recurring changes in the rule"]):
        subset = [r for r in rows if r["stream"] == stream]
        seeds = sorted({r["seed"] for r in subset})
        for j, (selection_group, label, color) in enumerate(categories):
            selected = [r for r in subset if r["selection_group"] == selection_group]
            if not selected:
                continue
            values = np.array([r["evaluation"]["mse"] for r in selected])
            se = values.std(ddof=1)/np.sqrt(len(values)) if len(values) > 1 else 0.
            ax.bar(j, values.mean(), color=color, width=.65, label=label, yerr=se,
                   capsize=3, error_kw={"linewidth": 1})
            selected_records += [dict(stream=stream, seed=r["seed"], category=label,
                                      specification=r["specification"], brier=r["evaluation"]["mse"])
                                 for r in selected]
        ax.set_title(title, fontsize=12)
        ax.set_xticks([])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Evaluation Brier loss (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(output / "nonlinear_drift_comparison.png", dpi=180)
    plt.close(fig)
    write_json(output / "nonlinear_drift_plot_choices.json", selected_records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("experiments/out/trees"))
    parser.add_argument("--out", type=Path, default=Path("experiments/out/trees/report"))
    args = parser.parse_args()
    report(args.root, args.out)
