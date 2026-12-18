"""Summarize all completed review runs without selecting by test performance."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


NAMES = {
    "defensive": "Defensive Booster", "unboosted": "Unboosted regression",
    "ridge": "Online ridge", "vaw": "VAW", "logistic": "Online logistic",
    "squared_ogd": "Norm-tuned squared OGD", "ogb": "OGB",
    "bbm": "Online BBM", "adaboost_ol": "AdaBoost.OL", "osboost": "OSBoost",
}
COLORS = {
    "defensive": "#1672b8", "unboosted": "#898989", "ridge": "#3b9367",
    "vaw": "#8b709e", "logistic": "#c17924", "squared_ogd": "#51a9a2",
    "ogb": "#cd4e4e", "bbm": "#353535", "adaboost_ol": "#ac8f22",
    "osboost": "#9d5f64",
}
TITLES = {
    "real_bank_marketing": "Bank Marketing", "real_moa_electricity": "Electricity",
    "real_moa_airlines": "Airlines", "real_uci_occupancy": "Occupancy",
    "regression_appliances_energy": "Appliance energy", "regression_bike_demand": "Bike demand",
    "regression_interstate_traffic": "Interstate traffic",
}


def temporal_reliability(scores: np.ndarray, y: np.ndarray, start: int) -> list[dict]:
    from .run_revision import reliability_bins

    return [{"start": int(indices[0]), "end": int(indices[-1]) + 1,
             "bins": reliability_bins(scores[indices], y[indices])}
            for indices in np.array_split(np.arange(start, len(y)), 4)]


def simple_temporal_controls(y: np.ndarray, start: int, binary: bool) -> dict:
    from .run_revision import metrics

    previous = np.concatenate(([0.0], y[:-1]))
    past_mean = np.concatenate(([0.0], np.cumsum(y)[:-1] / np.arange(1, len(y))))
    return {name: metrics(scores[start:], y[start:], binary)
            for name, scores in (("Previous outcome", previous), ("Mean of past outcomes", past_mean))}


def label(row: dict) -> str:
    spec = row["specification"]
    result = NAMES[spec["family"]]
    return f"{result} (N={spec['N']})" if "N" in spec else result


def read_results(root: Path) -> list[dict]:
    rows = []
    for path in sorted((root / "evaluation").glob("*.json")):
        row = json.loads(path.read_text())
        row["trace_path"] = str(path.with_suffix(".npz"))
        rows.append(row)
    return rows


def family_representatives(rows: list[dict]) -> list[dict]:
    """For readable curves choose ensemble counts by validation, not test loss."""
    result = {}
    for row in rows:
        family = row["specification"]["family"]
        key = (row["validation"]["mse"], row["id"])
        if family not in result or key < result[family][0]:
            result[family] = (key, row)
    return [result[family][1] for family in NAMES if family in result]


def plot_results(root: Path, rows: list[dict], manifest: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output.mkdir(parents=True, exist_ok=True)
    representatives = family_representatives(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for row in representatives:
        family = row["specification"]["family"]
        with np.load(row["trace_path"]) as trace:
            start = int(trace["validation_end"])
            losses = (0.5 * (trace["scores"][start:] - trace["y"][start:])) ** 2
            rounds = np.arange(1, len(losses) + 1)
            stride = max(1, len(rounds) // 1500)
            axes[0].plot(rounds[::stride], (np.cumsum(losses) / rounds)[::stride],
                         label=label(row), color=COLORS[family], linewidth=1.6)
    count_markers = {1: "o", 5: "s", 20: "^", 100: "D"}
    ensemble_counts = set()
    for family in NAMES:
        subset = [r for r in rows if r["specification"]["family"] == family]
        subset.sort(key=lambda r: r["evaluation_microseconds_per_round"])
        if not subset:
            continue
        axes[1].plot([r["evaluation_microseconds_per_round"] for r in subset],
                     [r["evaluation"]["mse"] for r in subset], "-",
                     color=COLORS[family], label=NAMES[family])
        for row in subset:
            count = row["specification"].get("N")
            if count is not None:
                ensemble_counts.add(count)
            axes[1].scatter(row["evaluation_microseconds_per_round"], row["evaluation"]["mse"],
                            marker=count_markers.get(count, "*"), color=COLORS[family],
                            s=40 if count else 70, zorder=3)
    axes[0].set(xlabel="Evaluation rounds", ylabel="Cumulative Brier / MSE",
                title="Counts and parameters selected on earlier validation")
    axes[1].set(xlabel="Prediction/update microseconds per round (log scale)",
                ylabel="Evaluation Brier / MSE", title="All evaluated ensemble sizes")
    axes[1].set_xscale("log")
    if ensemble_counts:
        axes[1].legend(handles=[Line2D([0], [0], linestyle="none", marker=count_markers.get(n, "*"),
                                      color="0.35", label=str(n)) for n in sorted(ensemble_counts)],
                       title="Ensemble size", ncol=2, fontsize=8, title_fontsize=8, loc="best")
    for ax in axes:
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    representation = "decision stumps" if manifest["weak_type"] == "finite" else "linear weak class"
    fig.suptitle(TITLES.get(manifest["name"], manifest["name"]) + " / " + representation, fontsize=12)
    fig.tight_layout(rect=(0, 0.18, 1, 0.94))
    fig.savefig(output / "loss_runtime.png", dpi=180)
    plt.close(fig)

    if manifest["binary"]:
        temporal = {}
        for row in representatives:
            with np.load(row["trace_path"]) as trace:
                temporal[label(row)] = temporal_reliability(
                    trace["scores"], trace["y"], int(trace["validation_end"]))
        (output / "temporal_reliability.json").write_text(json.dumps(temporal, indent=2) + "\n")
        # All selected methods appear; no ranking-based choice of forecasters.
        fig, axes = plt.subplots(2, len(representatives),
                                 figsize=(max(8, 2.3 * len(representatives)), 5), squeeze=False)
        for j, row in enumerate(representatives):
            bins = row["diagnostics"]["reliability"]
            occupied = [b for b in bins if b["count"]]
            ax = axes[0, j]
            ax.plot([0, 1], [0, 1], "--", color="0.6", linewidth=1)
            ax.plot([b["mean_prediction"] for b in occupied],
                    [b["positive_fraction"] for b in occupied], "o-",
                    color=COLORS[row["specification"]["family"]], markersize=4)
            ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
            panel_title = label(row).replace(" (N=", "\n(N=")
            if row["specification"]["family"] == "squared_ogd":
                panel_title = "Squared OGD\n(norm tuned)"
            ax.set_title(panel_title, fontsize=9)
            ax.set_xlabel("Mean forecast")
            ax.grid(alpha=0.2)
            axes[1, j].bar((np.arange(10) + 0.5) / 10,
                            [b["count"] for b in bins], width=0.085,
                            color=COLORS[row["specification"]["family"]])
            axes[1, j].set(xlabel="Forecast bin", xlim=(0, 1))
        axes[0, 0].set_ylabel("Observed positive fraction")
        axes[1, 0].set_ylabel("Observations")
        fig.suptitle("Evaluation reliability and bin counts (descriptive, not confidence intervals)")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(output / "reliability.png", dpi=160)
        plt.close(fig)


def common_tail_report(roots: list[Path], output: Path) -> None:
    """Align protocol variants on identical data and the same scored rounds."""
    groups = {}
    for run_root in roots:
        for path in run_root.glob("*/manifest.json"):
            manifest = json.loads(path.read_text())
            key = (manifest["name"], manifest["data_sha256"])
            groups.setdefault(key, []).append((run_root.name, manifest, read_results(path.parent)))
    lines = ["# Common-tail comparison of exploratory protocols", "",
             "Only runs with identical data hashes are combined. Every method was selected "
             "using its own earlier validation segment, not this common tail. Expanded grids "
             "and validation-boundary variants are all retained rather than selecting a "
             "winning protocol. These are exploratory comparisons on previously studied data.", ""]
    for (stream, _), protocols in sorted(groups.items()):
        if len(protocols) < 2:
            continue
        start = max(manifest["validation_end"] for _, manifest, _ in protocols)
        lines.extend([f"## {stream}: rounds {start + 1} onward", "",
                      "| Protocol | Method | Parameters | Common-tail MSE |",
                      "| --- | --- | --- | ---: |"])
        for protocol, manifest, rows in protocols:
            for row in sorted(rows, key=lambda r: r["selection_group"]):
                with np.load(row["trace_path"]) as trace:
                    loss = float(np.mean((0.5 * (trace["scores"][start:] - trace["y"][start:])) ** 2))
                lines.append(f"| {protocol} | {label(row)} | "
                             f"`{json.dumps(row['specification'], sort_keys=True)}` | {loss:.6f} |")
        lines.append("")
    (output / "COMMON_TAIL.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.out / ".mplconfig"))
    os.environ.setdefault("XDG_CACHE_HOME", str(args.out / ".cache"))
    all_rows = []
    lines = ["# Review experiments: completed results", "",
             "Exploratory results. Parameters are selected on an earlier chronological "
             "validation segment, then evaluated with continued learning on the remaining stream. "
             "The initialization and validation boundaries are given separately for every run. "
             "All attempted validation configurations remain in each run directory. "
             "No iid error bars are attached to deterministic chronological streams. "
             "Timings are preliminary and exclude loading and offline diagnostics.", ""]
    for run_root in args.roots:
        for manifest_path in sorted(run_root.glob("*/manifest.json")):
            root = manifest_path.parent
            manifest = json.loads(manifest_path.read_text())
            rows = read_results(root)
            if not rows:
                continue
            selection = json.loads((root / "selection.json").read_text())
            incomplete = len(rows) != len(selection)
            slug = f"{run_root.name}_{root.name}"
            lines.extend([f"## {root.name} ({run_root.name})", "",
                          f"Rounds: {manifest['rounds']}; dimension: {manifest['dimension']}; "
                          f"initialization ends: {manifest['initialization_end']}; "
                          f"validation ends: {manifest['validation_end']}. "
                          f"Completed {len(rows)}/{len(selection)} selected runs.", "",
                          "| Method | Validation MSE | Evaluation MSE | Hard error | Randomized error | us/round |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"])
            defensive = next((r for r in rows if r["specification"]["family"] == "defensive"), None)
            for row in sorted(rows, key=lambda r: r["selection_group"]):
                evaluation = row["evaluation"]
                hard = f"{evaluation['classification_error']:.5f}" if "classification_error" in evaluation else "n/a"
                randomized = f"{evaluation['randomized_error']:.5f}" if "randomized_error" in evaluation else "n/a"
                lines.append(f"| {label(row)} | {row['validation']['mse']:.6f} | "
                             f"{evaluation['mse']:.6f} | {hard} | {randomized} | "
                             f"{row['evaluation_microseconds_per_round']:.1f} |")
                paired = {}
                if defensive:
                    delta = [block["mse"] - base["mse"]
                             for block, base in zip(row["chronological_blocks"], defensive["chronological_blocks"])]
                    paired = {"block_mse_difference_vs_defensive_min": min(delta),
                              "block_mse_difference_vs_defensive_max": max(delta),
                              "blocks_better_than_defensive": sum(d < 0 for d in delta)}
                all_rows.append({"run": run_root.name, "stream": root.name,
                                 "method": label(row), "specification": json.dumps(row["specification"], sort_keys=True),
                                 "validation_mse": row["validation"]["mse"], **evaluation,
                                 "microseconds_per_round": row["evaluation_microseconds_per_round"], **paired})
            lines.extend(["", "### Selected configurations", ""])
            for row in rows:
                lines.append(f"- {label(row)}: `{json.dumps(row['specification'], sort_keys=True)}`")
            if defensive:
                lines.extend(["", "### Defensive root diagnostics", "",
                              "```json", json.dumps(defensive["diagnostics"]["root"], indent=2), "```", ""])
            with np.load(rows[0]["trace_path"]) as trace:
                temporal_controls = simple_temporal_controls(
                    trace["y"], int(trace["validation_end"]), manifest["binary"])
            lines.extend(["### Simple temporal controls", "",
                          "These forecasts use only earlier outcomes, not context features. "
                          "The previous-outcome forecast is a hard prediction on binary streams. "
                          "Both start at 1/2 and have no fitted hyperparameters; runtimes are not benchmarked.", ""])
            for method, result in temporal_controls.items():
                lines.append(f"- {method}: evaluation MSE `{result['mse']:.6f}`.")
            lines.append("")
            (args.out / slug).mkdir(parents=True, exist_ok=True)
            (args.out / slug / "temporal_controls.json").write_text(json.dumps(temporal_controls, indent=2) + "\n")
            plot_results(root, rows, manifest, args.out / slug)
            lines.extend([f"![Loss and runtime]({slug}/loss_runtime.png)", ""])
            if manifest["binary"]:
                lines.extend([f"![Reliability]({slug}/reliability.png)", ""])
            if incomplete:
                lines.append("This table is incomplete; do not interpret it as a final comparison.\n")
    (args.out / "REPORT.md").write_text("\n".join(lines) + "\n")
    common_tail_report(args.roots, args.out)
    if all_rows:
        fields = sorted(set().union(*(row.keys() for row in all_rows)))
        with (args.out / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)
    print(args.out / "REPORT.md")


if __name__ == "__main__":
    main()
