"""Rebuild all ICLR paper figures and tables from saved or recomputed results.

Run from the repository root with python iclr2027/render_revision.py.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments.plot_turnover import curves as raw_curves
from experiments.plot_followup import band

OUT = REPO / "iclr2027/figures/final"
REFERENCE = REPO / "iclr2027/reference"
INPUTS = {}
VALUES = {}
COLORS = {"db": "#137d80", "basic": "#424242", "ogb": "#c76a24",
          "logistic": "#8a4e9c", "squared": "#3d69ad"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "legend.fontsize": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def read_json(path):
    path = Path(path)
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def curves(rows, group, **kwargs):
    for row in rows:
        if row["group"] == group and row["rounds"] == 30000:
            path = Path(row["source"]).with_suffix(".npz")
            INPUTS[str(path)] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    return raw_curves(rows, group, root=ROOT, **kwargs)


def summary(rows, key):
    if len(rows) != 5 or len({r["seed"] for r in rows}) != 5:
        raise ValueError("Expected exactly five distinct seeds")
    values = np.array([key(row) for row in rows])
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(5))


def displayed_mean(mean, se=None, digits=4):
    if se is not None and max(mean, se) < 10**(-digits):
        return f"<{10**(-digits):.{digits}f}"
    return f"{mean:.{digits}f}"


def cell(mean, se=None, digits=4, *, bold=False):
    shown = displayed_mean(mean, se, digits)
    suffix = "" if se is None or shown.startswith("<") else rf"\pm{se:.{digits}f}"
    if bold:
        shown = rf"\boldsymbol{{{shown}}}"
    return f"${shown}{suffix}$"


def score_rows(rows, *, highlight=False):
    # Rank the displayed means, not unrounded differences hidden from the reader.
    def rank(estimate):
        shown = displayed_mean(*estimate)
        return (float(shown.lstrip("<")), not shown.startswith("<"))

    best = [min(map(rank, column)) for column in zip(*(values for _, values in rows))]
    return [[label, *[cell(*v, bold=highlight and rank(v) == b) for v, b in zip(values, best)]]
            for label, values in rows]


def table(name, header, rows, spec, *, separator=None):
    text = [r"\begin{tabular}{" + spec + "}", r"\hline",
            " & ".join(header) + r" \\", r"\hline"]
    for index, row in enumerate(rows):
        if separator == index:
            text.append(r"\hline")
        text.append(" & ".join(row) + r" \\")
    text += [r"\hline", r"\end{tabular}"]
    (OUT / (name + ".tex")).write_text("\n".join(text) + "\n")


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(OUT / (name + ".png"), dpi=180)
    plt.close(fig)


def mixed_classifier_scores():
    path = REPORT.parent / "mixed_classifiers" / "seed_metrics.csv"
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open() as f:
        return [r for r in csv.DictReader(f) if r["phase"] == "test"]


def mixed_classification():
    from experiments.report_mixed_classifiers import plot
    folder = REPORT.parent / "mixed_classifiers"
    rows = mixed_classifier_scores()
    labels = ["Basic DB", "Adaptive DB", "OGB-100", "Adaptive OGB-100",
              "OSBoost-100", "Online BBM-100", "AdaBoost.OL-100", "Logistic"]
    lines = []
    for label in labels:
        per_method = [r for r in rows if r["method"] == label]
        brier = [summary([r for r in per_method if r["T"] == t], lambda r: float(r["mse"]))
                 for t in ["18000", "30000"]]
        errors = [summary([r for r in per_method if r["T"] == "30000"], lambda r: float(r[k]))[0]
                  for k in ["classification_error", "randomized_error"]]
        lines.append((label, brier + [(value,) for value in errors]))
    table("mixed_classifier_table", ["Method", "Brier ($18{,}000$)", "Brier ($30{,}000$)",
                                     "Threshold error", "Randomized error"], score_rows(lines, highlight=True), "lrrrr")
    plot(read_json(folder/"recovery_curves.json"), OUT)


def mixed(rows):
    methods = [("defensive", "Basic DB", "basic"),
               ("adaptive_defensive", "Adaptive DB", "db"),
               ("dyadic_ogb_N100", "Adaptive OGB-100", "ogb"),
               ("dyadic_logistic", "Adaptive logistic", "logistic")]
    fig, ax = plt.subplots(figsize=(6.25, 3.75), layout="constrained")
    for group, label, color in methods:
        times, values = curves(rows, group, width=500)
        band(ax, times, values, COLORS[color], label)
    for lo, hi, level, label in [(12437, 17891, 0, "Learnable majority"),
                                (17891, 23513, .22, "Noisy probabilities"),
                                (23513, 30000, .25, "Fair coins")]:
        ax.axvline(lo, color=".75", lw=.7)
        ax.plot([lo, hi], [level, level], ":", color="black", lw=1)
        ax.text((lo+hi)/2, 1.02, label, transform=ax.get_xaxis_transform(),
                ha="center", fontsize=10)
    ax.set(xlim=(12437, 30000), ylim=(-.005, .33), ylabel="500-round Brier loss",
           xlabel="Round")
    ax.tick_params(labelsize=10)
    ax.set_xticks([14000, 18000, 22000, 26000, 30000])
    ax.set_xlabel("Round", fontsize=11)
    ax.set_ylabel("500-round Brier loss", fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2,
               frameon=False, fontsize=10)
    ax.grid(axis="y", alpha=.15)
    save(fig, "mixed")

    mixed_timing_table(rows)
    mixed_diagnostics(rows)


def mixed_timing_table(rows):
    bench = read_json(REPORT.parent / "mixed_classifiers" / "timing.json")
    assert (bench["rounds"], bench["seed"], bench["repeats"]) == (30000, 10, 3)
    assert bench["classification_implementation"] == "batched finite Hedge"
    times = {r["group"]: r for r in bench["comparison_results"]}
    names = [("defensive", "Basic DB"), ("adaptive_defensive", "Adaptive DB"),
             ("ogb_N20", "OGB-20"), ("ogb_N100", "OGB-100"),
             ("dyadic_ogb_N20", "Adaptive OGB-20"),
             ("dyadic_ogb_N100", "Adaptive OGB-100"),
             ("logistic", "Logistic"), ("dyadic_logistic", "Adaptive logistic"),
             ("dyadic_squared", "Adaptive squared")]
    lines = []
    for group, label in names:
        stats = [summary([r for r in rows if r["group"] == group and r["rounds"] == t],
                         lambda r: r["test"]["mse"]) for t in [18000, 30000]]
        VALUES[group] = {"T18000": stats[0], "T30000": stats[1]}
        timing = times[group]
        lines.append([label, cell(*stats[0]), cell(*stats[1]),
                      f"{timing['microseconds_per_round']:.1f}",
                      f"{max(timing['final_state_bytes'])/1024:.1f}"])
    classification = {r["group"]: r for r in bench["results"]}
    scores = mixed_classifier_scores()
    for family, label in [("osboost", "OSBoost-100"), ("bbm", "Online BBM-100"),
                          ("adaboost_ol", "AdaBoost.OL-100")]:
        timing = classification[family]
        assert timing["specification"]["N"] == 100 and len(timing["seconds"]) == 3
        stats = [summary([r for r in scores if r["method"] == label and r["T"] == t],
                         lambda r: float(r["mse"])) for t in ["18000", "30000"]]
        lines.append([label, *[cell(*s) for s in stats],
                      f"{timing['microseconds_per_round']:.1f}",
                      f"{max(timing['final_state_bytes'])/1024:.1f}"])
    table("mixed_table", ["Method", "$T=18{,}000$", "$T=30{,}000$",
                          r"$\mu$s/round", "State (KiB)"], lines, "lrrrr")


def mixed_diagnostics(rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.65), layout="constrained")
    local = read_json(REPORT / "mixed.json")
    for group, label, color in [("adaptive_defensive", "Adaptive DB", "db"),
                                 ("defensive", "Basic DB", "basic")]:
        selected = sorted([r for r in local if r["group"] == group and r["rounds"] == 30000],
                          key=lambda r: r["seed"])
        windows = [[w for w in r["windows"] if w["start"] >= r["validation_end"]] for r in selected]
        for ax, metric in zip(axes, ["density", "edge"]):
            band(ax, [w["end"] for w in windows[0]],
                 [[np.nan if w[metric] is None else w[metric] for w in ww] for ww in windows],
                 COLORS[color], label)
    for ax, title in zip(axes, ["Mistake-weight density", "Weak-class edge under the weights"]):
        ax.set(title=title, xlabel="Round", xlim=(12437, 30000), ylim=(0, .65))
        for t in [17891, 23513]:
            ax.axvline(t, color=".7", lw=.8)
        ax.grid(axis="y", alpha=.15)
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(frameon=False)
    save(fig, "local_witnesses")

    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.65), sharey=True, layout="constrained")
    for ax, suffix, event, title in zip(axes, ["original", "shifted"], [16385, 15361],
                                      ["Original interval calendar", "Shifted interval calendar"]):
        for group, label, color in [("adaptive_defensive_"+suffix, "Adaptive DB", "db"),
                                    ("dyadic_logistic_"+suffix, "Adaptive logistic", "logistic"),
                                    ("defensive", "Basic DB", "basic")]:
            times, values = curves(rows, group, width=250, end=17891)
            band(ax, times, values, COLORS[color], label)
        ax.axvline(event, color=".4", ls=":", lw=1)
        ax.set(title=title, xlabel="Round", xlim=(12437, 17891), ylim=(0, .27))
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("250-round Brier loss")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "turnover")


def stationary():
    rows = read_json(REPORT / "all_finite.json")
    rates = read_json(REPORT / "ogb_rates.json")
    streams = [("majority", "Three-rule majority"), ("probabilities", "Noisy probabilities"),
               ("coins", "Fair coins"), ("binary_aggregation", "100-rule vote")]
    methods = [("defensive", "DB"), ("multiaccuracy_only", "Multiaccuracy only"),
               ("logistic", "Logistic"), ("squared", "Squared"), ("ogb_N=20", "OGB-20")]
    estimates = [(label, [summary([r for r in rows if r["stream"] == stream and r["group"] == group],
                                  lambda r: r["evaluation"]["mse"]) for stream, _ in streams])
                 for group, label in methods]
    estimates.append(("OGB-100 (fixed)", [summary(
        [r for r in rates if r["stream"] == stream
         and r["specification"]["N"] == 100 and r["default_rate"]],
        lambda r: r["evaluation"]["mse"]) for stream, _ in streams]))
    table("finite_table", ["Method"]+[label for _, label in streams[:3]],
          score_rows([(label, v[:3]) for label, v in estimates]), "lrrr")
    table("finite_full_table", ["Method"]+[label for _, label in streams], score_rows(estimates), "lrrrr")
    fig, axes = plt.subplots(2, 2, figsize=(6.25, 4.7), layout="constrained")
    for ax, (stream, label) in zip(axes.flat, streams):
        for group, legend, color in [("ogb", "OGB, tuned step size", "#c76a24"),
                                      ("osboost", "OSBoost", "#4363a6"),
                                      ("bbm", "Online BBM", "#98568d"),
                                      ("adaboost_ol", "AdaBoost.OL", "#a04447")]:
            stats = [summary([r for r in rows if r["stream"] == stream and r["group"] == f"{group}_N={n}"],
                             lambda r: r["evaluation"]["mse"]) for n in [5, 20, 100]]
            ax.errorbar([0, 1, 2], [v[0] for v in stats], yerr=[v[1] for v in stats],
                        color=color, label=legend, marker="o", ms=3, lw=1.1, capsize=2)
        default = [summary([r for r in rates if r["stream"] == stream and r["specification"]["N"] == n
                            and r["default_rate"]], lambda r: r["evaluation"]["mse"]) for n in [5, 20, 100]]
        ax.plot([0, 1, 2], [v[0] for v in default], "s--", color=COLORS["ogb"], ms=3,
                lw=1.1, label="OGB, default step size")
        for group, legend, color in [("defensive", "DB", COLORS["db"]), ("logistic", "Logistic", ".4")]:
            mean, _ = summary([r for r in rows if r["stream"] == stream and r["group"] == group],
                              lambda r: r["evaluation"]["mse"])
            ax.axhline(mean, color=color, ls=":" if group == "logistic" else "--", label=legend)
        ax.set(title=label, ylabel="Test Brier", xlabel="Ensemble stages", ylim=(-.005, None))
        ax.set_xticks([0, 1, 2], ["5", "20", "100"])
        ax.grid(axis="y", alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "counts")


def threshold_table(records):
    """Compare boosters and direct predictors on the same two rule dictionaries."""
    methods = [
        ("Defensive Booster", "Defensive Booster"),
        ("OGB (N=100)", "Online gradient boosting"),
        ("OSBoost (N=100)", "OSBoost"),
        ("Online BBM (N=100)", "Online BBM"),
        ("AdaBoost.OL (N=100)", "AdaBoost.OL"),
        ("Norm-tuned squared OGD", "Online linear regression (squared loss)"),
        ("Online logistic", "Online logistic regression"),
    ]
    rows = [[label] for _, label in methods]
    n_boosters = 5
    for stream in ("real_moa_electricity", "real_uci_occupancy"):
        scores = []
        for i, (method, _) in enumerate(methods):
            run = "stumps_v1" if i < n_boosters else "stump_controls_v1"
            score, = (float(r["mse"]) for r in records
                      if (r["run"], r["stream"], r["method"]) == (run, stream, method))
            scores.append(score)
        for i, value in enumerate(scores):
            shown = f"{value:.5f}".removeprefix("0")
            if value == min(scores):
                shown = rf"\boldsymbol{{{shown}}}"
            elif i < n_boosters and value == min(scores[:n_boosters]):
                shown = rf"\underline{{{shown}}}"
            rows[i].append(f"${shown}$")
    table("threshold_table", ["Method", "Electricity", "Occupancy"], rows, "lrr",
          separator=n_boosters)


def real_data():
    path = ROOT / "experiments/out/revision/report/summary.csv"
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open() as f:
        records = list(csv.DictReader(f))
    threshold_table(records)
    rows = [r for r in records if r["run"] == "controls_v2"]
    methods = ["Defensive Booster", "Online logistic", "Norm-tuned squared OGD", "Online ridge", "VAW"]
    streams = [("real_bank_marketing", "Bank"), ("real_moa_electricity", "Electricity"),
               ("real_moa_airlines", "Airlines"), ("real_uci_occupancy", "Occupancy")]
    lines = []
    for stream, label in streams:
        line = [label]
        for method in methods:
            selected = [r for r in rows if r["stream"] == stream and r["method"] == method]
            assert len(selected) == 1
            line.append(cell(float(selected[0]["mse"])))
        lines.append(line)
    table("real_table", ["Stream", "DB", "Logistic", "Squared", "Ridge", "VAW"], lines, "lrrrrr")
    regressions = [("regression_appliances_energy", "Appliance energy"),
                   ("regression_bike_demand", "Bike demand"),
                   ("regression_interstate_traffic", "Interstate traffic")]
    lines = []
    for stream, label in regressions:
        lines.append([label] + [cell(float(next(r["mse"] for r in rows if r["stream"] == stream and r["method"] == m)),
                                     digits=6) for m in [methods[0], methods[2], methods[3], methods[4]]])
    table("regression_table", ["Stream", "DB", "Squared", "Ridge", "VAW"], lines, "lrrrr")

    block_lines = []
    fig, axes = plt.subplots(2, 4, figsize=(6.25, 3.9), layout="constrained")
    for j, (stream, label) in enumerate(streams):
        directory = ROOT / "experiments/out/revision/controls_v2" / stream / "evaluation"
        ax = axes[0, j]
        ax.plot([0, 1], [0, 1], ":", color=".6")
        selected_blocks = {}
        for family, name, color in [("defensive", "DB", "db"), ("logistic", "Logistic", "logistic"),
                                    ("squared_ogd", "Squared", "squared")]:
            candidates = [read_json(p) for p in sorted(directory.glob(f"{family}_*.json"))]
            row = min(candidates, key=lambda r: (r["validation"]["mse"], r["id"]))
            selected_blocks[name] = row["chronological_blocks"]
            occupied = [b for b in row["diagnostics"]["reliability"] if b["count"]]
            ax.plot([b["mean_prediction"] for b in occupied], [b["positive_fraction"] for b in occupied],
                    "o-", ms=2.5, lw=1, color=COLORS[color], label=name)
            axes[1, j].plot([b["mean_prediction"] for b in occupied], [b["count"] for b in occupied],
                           "o-", ms=2.5, lw=1, color=COLORS[color])
        for name in ["Logistic", "Squared"]:
            base, comparison = selected_blocks["DB"], selected_blocks[name]
            assert len(base) == len(comparison) == 10
            assert [(b["start"], b["end"]) for b in base] == [
                (b["start"], b["end"]) for b in comparison]
            differences = np.array([b["mse"]-a["mse"] for a, b in zip(base, comparison)])
            block_lines.append([label, name, f"${np.median(differences):+.4f}$",
                                f"$[{differences.min():+.4f}, {differences.max():+.4f}]$",
                                str(int(np.sum(differences < 0)))])
        ax.set(title=label, xlim=(0, 1), ylim=(0, 1))
        axes[1, j].set(xlim=(0, 1), xlabel="Mean forecast", yscale="log")
    axes[0, 0].set_ylabel("Positive fraction")
    axes[1, 0].set_ylabel("Bin count (log)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "reliability")
    table("real_blocks_table", ["Stream", "Comparator", "Median difference",
                               "Range", "Lower-loss blocks"], block_lines, "lllrr")


def main():
    global ROOT, REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path,
                        help="Read a new training workspace instead of the saved results")
    args = parser.parse_args()
    ROOT = args.workdir.resolve() if args.workdir else (REFERENCE if REFERENCE.is_dir() else REPO)
    REPORT = ROOT / "experiments/out/mechanisms/report"
    OUT.mkdir(parents=True, exist_ok=True)
    mixed(read_json(REPORT / "turnover.json"))
    stationary()
    real_data()
    mixed_classification()
    (OUT / "provenance.json").write_text(json.dumps({"inputs_sha256": INPUTS, "reported_values": VALUES},
                                                  indent=2, sort_keys=True) + "\n")
    print(f"ICLR figures and tables in {OUT}")


if __name__ == "__main__":
    main()
