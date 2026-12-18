"""Plots for the completed targeted checks, separate from submission assets."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot_followup import band


ROOT = Path("experiments/out/mechanisms/report")


def curves(rows, group, width=250, start=12437, end=30000, *, root=Path(".")):
    selected = sorted([r for r in rows if r["group"] == group and r["rounds"] == 30000], key=lambda r: r["seed"])
    if len(selected) != 5:
        raise ValueError(f"Need all five seeds: {group}")
    times = np.arange(start+width, end+1, 50)
    values = []
    for row in selected:
        with np.load(root / Path(row["source"]).with_suffix(".npz"), allow_pickle=False) as trace:
            losses = (trace["scores"]-trace["y"])**2/4
        cumulative = np.r_[0., np.cumsum(losses)]
        values.append((cumulative[times]-cumulative[times-width])/width)
    return times, values


def finish(ax):
    ax.grid(axis="y", alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Round (end of a 250-round window)")
    ax.set_ylabel("Brier loss")


def turnover(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    for ax, suffix, title, event in zip(axes, ["original", "shifted"],
                                      ["Original calendar: major turnover at 16,385", "Shifted calendar: major turnover at 15,361"],
                                      [16385, 15361]):
        for group, label, color in [("adaptive_defensive_"+suffix, "Adaptive DB", "#087e8b"),
                                    ("dyadic_logistic_"+suffix, "Adaptive logistic", "#98568d"),
                                    ("dyadic_squared_"+suffix, "Adaptive squared", "#4363a6"),
                                    ("defensive", "Basic DB", "#555555")]:
            times, values = curves(rows, group, end=17891)
            band(ax, times, values, color, label)
        ax.axvline(event, color="#777777", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(12437, 17891)
        ax.set_ylim(0, .27)
        finish(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Recovery within the new learnable phase", fontsize=13)
    fig.savefig(ROOT/"turnover_diagnostic.png", dpi=180)
    plt.close(fig)


def ensembles(rows):
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    for group, label, color in [("adaptive_defensive", "Adaptive DB", "#087e8b"),
                               ("defensive", "Basic DB", "#555555"),
                               ("dyadic_logistic", "Adaptive logistic", "#98568d"),
                               ("dyadic_ogb_N100", "Adaptive OGB, N=100", "#c47b27")]:
        times, values = curves(rows, group)
        band(ax, times, values, color, label)
    for lo, hi, level, title in [(12437, 17891, 0., "Learnable majority"),
                               (17891, 23513, .22, "Noisy probabilities"),
                               (23513, 30000, .25, "Fair coins")]:
        ax.axvline(lo, color="#bbbbbb", linewidth=.8)
        ax.plot([lo, hi], [level, level], color="black", linestyle=":", linewidth=1.2,
                label="Population Bayes Brier" if lo == 12437 else None)
        ax.text((lo+hi)/2, 1.02, title, transform=ax.get_xaxis_transform(), ha="center", fontsize=10)
    ax.set_xlim(12437, 30000)
    ax.set_ylim(0, .32)
    finish(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=2)
    fig.savefig(ROOT/"mixed_ensemble_comparison.png", dpi=180)
    plt.close(fig)


def resources(rows):
    path = ROOT/"turnover_timing.json"
    if not path.exists():
        return
    timings = json.loads(path.read_text())["results"]
    names = {"defensive": ("Basic DB", "#087e8b", (5, 8)),
             "adaptive_defensive": ("Adaptive DB", "#087e8b", (-20, -20)),
             "logistic": ("Logistic", "#98568d", (5, 8)),
             "dyadic_logistic": ("Adaptive logistic", "#98568d", (5, 8)),
             "dyadic_squared": ("Adaptive squared", "#4363a6", (5, 8)),
             "ogb_N20": ("OGB-20", "#c47b27", (5, 8)),
             "ogb_N100": ("OGB-100", "#c47b27", (5, 8)),
             "dyadic_ogb_N20": ("Adaptive OGB-20", "#9f4d24", (-20, 8)),
             "dyadic_ogb_N100": ("Adaptive OGB-100", "#9f4d24", (-105, 9))}
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for row in timings:
        group = row["group"].split("; ")[0]
        if group not in names:
            continue
        values = [r["test"]["mse"] for r in rows if r["rounds"] == 30000 and r["group"] == group]
        if len(values) != 5:
            raise ValueError("Incomplete accuracy sample")
        label, color, offset = names[group]
        x, y = row["microseconds_per_round"], float(np.mean(values))
        ax.errorbar(x, y, yerr=np.std(values, ddof=1)/np.sqrt(5), fmt="o", color=color,
                    markersize=5, capsize=3)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=9, color=color)
    ax.set_xscale("log")
    ax.set_xlim(3.5, 1600)
    ax.set_ylim(.164, .204)
    ax.set_xlabel("Measured microseconds per round (log scale)")
    ax.set_ylabel("Test Brier loss")
    ax.set_title("Accuracy and computation on the mixed stream", fontsize=13)
    ax.grid(alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT/"mixed_accuracy_runtime.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    rows = json.loads((ROOT/"turnover.json").read_text())
    turnover(rows)
    if not args.controls_only:
        ensembles(rows)
        resources(rows)


if __name__ == "__main__":
    main()
