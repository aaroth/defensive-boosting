"""Prespecified mixed-regime and learner-count plots from audited results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLES = [("adaptive_defensive", "Interval-adaptive DB", "#087e8b"),
          ("defensive", "Basic DB", "#666666"),
          ("dyadic_logistic", "Interval-adaptive logistic", "#98568d"),
          ("dyadic_squared", "Interval-adaptive squared", "#4363a6")]


def band(ax, times, values, color, label):
    array = np.array(values, dtype=float)
    count = np.isfinite(array).sum(axis=0)
    mean = np.divide(np.nansum(array, axis=0), count,
                     out=np.full(array.shape[1], np.nan), where=count > 0)
    squared = np.nansum((array-mean)**2, axis=0)
    se = np.sqrt(np.divide(squared, count*(count-1),
                          out=np.full(array.shape[1], np.nan), where=count > 1))
    ax.plot(times, mean, color=color, label=label, linewidth=1.7)
    ax.fill_between(times, mean-se, mean+se, color=color, alpha=.13, linewidth=0)


def mixed_plot(report):
    rows = json.loads((report/"mixed.json").read_text())
    rows = [r for r in rows if r["rounds"] == 30000]
    phases = rows[0]["phases"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.7), sharex=True, constrained_layout=True)
    for group, label, color in STYLES:
        selected = sorted([r for r in rows if r["group"] == group], key=lambda r: r["seed"])
        if len(selected) != 5:
            raise ValueError("five completed seeds required for every plotted method")
        for ax, metric in zip(axes, ["brier", "density", "edge"]):
            # Restrict to windows entirely within the held-out evaluation cycle.
            windows = [[w for w in r["windows"] if w["start"] >= r["validation_end"]] for r in selected]
            times = [w["end"] for w in windows[0]]
            values = [[np.nan if w[metric] is None else w[metric] for w in ww] for ww in windows]
            band(ax, times, values, color, label)
    names = {"majority": "Learnable majority", "probabilities": "Noisy probabilities", "coins": "Fair coins"}
    for phase, shade in zip(phases[3:], ["#e3f1ef", "#f3eeee", "#eaf0f6"]):
        for ax in axes:
            ax.axvspan(phase["start"], phase["end"], color=shade, alpha=.45, zorder=-10)
            ax.axvline(phase["start"], color="#aaaaaa", linewidth=.7)
        axes[0].text((phase["start"]+phase["end"])/2, 1.04, names[phase["regime"]],
                     transform=axes[0].get_xaxis_transform(), ha="center", fontsize=11)
    axes[0].set_ylabel("Brier loss")
    axes[1].set_ylabel("Mistake-weight density")
    axes[2].set_ylabel("Weak-class edge\non mistake weights")
    axes[2].set_xlabel("Round (end of a 1,000-round window)")
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
        ax.set_ylim(bottom=0)
        ax.set_xlim(phases[3]["start"], phases[-1]["end"])
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].set_ylim(0, 1.02)
    axes[2].text((phases[3]["start"]+phases[3]["end"])/2, .14,
                 "Small mistake mass:\nedge need not be small", ha="center", fontsize=9, color="#444444")
    for phase, level in zip(phases[3:], [0., .22, .25]):
        axes[0].plot([phase["start"], phase["end"]], [level, level], color="black",
                     linestyle=":", linewidth=1.)
    axes[0].legend(loc="lower right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("Adapting predictions and local hard-core witnesses", fontsize=15)
    fig.savefig(report/"mixed_regimes.png", dpi=180)
    plt.close(fig)


def count_plot(report):
    rows = json.loads((report/"all_finite.json").read_text())
    rates = json.loads((report/"ogb_rates.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), constrained_layout=True)
    methods = [("ogb", "OGB, prefix-selected", "#4363a6"), ("osboost", "OSBoost", "#c67828"),
               ("bbm", "Online BBM", "#98568d"), ("adaboost_ol", "AdaBoost.OL", "#a04447")]
    for ax, stream, title in zip(axes.flat, ["majority", "probabilities", "coins", "binary_aggregation"],
                                ["Band majority", "Stochastic span probabilities", "Fair coins", "Binary aggregation"]):
        for group, label, color in methods:
            arrays = [[r["evaluation"]["mse"] for r in rows if r["stream"] == stream and r["group"] == f"{group}_N={n}"]
                      for n in [5, 20, 100]]
            if any(len(a) != 5 for a in arrays):
                raise ValueError("count sweep incomplete")
            means = [np.mean(a) for a in arrays]
            se = [np.std(a, ddof=1)/np.sqrt(5) for a in arrays]
            ax.errorbar([0, 1, 2], means, yerr=se, color=color, marker="o", markersize=4,
                        linewidth=1.4, capsize=3, label=label)
        defaults = [[r["evaluation"]["mse"] for r in rates if r["stream"] == stream
                     and r["specification"]["N"] == n and r["default_rate"]] for n in [5, 20, 100]]
        if any(len(a) != 5 for a in defaults):
            raise ValueError("default-rate sweep incomplete")
        ax.errorbar([0, 1, 2], [np.mean(a) for a in defaults],
                    yerr=[np.std(a, ddof=1)/np.sqrt(5) for a in defaults], color="#4363a6",
                    linestyle="--", marker="s", markerfacecolor="white", markersize=4,
                    linewidth=1.3, capsize=3, label="OGB, fixed default")
        for group, label, color, ls in [("defensive", "DB (one oracle)", "#087e8b", "--"),
                                       ("logistic", "Direct logistic", "#666666", ":")]:
            values = [r["evaluation"]["mse"] for r in rows if r["stream"] == stream and r["group"] == group]
            ax.axhline(np.mean(values), color=color, linestyle=ls, linewidth=1.6, label=label)
        ax.set_xticks([0, 1, 2], ["5", "20", "100"])
        ax.set(title=title, ylabel="Test Brier loss", xlabel="Ensemble learners")
        ax.set_ylim(bottom=-.005)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, fontsize=9, ncol=3)
    fig.suptitle("Learner-count sensitivity with strong direct controls", fontsize=14)
    fig.savefig(report/"learner_count_sensitivity.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed-only", action="store_true")
    args = parser.parse_args()
    report = Path("experiments/out/mechanisms/report")
    mixed_plot(report)
    if not args.mixed_only:
        count_plot(report)


if __name__ == "__main__":
    main()
