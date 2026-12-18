"""Fixed-model mechanism plots, with seed standard-error bands."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path("experiments/out/mechanisms")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True)
    styles = [("defensive", "Defensive Booster", "#087e8b"),
              ("multiaccuracy_only", "Multiaccuracy-only ablation", "#c95724"),
              ("ogb_N=20", "OGB (20 learners)", "#4664ad"),
              ("logistic", "Logistic control", "#555555")]
    for ax, name, title in zip(axes.flat, ["majority", "probabilities", "coins"],
                               ["Deterministic majority", "Stochastic span probabilities", "Fair-coin labels"]):
        for method, label, color in styles:
            curves = []
            for directory in sorted((root/"finite_v2").glob(f"{name}_seed*")):
                for path in (directory/"evaluation").glob("*.json"):
                    row = json.loads(path.read_text())
                    if row["group"] != method:
                        continue
                    with np.load(path.with_suffix(".npz")) as data:
                        loss = ((data["scores"]-data["y"])/2)**2
                    t = np.arange(200, len(loss)+1, 200)
                    curves.append((np.cumsum(loss)/np.arange(1, len(loss)+1))[t-1])
            array = np.array(curves)
            mean = array.mean(axis=0)
            se = array.std(axis=0, ddof=1)/np.sqrt(len(array))
            ax.plot(t, mean, color=color, label=label, linewidth=1.8)
            ax.fill_between(t, mean-se, mean+se, color=color, alpha=.15)
        ax.set(title=title, xlabel="Round", ylabel="Cumulative mean Brier loss")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.16)
    ax = axes[1, 1]
    for method, color, label in [("defensive_hard", "#c95724", "Heuristic hard tree (5 seeds)"),
                                  ("finite", "#087e8b", "Finite-class oracle (5 seeds)")]:
        curves = []
        if method == "finite":
            paths = list((root/"finite_v2").glob("majority_seed*/evaluation/defensive_*.json"))
        else:
            paths = list((root/"tree_regret").glob("seed*_defensive_hard.json"))
        for path in sorted(paths):
            d = json.loads(path.read_text())["diagnostics"]
            t = np.array(d["t"])
            take = t <= 15000
            curves.append(np.array(d["oracle_regret_over_sqrt"])[take])
            times = t[take]
        a = np.array(curves)
        m, se = a.mean(axis=0), a.std(axis=0, ddof=1)/np.sqrt(len(a))
        ax.plot(times, m, color=color, label=label, linewidth=1.8)
        ax.fill_between(times, m-se, m+se, color=color, alpha=.15)
    ax.set(title="Oracle regret on stationary majority", xlabel="Round",
           ylabel=r"Planted-rule regret / $(1+\sqrt{S_t})$")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.16)
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("What the oracle and scalar learners contribute", fontsize=15)
    fig.savefig(root/"report"/"mechanism_summary.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
