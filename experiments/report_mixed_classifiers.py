"""Audit mixed classification trajectories and summarize paired seed comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .run_mixed_classifiers import ROOT, FAMILIES
from .run_revision import metrics, specification_id


def old_traces(root, name):
    original = root / "mixed_v1" / name / "evaluation"
    for label, prefix in [("Basic DB", "defensive"), ("Adaptive DB", "adaptive_defensive"),
                          ("Logistic", "logistic")]:
        path, = original.glob(prefix + "_*.npz")
        yield label, path, None
    folder = root / "turnover_ensembles" / name
    chosen = json.loads((folder / "selection.json").read_text())["selected"]
    for prefix, label in [("ogb", "OGB"), ("dyadic_ogb", "Adaptive OGB")]:
        for n in [20, 100]:
            path = folder/"evaluation"/(chosen[f"{prefix}_N{n}"]["id"]+".npz")
            yield f"{label}-{n}", path, None


def build_report(root, runs):
    rows, curves = [], {}
    for t in [18000, 30000]:
        for seed in range(10, 15):
            name = f"mixed_T{t}_seed{seed}"
            manifest = json.loads((root/"mixed_v1"/name/"manifest.json").read_text())
            meta = manifest["metadata"]
            vs, split = meta["initialization_end"], meta["validation_end"]
            phases = meta["phases"][3:]
            intervals = [("test", split, t),
                         ("majority_first500", split, split+500),
                         ("majority_last500", phases[0]["end"]-500, phases[0]["end"])]
            intervals.extend((p["regime"], p["start"], p["end"]) for p in phases)
            sources = list(old_traces(root, name))
            for n in [20, 100]:
                for fam, pretty in zip(FAMILIES, ["OSBoost", "Online BBM", "AdaBoost.OL"]):
                    folder = runs/name/f"{fam}_{n}"
                    saved = json.loads((folder/"result.json").read_text())
                    chosen = min(saved["validation"], key=lambda v: (
                        v["metrics"]["mse"], specification_id(v["spec"])))
                    assert saved["selected"] == chosen["spec"]
                    assert saved["data_sha256"] == manifest["data_sha256"]
                    sources.append((f"{pretty}-{n}", folder/"trace.npz", saved))
            labels = None
            for method, path, saved in sources:
                with np.load(path) as data:
                    scores, y = data["scores"], data["y"]
                assert scores.shape == y.shape == (t,)
                if labels is None:
                    labels = y
                np.testing.assert_array_equal(labels, y)
                if saved:
                    choice, = [v for v in saved["validation"] if v["spec"] == saved["selected"]]
                    assert metrics(scores[vs:split], y[vs:split], True) == choice["metrics"]
                for phase, lo, hi in intervals:
                    vals = metrics(scores[lo:hi], y[lo:hi], True)
                    if saved and phase in saved["phases"]:
                        assert vals == saved["phases"][phase]
                    if saved and phase == "test":
                        assert vals == saved["evaluation"]
                    rows.append(dict(T=t, seed=seed, method=method, phase=phase, **vals))
                if t == 30000 and method in ["Basic DB", "Adaptive DB", "OSBoost-100",
                                              "Online BBM-100", "AdaBoost.OL-100"]:
                    series = np.array([((scores-y)/2)**2, (scores >= 0) != (y >= 0)])
                    sums = np.pad(series[:, split:].cumsum(axis=1), ((0, 0), (1, 0)))
                    curves.setdefault(method, []).append((sums[:, 500:]-sums[:, :-500])[:, ::25]/500)
    return rows, curves


def summarize(rows, out):
    with (out/"seed_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for row in rows:
        key = (row["T"], row["method"], row["phase"])
        summary.setdefault(key, []).append(row)
    lines = ["# Mixed-stream classification boosters", "",
             "Lower is better. Test is the entire second cycle, not an unweighted mean of its phases. "
             "Each cell is the mean over the same five seeds; SE is the sample SD divided by sqrt(5). "
             "Each horizon is reported separately. Class error thresholds the probability at 0.5 "
             "(ties predict +1); randomized error scores the forecast probability directly.", ""]
    csv_rows = []
    for (t, method, phase), sample in summary.items():
        assert {r["seed"] for r in sample} == set(range(10,15)) and len(sample) == 5
        row = dict(T=t, method=method, phase=phase)
        for metric in ["mse", "classification_error", "randomized_error"]:
            a = np.array([r[metric] for r in sample])
            row[metric] = a.mean()
            row[metric+"_se"] = a.std(ddof=1)/np.sqrt(len(a))
        csv_rows.append(row)
    with (out/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    paired = []
    for (t, method, phase), sample in summary.items():
        for reference in ["Basic DB", "Adaptive DB"]:
            if method == reference:
                continue
            by_seed = {r["seed"]: r for r in summary[t, reference, phase]}
            for metric in ["mse", "classification_error", "randomized_error"]:
                delta = np.array([r[metric] - by_seed[r["seed"]][metric] for r in sample])
                paired.append(dict(T=t, method=method, minus=reference, phase=phase,
                                   metric=metric, difference=delta.mean(),
                                   se=delta.std(ddof=1)/np.sqrt(len(delta)),
                                   reference_lower=int(np.sum(delta > 0))))
    with (out/"paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    for t in [30000, 18000]:
        for metric, title in [("mse", "Brier loss"), ("classification_error", "Class error"),
                              ("randomized_error", "Randomized error")]:
            lines += [f"## {title}, T={t}", "",
                      "| Method | Test (mean +/- SE) | Majority | Noisy probabilities | Coins | First 500 majority | Last 500 majority |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            subset = {(r["method"], r["phase"]): r for r in csv_rows if r["T"] == t}
            for method in dict.fromkeys(k[0] for k in subset):
                rs = [subset[method, ph] for ph in ["test", "majority", "probabilities", "coins",
                                                    "majority_first500", "majority_last500"]]
                values = [f'{rs[0][metric]:.4f} +/- {rs[0][metric+"_se"]:.4f}']
                values += [f"{r[metric]:.4f}" for r in rs[1:]]
                lines.append("| " + " | ".join([method, *values]) + " |")
            lines.append("")
    (out/"report.md").write_text("\n".join(lines)+"\n")


def plot(curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, layout="constrained")
    styles = {"Basic DB": ("#11647b", "--"), "Adaptive DB": ("#122633", "-"),
              "OSBoost-100": ("#b74323", "-"), "Online BBM-100": ("#745a9a", "-"),
              "AdaBoost.OL-100": ("#38834b", "-")}
    for method in styles:
        mean = np.mean(curves[method], axis=0)
        x = 12437+500+25*np.arange(mean.shape[1])
        for j, ax in enumerate(axes):
            color, style = styles[method]
            ax.plot(x, mean[j], label=method, color=color, ls=style, lw=1.4)
    for ax, label in zip(axes, ["Brier loss", "Classification error"]):
        ax.set_ylabel(label)
        for v in [17891,23513]:
            ax.axvline(v, color="0.65", lw=.8)
        ax.spines[["top","right"]].set_visible(False)
    for pos, name in [(15164,"New majority"), (20702,"Noisy probabilities"), (26756,"Fair coins")]:
        axes[0].text(pos, 1.01, name, ha="center", transform=axes[0].get_xaxis_transform())
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set_xlabel("Round (second cycle; trailing 500 rounds)")
    fig.savefig(out/"recovery.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--runs", type=Path, default=ROOT/"mixed_classifiers")
    a = p.parse_args()
    r, c = build_report(a.root, a.runs)
    summarize(r, a.runs)
    (a.runs/"recovery_curves.json").write_text(json.dumps(
        {k: np.asarray(v).tolist() for k, v in c.items()}, separators=(",", ":")))
    plot(c, a.runs)
