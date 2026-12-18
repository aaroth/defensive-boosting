"""Replay saved stationary tree forecasts and measure planted-subclass regret."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .run_mechanisms import diagnostics, write_json
from .run_trees import build
from .tree_streams import load_tree_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("experiments/out/trees/bands_repeats"))
    parser.add_argument("--out", type=Path, default=Path("experiments/out/mechanisms/tree_regret"))
    args = parser.parse_args()
    rows = []
    for directory in sorted(args.source.glob("bands_majority_seed*")):
        manifest = json.loads((directory / "manifest.json").read_text())
        data = load_tree_data("bands_majority", seed=manifest["seed"], rounds=manifest["rounds"])
        planted = np.array([[1. if abs(row[f"x{j}"]) < .5 else -1. for j in range(3)] for row in data.X])
        for choice in json.loads((directory / "selection.json").read_text()):
            spec = choice["specification"]
            if not spec["family"].startswith("defensive_"):
                continue
            original = directory / "evaluation" / (choice["id"] + ".npz")
            with np.load(original) as saved:
                expected = saved["scores"].copy()
            model = build(spec, data.linear_X.shape[1], manifest["seed"])
            scores, h = np.empty(len(data.y)), np.empty(len(data.y))
            for t, (x, y) in enumerate(zip(data.X, data.y)):
                result = model.step(x, int(y))
                scores[t], h[t] = result["score"], result["extra"]["h_hat"]
            np.testing.assert_array_equal(scores, expected)
            d = diagnostics(planted, data.y, scores, h, planted)
            assert np.min(np.array(d["oracle_regret"])-np.array(d["margin_regret_lower_bound"])) >= -1e-8
            assert np.max(np.array(d["oracle_gain"])-np.array(d["scalar_gain_envelope"])) <= 1e-8
            row = dict(seed=manifest["seed"], specification=spec, diagnostics=d,
                       original_trace=str(original), original_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                       scope="full-history regret against six planted hypotheses, not the entire tree class",
                       final_regret=d["oracle_regret"][-1],
                       regret_per_round=d["oracle_regret"][-1]/len(data.y),
                       regret_over_sqrt=d["oracle_regret_over_sqrt"][-1])
            name = f"seed{manifest['seed']}_{spec['family']}"
            write_json(args.out / f"{name}.json", row)
            np.savez_compressed(args.out / f"{name}.npz", scores=scores, h_hat=h, y=data.y,
                                planted=planted)
            rows.append(row)
            print(f"{name}: R={row['final_regret']:.1f}, R/T={row['regret_per_round']:.4f}, "
                  f"R/(1+sqrt(S))={row['regret_over_sqrt']:.2f}", flush=True)
    write_json(args.out / "summary.json", rows)


if __name__ == "__main__":
    main()
