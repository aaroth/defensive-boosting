"""Audit final controls and decompose phase and specialist-turnover behavior."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .adaptive_mechanisms import mixed_data, interval_diagnostic
from .run_followup import data_hash
from .run_mechanisms import write_json
from .run_revision import metrics


def stats(values):
    values = np.asarray(values, dtype=float)
    return dict(n=len(values), mean=float(np.mean(values)),
                se=float(np.std(values, ddof=1)/np.sqrt(len(values))) if len(values)>1 else None)


def formatted(values):
    s = stats(values)
    return f"{s['mean']:.6f} +/- {s['se']:.6f}" if s["se"] is not None else f"{s['mean']:.6f}"


def audit_suite(root, partial=False):
    config = json.loads((root/"run_config.json").read_text())
    digest = hashlib.sha256(b"".join((root/"source"/n).read_bytes() for n in config["source_order"])).hexdigest()
    assert digest == config["code_sha256"]
    rows, fresh, events, seen = [], [], [], set()
    for rounds in config["rounds"]:
        for seed in config["seeds"]:
            directory = root/f"mixed_T{rounds}_seed{seed}"
            if not (directory/"selection.json").exists() and partial:
                continue
            manifest = json.loads((directory/"manifest.json").read_text())
            X, y, truth, meta = mixed_data(rounds, seed)
            assert data_hash(X, y) == manifest["data_sha256"]
            assert manifest["code_sha256"] == digest
            start, split = meta["initialization_end"], meta["validation_end"]
            choices = json.loads((directory/"selection.json").read_text())
            validations = [json.loads(p.read_text()) for p in (directory/"validation").glob("*.json")]
            assert len(validations) == len(manifest["specifications"])
            for group, choice in choices["selected"].items():
                candidates = [r for r in validations if r["specification"]["group"] == group]
                assert min(candidates, key=lambda r: (r["validation"]["mse"], r["id"]))["id"] == choice["id"]
            for group, choice in {**choices["selected"], **choices["references"]}.items():
                path = directory/"evaluation"/(choice["id"]+".json")
                if not path.exists() and partial:
                    continue
                row = json.loads(path.read_text())
                trace_path = path.with_suffix(".npz")
                assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == row["trace_sha256"]
                with np.load(trace_path) as trace:
                    scores = trace["scores"]
                    np.testing.assert_array_equal(trace["y"], y)
                    np.testing.assert_array_equal(trace["truth"], truth)
                    assert metrics(scores[split:], y[split:], True) == row["test"]
                    assert metrics(scores[start:split], y[start:split], True) == row["validation"]
                    for phase in row["phases"]:
                        actual = interval_diagnostic(X, y, scores, truth, phase["start"], phase["end"])
                        for key, value in actual.items():
                            if value is None:
                                assert phase[key] is None
                            else:
                                np.testing.assert_allclose(phase[key], value, atol=1e-12)
                    if "original" in group and row["specification"].get("offset") == 0:
                        assert row["original_replay_max_error"] == 0.
                    if str(trace_path) not in seen and rounds == 30000 and any(k.endswith("_resets") for k in trace.files):
                        offset = row["specification"].get("offset", 0)
                        event = 16384-offset
                        component = "weak" if "weak_weights" in trace else "forecast"
                        reset = trace[component+"_resets"][event]
                        before = trace[component+"_weights"][event-1]
                        after = trace[component+"_weights"][event]
                        raw = np.sum(trace[component+"_weights"]*trace[component+"_predictions"], axis=1)
                        event_row = dict(group=row["specification"]["group"], seed=seed, offset=offset,
                            component=component, round=event+1, source=str(path), parameter=row["specification"].get("parameter"),
                            retired_mass=float(before[reset].sum()), newborn_mass=float(after[reset].sum()),
                            reset_count=int(reset.sum()), active_count=len(reset),
                            brier_before500=float(np.mean((scores[event-500:event]-y[event-500:event])**2)/4),
                            brier_after500=float(np.mean((scores[event:event+500]-y[event:event+500])**2)/4),
                            confidence_before500=float(np.mean(abs(scores[event-500:event]))),
                            confidence_after500=float(np.mean(abs(scores[event:event+500]))),
                            component_magnitude_before500=float(np.mean(abs(raw[event-500:event]))),
                            component_magnitude_after500=float(np.mean(abs(raw[event:event+500]))))
                        if "forecast_post_median_step" in trace:
                            steps = trace["forecast_post_median_step"]
                            event_row.update(surviving_step_before=float(steps[event-1, -1]),
                                             newborn_step_after=float(np.median(steps[event, reset])))
                        events.append(event_row)
                    seen.add(str(trace_path))
                rows.append(dict(group=group, source=str(path), **row))
            for path in sorted((directory/"diagnostic").glob("*.json")):
                row = json.loads(path.read_text())
                trace_path = path.with_suffix(".npz")
                assert hashlib.sha256(trace_path.read_bytes()).hexdigest() == row["trace_sha256"]
                with np.load(trace_path) as trace:
                    np.testing.assert_array_equal(trace["y"], y[row["start"]:row["end"]])
                    assert metrics(trace["scores"], trace["y"], True) == row["phase"]
                fresh.append(dict(source=str(path), **row))
    return rows, fresh, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    root = Path("experiments/out/mechanisms")
    rows, fresh, events = audit_suite(root/"turnover_controls", args.partial)
    if not args.controls_only:
        r, f, e = audit_suite(root/"turnover_ensembles", args.partial)
        rows += r
        fresh += f
        events += e
    previous = json.loads((root/"report"/"mixed.json").read_text())
    for row in previous:
        rows.append(dict(group=row["group"], seed=row["seed"], rounds=row["rounds"],
                         source=row["source"], specification=row["specification"],
                         test=row["evaluation"], phases=row["phases"]))
    if not args.partial:
        required = ["adaptive_defensive_original", "adaptive_defensive_shifted",
                    "dyadic_logistic_original", "dyadic_logistic_shifted",
                    "dyadic_squared_original", "dyadic_squared_shifted"]
        if not args.controls_only:
            required += [f"{family}_N{n}" for family in ["ogb", "dyadic_ogb"] for n in [20, 100]]
        for rounds in [18000, 30000]:
            for group in required:
                assert sorted(r["seed"] for r in rows if r["rounds"] == rounds and r["group"] == group) == [10, 11, 12, 13, 14]
    report = root/"report"
    write_json(report/"turnover.json", rows)
    write_json(report/"turnover_fresh.json", fresh)
    write_json(report/"turnover_events.json", events)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["rounds"], row["group"])].append(row)
    lines = ["# Final targeted checks", "", "Means +/- SE across seeds. Original and shifted calendars are "
        "both retained; offsets are not selected on test. Fixed-default and prefix-selected OGB are distinct protocols.",
        "", "## Test Brier", "", "|Rounds|Method|Seeds|Brier|", "|---:|---|---:|---:|"]
    for (rounds, group), rr in sorted(grouped.items()):
        lines.append(f"|{rounds}|{group}|{len(rr)}|{formatted([r['test']['mse'] for r in rr])}|")
    lines += ["", "## Test-phase Brier at T=30000", "", "|Method|Majority|Probabilities|Coins|", "|---|---:|---:|---:|"]
    for (rounds, group), rr in sorted(grouped.items()):
        if rounds == 30000:
            lines.append("|"+group+"|"+"|".join(formatted([r["phases"][p]["brier"] for r in rr]) for p in [3, 4, 5])+"|")
    differences = []
    for rounds in [18000, 30000]:
        base = {r["seed"]: r for r in grouped[(rounds, "defensive")]}
        adaptive = {r["seed"]: r for r in grouped[(rounds, "adaptive_defensive_original")]}
        for (n, group), rr in sorted(grouped.items()):
            if n != rounds:
                continue
            for label, our in [("defensive", base), ("adaptive_defensive", adaptive)]:
                paired = [our[r["seed"]]["test"]["mse"]-r["test"]["mse"] for r in rr if r["seed"] in our]
                if paired:
                    differences.append(dict(rounds=rounds, a=label, b=group, differences=paired, **stats(paired)))
    write_json(report/"turnover_paired.json", differences)
    contributions = []
    for rounds in [18000, 30000]:
        for ours in ["defensive", "adaptive_defensive"]:
            own = {r["seed"]: r for r in grouped[(rounds, ours)]}
            for control in ["dyadic_logistic", "dyadic_squared", "ogb_N100", "dyadic_ogb_N100"]:
                for row in grouped[(rounds, control)]:
                    our = own[row["seed"]]
                    length = sum(p["end"]-p["start"] for p in row["phases"][3:])
                    values = [(p["end"]-p["start"])/length*(p["brier"]-q["brier"])
                              for p, q in zip(row["phases"][3:], our["phases"][3:])]
                    np.testing.assert_allclose(sum(values), row["test"]["mse"]-our["test"]["mse"], atol=1e-12)
                    contributions.append(dict(rounds=rounds, seed=row["seed"], ours=ours, control=control,
                                               majority=values[0], probabilities=values[1], coins=values[2]))
    write_json(report/"turnover_contributions.json", contributions)
    lines += ["", "## Known-boundary fresh logistic diagnostic", "",
              "This uses the hidden start of the second majority phase and is not a deployable baseline.", "",
              "|Rounds|Rate selected for|Phase Brier|", "|---:|---|---:|"]
    fresh_groups = defaultdict(list)
    for row in fresh:
        fresh_groups[(row["rounds"], row["specification"]["group"])].append(row)
    for (rounds, group), rr in sorted(fresh_groups.items()):
        lines.append(f"|{rounds}|{group}|{formatted([r['phase']['mse'] for r in rr])}|")
    lines += ["", "## Specialist turnover", "", "Before/after losses use 500 rounds on either side. "
              "Retired mass is the mixture weight on outgoing specialists in the preceding round; "
              "newborn mass is the next round's weight on their replacements.", "",
              "|Method|Offset|Retired mass|Newborn mass|Brier before|Brier after|", "|---|---:|---:|---:|---:|---:|"]
    event_groups = defaultdict(list)
    for row in events:
        event_groups[(row["group"], row["offset"])].append(row)
    for (group, offset), rr in sorted(event_groups.items()):
        lines.append(f"|{group}|{offset}|"+"|".join(formatted([r[k] for r in rr]) for k in
            ["retired_mass", "newborn_mass", "brier_before500", "brier_after500"])+"|")
    (report/"TURNOVER.md").write_text("\n".join(lines)+"\n")
    print(f"Audited {len(rows)-len(previous)} new reporting rows, {len(fresh)} fresh-start diagnostics; {len(events)} turnover events.")


if __name__ == "__main__":
    main()
