"""Check the ICLR reference inputs, saved losses, and regenerated paper tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "iclr2027"


def check_hash(folder, name, expected):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError(f"Missing or invalid file: {name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Content differs from the release: {name}")


def check_trace(folder, row):
    with np.load(folder / row["path"], allow_pickle=False) as trace:
        if set(trace.files) != set(row["retained_arrays"]):
            raise ValueError(f"Unexpected arrays: {row['path']}")
        scores, y = trace["scores"], trace["y"]
        if scores.shape != y.shape or scores.ndim != 1:
            raise ValueError(f"Mismatched scores and outcomes: {row['path']}")
        for values in (scores, y):
            if not np.all(np.isfinite(values)) or np.max(np.abs(values)) > 1 + 1e-12:
                raise ValueError(f"Out-of-range scores or outcomes: {row['path']}")
        for interval in row["scored_intervals"]:
            a, b = interval["start"], interval["end"]
            if not 0 <= a < b <= len(y):
                raise ValueError(f"Invalid scored interval: {row['path']}")
            loss = np.mean((scores[a:b] - y[a:b]) ** 2) / 4
            np.testing.assert_allclose(loss, interval["mse"], rtol=0, atol=1e-12,
                                       err_msg=row["path"])
    return len(row["scored_intervals"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", action="store_true",
                        help="Also compare the eight regenerated tables with the paper")
    args = parser.parse_args()
    reference = json.loads((PAPER / "reference.json").read_text())
    manifest = ROOT / "MANIFEST.sha256"
    if manifest.is_file():
        entries = manifest.read_text().splitlines()
        for line in entries:
            expected, name = line.split("  ", 1)
            check_hash(ROOT, name, expected)
        print(f"Release: {len(entries)} files verified")
        folder = ROOT
        records = json.loads((ROOT / "ARCHIVE_CONTENTS.json").read_text())
    else:
        folder = PAPER / "reference"
        records = reference
    for name, expected in reference["inputs"].items():
        check_hash(folder, name, expected)
    traces = records["compact_traces"]
    intervals = sum(check_trace(folder, trace) for trace in traces)
    print(f"{len(reference['inputs'])} inputs verified; recomputed losses for "
          f"{intervals} intervals across {len(traces)} traces")
    if args.tables:
        output = PAPER / "figures/final"
        for name, expected in reference["table_sha256"].items():
            check_hash(output, name, expected)
        print(f"{len(reference['table_sha256'])} regenerated tables match the paper")


if __name__ == "__main__":
    main()
