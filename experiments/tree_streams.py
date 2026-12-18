"""Original-attribute streams and controlled nonlinear tasks, without shuffling."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from .real_streams import (BANK_URL, AIRLINES_URL, RAW_DIR, INSECTS_VARIANTS,
                          INSECTS_ALBOPICTUS_LABELS, _download, _zip_member, _load_arff_zip)
from .revision_stumps import raw_sensor_stream


@dataclass
class TreeData:
    name: str
    X: list[dict]
    y: np.ndarray
    linear_X: np.ndarray
    initialization_end: int
    validation_end: int
    metadata: dict
    truth: np.ndarray | None = None


def linear_encoding(frame: pd.DataFrame, prefix: int) -> tuple[np.ndarray, dict]:
    """Freeze numeric scales and categorical vocabulary on initialization inputs."""
    arrays, metadata = [np.ones((len(frame), 1))], {}
    for col in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[col]):
            values = frame[col].to_numpy(float)
            mean = float(np.nanmean(values[:prefix]))
            std = float(np.nanstd(values[:prefix]))
            if not np.isfinite(mean):
                mean = 0.0
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            standardized = np.clip((np.nan_to_num(values, nan=mean) - mean) / std, -5, 5) / 5
            arrays.append(standardized[:, None])
            metadata[col] = {"mean": mean, "std": std}
        else:
            values = frame[col].astype(str)
            vocabulary = sorted(set(values.iloc[:prefix]))
            arrays.append(np.column_stack([values.to_numpy() == value for value in vocabulary]
                                          + [~values.isin(vocabulary).to_numpy()]))
            metadata[col] = {"vocabulary": vocabulary, "unknown_column": True}
    return np.concatenate(arrays, axis=1).astype(float), metadata


def synthetic_frame(name: str, rounds: int, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(rounds, 12))
    # Each rule has a marginal signal, unlike a balanced XOR whose root split
    # cannot be found by a greedy impurity-based tree.
    rules = np.column_stack([np.where(X[:, 2*j+1] >= np.where(X[:, 2*j] >= 0, .25, -.25), 1, -1)
                             for j in range(3)])
    majority = np.where(rules.sum(axis=1) > 0, 1, -1)
    metadata = {"seed": seed, "irrelevant_attributes": 6,
                "rule": "h_j=sign(x_(2j+1) - (0.25 if x_(2j)>=0 else -0.25))"}
    if name.startswith("bands_"):
        bands = np.where(np.abs(X[:, :3]) < .5, 1, -1)
        target = bands[:, 0] if name == "bands_single" else np.where(bands.sum(axis=1)>0, 1, -1)
        probability = (target+1)/2
        metadata["rule"] = "h_j=+1 inside [-0.5,0.5] on coordinate j; -1 outside"
        if name == "bands_noisy":
            probability = .15 + .7*probability
        elif name == "bands_drift":
            phase = (np.arange(rounds) // max(1, rounds//4)) % 2
            probability = np.where(phase, 1-probability, probability)
            metadata["change_points"] = [rounds//4, 2*(rounds//4), 3*(rounds//4)]
        elif name not in {"bands_single", "bands_majority"}:
            raise ValueError(name)
        else:
            metadata["smooth_edge"] = 1.0 if name == "bands_single" else 1/3
        metadata["irrelevant_attributes"] = 11 if name == "bands_single" else 9
    elif name == "tree_single":
        probability = (rules[:, 0] + 1) / 2
        metadata["smooth_edge"] = 1.0
        metadata["irrelevant_attributes"] = 10
    elif name in {"tree_majority", "tree_noisy", "tree_drift"}:
        probability = (majority + 1) / 2
        if name == "tree_noisy":
            probability = .15 + .7 * probability
        elif name == "tree_drift":
            phase = (np.arange(rounds) // max(1, rounds // 4)) % 2
            probability = np.where(phase, 1 - probability, probability)
            metadata["change_points"] = [rounds // 4, 2 * (rounds // 4), 3 * (rounds // 4)]
        else:
            metadata["smooth_edge"] = 1/3
            metadata["edge_proof"] = "signed average of the three rules is at least 1/3 pointwise"
    elif name == "tree_probabilities":
        probability = np.where(X[:, 0] >= 0, np.where(X[:, 1] >= .25, .9, .6),
                               np.where(X[:, 1] >= -.25, .4, .1))
        metadata["irrelevant_attributes"] = 10
    elif name == "affine_probabilities":
        probability = .5 + .45 * X[:, 0]
        metadata["irrelevant_attributes"] = 11
    elif name == "logistic_probabilities":
        probability = expit(4 * X[:, 0] + 3 * X[:, 1])
        metadata["irrelevant_attributes"] = 10
    else:
        raise ValueError(name)
    y = np.where(rng.random(rounds) < probability, 1, -1)
    metadata["realized_positive_fraction"] = float(np.mean(y == 1))
    return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])]), y, probability, metadata


def load_tree_data(name: str, *, seed: int = 0, rounds: int = 15000,
                   max_rows: int | None = None, validation_fraction: float = .2) -> TreeData:
    truth = None
    if name in {"electricity", "occupancy"}:
        values, y, names = raw_sensor_stream(name)
        frame = pd.DataFrame(values, columns=names)
        metadata = {"source": "original sensor attributes; released chronological order"}
    elif name.startswith("insects_"):
        variant = name.removeprefix("insects_")
        spec = INSECTS_VARIANTS[variant]
        path = RAW_DIR / spec["filename"]
        _download(spec["url"], path)
        frame = pd.read_csv(path, header=None)
        labels = frame.pop(frame.columns[-1]).to_numpy(int)
        y = np.where(np.isin(labels, list(INSECTS_ALBOPICTUS_LABELS)), 1, -1)
        frame.columns = [f"x{j}" for j in range(frame.shape[1])]
        metadata = {"source": spec["url"], "variant": variant,
                    "ordering": "released order", "target": "Aedes albopictus vs other species"}
    elif name == "bank":
        path = RAW_DIR / "bank_marketing.zip"
        _download(BANK_URL, path)
        frame = pd.read_csv(_zip_member(path, "bank-additional-full.csv"), sep=";")
        y = np.where(frame.pop("y") == "yes", 1, -1)
        frame = frame.drop(columns=["duration"])
        metadata = {"source": BANK_URL, "dropped": ["duration"], "ordering": "released date order"}
    elif name == "airlines":
        frame = _load_arff_zip(AIRLINES_URL, "airlines.arff.zip", ".arff")
        label = "Delay" if "Delay" in frame else frame.columns[-1]
        y = np.where(frame.pop(label).astype(str) == "1", 1, -1)
        metadata = {"source": AIRLINES_URL, "ordering": "released order"}
    else:
        frame, y, truth, metadata = synthetic_frame(name, rounds, seed)
    if max_rows is not None:
        frame, y = frame.iloc[:max_rows], y[:max_rows]
        truth = None if truth is None else truth[:max_rows]
    initialization_end, validation_end = int(.1 * len(y)), int(validation_fraction * len(y))
    if not 0 < initialization_end < validation_end < len(y):
        raise ValueError("invalid chronological split")
    linear_X, encoding = linear_encoding(frame, initialization_end)
    records = [{key: value for key, value in row.items() if pd.notna(value)}
               for row in frame.to_dict("records")]
    digest = hashlib.sha256()
    digest.update(json.dumps(records, sort_keys=True, allow_nan=False).encode())
    digest.update(np.ascontiguousarray(y).tobytes())
    metadata.update({"data_sha256": digest.hexdigest(), "columns": list(frame.columns),
                     "linear_encoding": encoding, "seed": seed,
                     "labels": "-1,+1", "prefix_fraction": .1})
    return TreeData(name, records, np.asarray(y), linear_X, initialization_end,
                    validation_end, metadata, truth)
