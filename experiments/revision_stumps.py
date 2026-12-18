"""Fixed, prefix-fitted stump dictionaries on original sensor attributes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .real_streams import (
    ELEC_URL, OCCUPANCY_URL, RAW_DIR, _download, _load_arff_zip, _zip_member,
)


@dataclass
class StumpDictionary:
    feature_indices: np.ndarray
    thresholds: np.ndarray
    feature_names: list[str]

    @classmethod
    def fit(cls, prefix: np.ndarray, names: list[str], n_quantiles: int = 9):
        if len(prefix) == 0 or n_quantiles < 1:
            raise ValueError("a nonempty prefix and positive quantile count are required")
        indices, thresholds = [], []
        for j in range(prefix.shape[1]):
            values = prefix[:, j]
            values = values[np.isfinite(values)]
            if len(np.unique(values)) < 2:
                continue
            for threshold in np.unique(np.quantile(
                values, np.arange(1, n_quantiles + 1) / (n_quantiles + 1)
            )):
                indices.append(j)
                thresholds.append(float(threshold))
        return cls(np.asarray(indices, dtype=int), np.asarray(thresholds), names)

    def transform(self, X: np.ndarray) -> np.ndarray:
        # A constant rule is included; oracles add opposite orientations.
        values = np.where(X[:, self.feature_indices] >= self.thresholds, 1.0, -1.0)
        return np.column_stack((np.ones(len(X)), values))

    def metadata(self) -> dict:
        return {
            "features": self.feature_names,
            "feature_indices": self.feature_indices.tolist(),
            "thresholds": self.thresholds.tolist(),
            "base_rules": 1 + len(self.thresholds),
            "signed_rules": 2 * (1 + len(self.thresholds)),
            "missing_value_rule": "negative branch",
        }


def raw_sensor_stream(name: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if "electricity" in name:
        frame = _load_arff_zip(ELEC_URL, "elecNormNew.arff.zip", ".arff")
        label = "class" if "class" in frame.columns else frame.columns[-1]
        names = [c for c in frame.columns if c != label]
        X = frame[names].apply(pd.to_numeric, errors="raise").to_numpy(float)
        y = np.where(frame[label] == "UP", 1, -1)
    elif "occupancy" in name:
        path = RAW_DIR / "occupancy_detection.zip"
        _download(OCCUPANCY_URL, path)
        frame = pd.concat([
            pd.read_csv(_zip_member(path, suffix))
            for suffix in ("datatest.txt", "datatraining.txt", "datatest2.txt")
        ], ignore_index=True)
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
        timestamp = frame["date"]
        minutes = timestamp.dt.hour * 60.0 + timestamp.dt.minute
        weekday = timestamp.dt.dayofweek
        frame["time_sin"] = np.sin(2 * math.pi * minutes / 1440)
        frame["time_cos"] = np.cos(2 * math.pi * minutes / 1440)
        frame["weekday_sin"] = np.sin(2 * math.pi * weekday / 7)
        frame["weekday_cos"] = np.cos(2 * math.pi * weekday / 7)
        names = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio",
                 "time_sin", "time_cos", "weekday_sin", "weekday_cos"]
        X = frame[names].to_numpy(float)
        y = 2 * frame["Occupancy"].to_numpy(int) - 1
    else:
        raise ValueError("raw stump loader supports electricity and occupancy")
    return X, y, names
