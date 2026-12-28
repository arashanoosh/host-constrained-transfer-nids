"""Shared constants / preprocessing for the reduced pilot (no torch/xgboost imports)."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = Path("/Users/arashanoosh/Desktop/IDSICS/pilot")
SEED = int(os.environ.get("PILOT_SEED", "42"))
SAMPLES = BASE / "data" / "samples" / f"seed{SEED}"
RESULTS = BASE / "results" / f"seed{SEED}"
MODELS = BASE / "models" / f"seed{SEED}"
SAMPLES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

DATASETS = ["unsw", "ton", "cic"]
SHORTCUT = {"L4_SRC_PORT", "MIN_TTL", "MAX_TTL"}
LABELS = {"Label", "Attack"}

LOG_COLS = {
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "DNS_TTL_ANSWER",
}

MUTABLE_INCREASE = [
    "IN_BYTES", "IN_PKTS", "FLOW_DURATION_MILLISECONDS", "DURATION_IN",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
]

EPS = 0.2
DELTA = 1.0
N_FLOWS = 120
ATTACK_ITERS = 100
BATCH_ATTACK = 128


class NetFlowScaler:
    def __init__(self, features):
        self.features = list(features)
        self.log_mask = np.array([f in LOG_COLS for f in self.features], dtype=bool)
        self.min_ = None
        self.max_ = None

    def _tf(self, arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float64)
        out = arr.copy()
        out[:, self.log_mask] = np.log1p(np.maximum(out[:, self.log_mask], 0.0))
        return out

    def fit(self, df: pd.DataFrame):
        arr = self._tf(df[self.features].to_numpy(dtype=np.float64))
        self.min_ = arr.min(axis=0)
        self.max_ = arr.max(axis=0)
        self.range_ = np.where((self.max_ - self.min_) > 1e-12, self.max_ - self.min_, 1.0)
        return self

    @classmethod
    def from_params(cls, features, min_, max_, log_mask):
        obj = cls(features)
        obj.log_mask = np.asarray(log_mask, dtype=bool)
        obj.min_ = np.asarray(min_, dtype=np.float64)
        obj.max_ = np.asarray(max_, dtype=np.float64)
        obj.range_ = np.where((obj.max_ - obj.min_) > 1e-12, obj.max_ - obj.min_, 1.0)
        return obj

    def transform(self, raw: np.ndarray) -> np.ndarray:
        arr = self._tf(raw)
        out = (arr - self.min_) / self.range_
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def inverse_transform(self, scaled: np.ndarray) -> np.ndarray:
        arr = np.asarray(scaled, dtype=np.float64) * self.range_ + self.min_
        out = arr.copy()
        out[:, self.log_mask] = np.expm1(out[:, self.log_mask])
        out = np.maximum(out, 0.0)
        return out.astype(np.float32)

    def upper_scaled(self, raw: np.ndarray, eps: float = EPS, delta: float = DELTA) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        upper_raw = raw * (1.0 + eps) + delta
        arr = upper_raw.copy()
        arr[:, self.log_mask] = np.log1p(np.maximum(arr[:, self.log_mask], 0.0))
        out = (arr - self.min_) / self.range_
        return np.clip(out, 0.0, 1.0).astype(np.float32)


def get_features(df: pd.DataFrame):
    return [c for c in df.columns if c not in SHORTCUT and c not in LABELS]


def make_split(df: pd.DataFrame, seed: int = SEED):
    vc = df["Attack"].value_counts()
    rare = set(vc[vc < 5].index)
    key = df["Attack"].where(~df["Attack"].isin(rare), "RareAttack")
    train, temp = train_test_split(df, test_size=0.4, random_state=seed, stratify=key)
    val, test = train_test_split(temp, test_size=0.5, random_state=seed, stratify=temp["Label"])
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_dataset(ds: str):
    df = pd.read_parquet(SAMPLES / f"{ds}_sample.parquet")
    feats = get_features(df)
    train, val, test = make_split(df)
    scaler = NetFlowScaler(feats).fit(train)
    return train, val, test, scaler, feats
