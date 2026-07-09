#!/usr/bin/env python3
"""
Shared utilities for Assignment 5 — ENSO +3-month state forecasting.

Loads the locked Assignment 4 feature table, defines the leakage-controlled
feature set, builds the chronological train/val/test design matrices, and
provides the metrics and baselines the charter fixed.

No network. Reads data/enso_features_monthly.csv (the Assignment 4 locked
snapshot, copied verbatim into this assignment).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "enso_features_monthly.csv"

# Class order used everywhere (matches Assignment 4 verify_features.py).
CLASSES = ["El Nino", "La Nina", "Neutral"]

# Leakage-controlled features (data dictionary "safe inputs"). MEI is held back
# on purpose: it is blank before 1979, so requiring it would discard 29 years of
# training history. It is the documented next feature to test, not part of the
# initial candidate.
NUMERIC_FEATURES = [
    "n34_anom",                       # current observation (a valid feature)
    "n34_lag1", "n34_lag2", "n34_lag3", "n34_lag6", "n34_lag12",
    "n34_roll3", "n34_roll5",         # trailing means (leakage-safe ONI analog)
    "n34_trend1", "n34_trend3",       # short trends / derivatives
    "month_sin", "month_cos",         # cyclic seasonality
]
CATEGORICAL_FEATURES = ["state_now"]  # leakage-safe current state (persistence signal)

SEED = 6320


def load_modeling_frame() -> pd.DataFrame:
    """Load the feature table, restrict to modeling rows, attach helper columns."""
    df = pd.read_csv(DATA)
    df["t"] = pd.to_datetime(df["date"] + "-01")
    df = df.sort_values("t").reset_index(drop=True)

    # Modeling rows: real split, full core features, a known target.
    m = df[df["split"].isin(["train", "val", "test"])].copy()
    m = m[m["has_core_features"] & m["has_target"]].copy()
    m = m.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["target_state"])
    m = m.reset_index(drop=True)

    # Helper slice columns for error analysis.
    m["decade"] = (m["year"] // 10 * 10).astype(int).astype(str) + "s"
    # A "transition" row is one where the +3-month state differs from the
    # leakage-safe current state -> exactly the rows where a model can beat
    # persistence (persistence predicts state_now).
    m["is_transition"] = (m["state_now"] != m["target_state"])
    m["regime"] = np.where(m["is_transition"], "transition", "persistence-consistent")
    return m


def split_frames(m: pd.DataFrame):
    return (
        m[m["split"] == "train"].reset_index(drop=True),
        m[m["split"] == "val"].reset_index(drop=True),
        m[m["split"] == "test"].reset_index(drop=True),
    )


def make_preprocessor() -> ColumnTransformer:
    """Standardize numerics + one-hot the current-state categorical.

    Fit on train only (sklearn fits inside the pipeline on whatever X you pass,
    so always call .fit on the training split).
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", categories=[CLASSES]),
             CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------- metrics ----
def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=CLASSES, average="macro",
                          zero_division=0))


def balanced_acc(y_true, y_pred) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def accuracy(y_true, y_pred) -> float:
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def per_class_recall(y_true, y_pred) -> dict:
    rec = recall_score(y_true, y_pred, labels=CLASSES, average=None,
                       zero_division=0)
    return {c: float(r) for c, r in zip(CLASSES, rec)}


def metric_block(y_true, y_pred) -> dict:
    out = {
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": balanced_acc(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
    }
    for c, r in per_class_recall(y_true, y_pred).items():
        out[f"recall_{c.replace(' ', '_')}"] = r
    return out


def confusion(y_true, y_pred) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES],
                        columns=[f"pred_{c}" for c in CLASSES])


# -------------------------------------------------------------- baselines ----
def persistence_pred(frame: pd.DataFrame) -> np.ndarray:
    """Persistence: state(t+3) = current leakage-safe state."""
    return frame["persist_pred_state"].to_numpy()


def climatology_lookup(train: pd.DataFrame) -> dict:
    """Most common train target_state for each calendar month (month-of-year base rate)."""
    return (train.groupby("month")["target_state"]
            .agg(lambda s: s.value_counts().idxmax()).to_dict())


def climatology_pred(frame: pd.DataFrame, lookup: dict) -> np.ndarray:
    return frame["month"].map(lookup).to_numpy()


# ------------------------------------------------------------- calibration ----
def expected_calibration_error(confidences, correct, n_bins: int = 10):
    """ECE for the predicted top-class confidence + per-bin reliability table."""
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({"bin_lo": lo, "bin_hi": hi, "count": 0,
                         "avg_confidence": np.nan, "accuracy": np.nan, "gap": np.nan})
            continue
        avg_conf = float(conf[mask].mean())
        acc = float(corr[mask].mean())
        gap = abs(avg_conf - acc)
        ece += (cnt / n) * gap
        rows.append({"bin_lo": lo, "bin_hi": hi, "count": cnt,
                     "avg_confidence": avg_conf, "accuracy": acc, "gap": gap})
    return float(ece), pd.DataFrame(rows)
