#!/usr/bin/env python3
"""
Split-audit evidence for Assignment 5.

Produces, for the chronological train/val/test split fixed in Assignment 4:
  * split_counts.csv          - rows and % per split
  * split_target_balance.csv  - per-class target distribution per split
  * split_time_ranges.csv     - first/last issue month and #years per split
  * split_numeric_dist.csv    - key feature distributions per split (drift check)
  * split_state_coverage.csv  - state_now category coverage vs train
  * leakage_recheck.json      - re-runs the A4 leakage assertions on this table

Writes everything under outputs/. No network.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import enso_common as ec

OUT = ec.ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def leakage_recheck() -> dict:
    """Re-run the Assignment 4 leakage assertions against the committed table."""
    df = pd.read_csv(ec.DATA)
    df["t"] = pd.to_datetime(df["date"] + "-01")
    df = df.sort_values("t").reset_index(drop=True)
    n34, oni = df["n34_anom"], df["oni_center"]
    results = {}

    chk = df["target_n34_anom_t3"].notna()
    results["target_n34=t+3"] = bool(
        (df.loc[chk, "target_n34_anom_t3"].round(4) == n34.shift(-3)[chk].round(4)).all())

    chk = df["target_oni_t3"].notna()
    results["target_oni=t+3"] = bool(
        (df.loc[chk, "target_oni_t3"].round(4) == oni.shift(-3)[chk].round(4)).all())

    roll = n34.rolling(3, min_periods=3).mean().round(4)
    chk = df["n34_roll3"].notna()
    results["roll3_is_trailing"] = bool((df.loc[chk, "n34_roll3"] == roll[chk]).all())

    chk = df["n34_lag3"].notna()
    results["lag3_is_past"] = bool(
        (df.loc[chk, "n34_lag3"].round(4) == n34.shift(3)[chk].round(4)).all())

    # oni_center / target_* must NOT be in the model feature set.
    forbidden = {"oni_center", "target_state", "target_oni_t3", "target_n34_anom_t3"}
    results["no_forbidden_features"] = bool(
        forbidden.isdisjoint(set(ec.NUMERIC_FEATURES + ec.CATEGORICAL_FEATURES)))

    results["all_passed"] = bool(all(results.values()))
    return results


def main() -> None:
    m = ec.load_modeling_frame()
    tr, va, te = ec.split_frames(m)
    order = ["train", "val", "test"]

    # 1. counts
    counts = (m["split"].value_counts().reindex(order).rename_axis("split")
              .reset_index(name="rows"))
    counts["percent"] = (counts["rows"] / len(m) * 100).round(1)
    counts.to_csv(OUT / "split_counts.csv", index=False)

    # 2. target balance
    bal = (m.groupby("split")["target_state"].value_counts().unstack(fill_value=0)
           .reindex(order)[ec.CLASSES])
    balp = bal.div(bal.sum(axis=1), axis=0).round(3)
    balp.columns = [f"{c}_frac" for c in ec.CLASSES]
    bal_out = pd.concat([bal, balp], axis=1).reset_index()
    bal_out.to_csv(OUT / "split_target_balance.csv", index=False)

    # 3. time ranges
    rng = pd.DataFrame([
        {"split": sp, "first": s["date"].min(), "last": s["date"].max(),
         "n_months": len(s), "n_years": s["year"].nunique(),
         "frac_transition": round(float(s["is_transition"].mean()), 3)}
        for sp, s in [("train", tr), ("val", va), ("test", te)]
    ])
    rng.to_csv(OUT / "split_time_ranges.csv", index=False)

    # 4. numeric distributions by split (drift / representativeness check)
    key = ["n34_anom", "n34_roll3", "n34_lag3", "n34_trend3", "target_n34_anom_t3"]
    rows = []
    for sp, s in [("train", tr), ("val", va), ("test", te)]:
        for col in key:
            v = s[col].astype(float)
            rows.append({"split": sp, "column": col, "mean": round(v.mean(), 3),
                         "std": round(v.std(), 3), "min": round(v.min(), 3),
                         "median": round(v.median(), 3), "max": round(v.max(), 3)})
    pd.DataFrame(rows).to_csv(OUT / "split_numeric_dist.csv", index=False)

    # 5. state_now coverage vs train (every category seen in train?)
    train_states = set(tr["state_now"].unique())
    cov = []
    for sp, s in [("val", va), ("test", te)]:
        sv = set(s["state_now"].unique())
        unseen = sv - train_states
        cov.append({"split": sp, "train_states": len(train_states),
                    "split_states": len(sv), "unseen_states": ";".join(unseen) or "none",
                    "unseen_row_count": int(s["state_now"].isin(unseen).sum())})
    pd.DataFrame(cov).to_csv(OUT / "split_state_coverage.csv", index=False)

    # 6. leakage re-check
    leak = leakage_recheck()
    (OUT / "leakage_recheck.json").write_text(json.dumps(leak, indent=2))

    # console summary
    print("=== SPLIT COUNTS ===");        print(counts.to_string(index=False))
    print("\n=== TARGET BALANCE ===");      print(bal_out.to_string(index=False))
    print("\n=== TIME RANGES ===");         print(rng.to_string(index=False))
    print("\n=== STATE COVERAGE ===");      print(pd.DataFrame(cov).to_string(index=False))
    print("\n=== LEAKAGE RECHECK ===");     print(json.dumps(leak, indent=2))


if __name__ == "__main__":
    main()
