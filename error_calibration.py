#!/usr/bin/env python3
"""
Error analysis, slice/subgroup analysis, and calibration for Assignment 5.

Consumes the saved test predictions (test_predictions_logreg.csv,
test_predictions_gbt.csv) and the modeling frame, and writes:
  * confusion_logreg.csv            - 3x3 confusion matrix (test)
  * per_class_logreg_vs_persist.csv - per-class recall/precision/F1, model vs persistence
  * slice_by_regime.csv             - transition vs persistence-consistent rows
  * slice_by_decade.csv             - accuracy/macro-F1 by decade (model vs persistence)
  * calibration_logreg.csv / _gbt.csv + ECE in calibration_summary.json
  * high_confidence_errors.csv      - confident misses (concrete error examples)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

import enso_common as ec

OUT = ec.ROOT / "outputs"


def per_class_table(y_true, y_pred, name) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(ec.CLASSES):
        rows.append({
            "class": c, "model": name,
            "support": int((y_true == c).sum()),
            "recall": float(recall_score(y_true, y_pred, labels=[c], average=None, zero_division=0)[0]),
            "precision": float(precision_score(y_true, y_pred, labels=[c], average=None, zero_division=0)[0]),
            "f1": float(f1_score(y_true, y_pred, labels=[c], average=None, zero_division=0)[0]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    m = ec.load_modeling_frame()
    _, _, te = ec.split_frames(m)
    preds = pd.read_csv(OUT / "test_predictions_logreg.csv")
    gbt = pd.read_csv(OUT / "test_predictions_gbt.csv")

    yt = preds["true_label"].to_numpy()
    yp = preds["predicted_label"].to_numpy()
    persist = te["persist_pred_state"].to_numpy()

    # 1. confusion matrix
    ec.confusion(yt, yp).to_csv(OUT / "confusion_logreg.csv")

    # 2. per-class: model vs persistence
    pct = pd.concat([per_class_table(yt, yp, "logreg"),
                     per_class_table(yt, persist, "persistence")], ignore_index=True)
    pct.round(3).to_csv(OUT / "per_class_logreg_vs_persist.csv", index=False)

    # 3. slice by regime (transition vs persistence-consistent) -- where does the
    #    model actually beat persistence?
    rows = []
    for reg, g in preds.groupby("regime"):
        idx = g.index
        gt, gp = g["true_label"].to_numpy(), g["predicted_label"].to_numpy()
        gpers = te.loc[te["date"].isin(g["date"]), "persist_pred_state"].to_numpy()
        rows.append({
            "regime": reg, "n": len(g),
            "logreg_acc": ec.accuracy(gt, gp),
            "logreg_macro_f1": ec.macro_f1(gt, gp),
            "persist_acc": ec.accuracy(gt, gpers),
            "persist_macro_f1": ec.macro_f1(gt, gpers),
        })
    pd.DataFrame(rows).round(3).to_csv(OUT / "slice_by_regime.csv", index=False)

    # 4. slice by decade
    drows = []
    for dec, g in preds.groupby("decade"):
        gt, gp = g["true_label"].to_numpy(), g["predicted_label"].to_numpy()
        gpers = te.loc[te["date"].isin(g["date"]), "persist_pred_state"].to_numpy()
        drows.append({
            "decade": dec, "n": len(g),
            "logreg_acc": ec.accuracy(gt, gp), "logreg_macro_f1": ec.macro_f1(gt, gp),
            "persist_acc": ec.accuracy(gt, gpers), "persist_macro_f1": ec.macro_f1(gt, gpers),
        })
    pd.DataFrame(drows).round(3).to_csv(OUT / "slice_by_decade.csv", index=False)

    # 5. calibration
    cal = {}
    for tag, dfp in [("logreg", preds), ("gbt", gbt)]:
        ece, rel = ec.expected_calibration_error(dfp["confidence"], dfp["correct"], n_bins=10)
        rel.round(3).to_csv(OUT / f"calibration_{tag}.csv", index=False)
        cal[tag] = {
            "ece": round(ece, 3),
            "mean_confidence": round(float(dfp["confidence"].mean()), 3),
            "accuracy": round(float(dfp["correct"].mean()), 3),
            "mean_conf_when_correct": round(float(dfp.loc[dfp["correct"], "confidence"].mean()), 3),
            "mean_conf_when_wrong": round(float(dfp.loc[~dfp["correct"], "confidence"].mean()), 3),
        }
    (OUT / "calibration_summary.json").write_text(json.dumps(cal, indent=2))

    # 6. concrete error examples: confident misses
    hce = preds[(~preds["correct"]) & (preds["confidence"] >= 0.60)].copy()
    hce = hce.sort_values("confidence", ascending=False)
    hce[["date", "state_now", "true_label", "predicted_label", "confidence",
         "p_El_Nino", "p_La_Nina", "p_Neutral"]].round(3).to_csv(
        OUT / "high_confidence_errors.csv", index=False)

    # console
    print("=== CONFUSION (logreg, test) ===");  print(ec.confusion(yt, yp).to_string())
    print("\n=== PER-CLASS: logreg vs persistence ===")
    print(pct.round(3).to_string(index=False))
    print("\n=== SLICE BY REGIME ===");  print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\n=== SLICE BY DECADE ===");  print(pd.DataFrame(drows).round(3).to_string(index=False))
    print("\n=== CALIBRATION ===");  print(json.dumps(cal, indent=2))
    print(f"\n=== CONFIDENT MISSES (conf>=0.60): {len(hce)} rows ===")
    print(hce[["date", "state_now", "true_label", "predicted_label", "confidence"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
