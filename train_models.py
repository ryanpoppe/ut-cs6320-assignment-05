#!/usr/bin/env python3
"""
Train and evaluate the Assignment 5 initial model candidate.

Pipeline (one main model + one focused intervention + small comparisons):
  1. Baselines (persistence, climatology) on train/val/test            -> baselines_metrics.csv
  2. Main model: multinomial logistic regression on 12 lagged features
       - validation curve over L2 strength C                          -> logreg_plain_Ccurve.csv
       - chronological training-size learning curve                   -> logreg_learning_curve.csv
       - refit at validation-selected C*, eval val/test               -> model_metrics.csv
       - test-set predictions + probabilities                         -> test_predictions_logreg.csv
  3. Intervention: degree-2 polynomial expansion (capacity probe) with
       L2 strength selected on validation                             -> logreg_poly_Ccurve.csv
       before (weak L2) vs after (val-selected L2)                    -> intervention_before_after.csv
  4. Comparison: HistGradientBoosting (charter's "small GBT")         -> model_metrics.csv (+ preds)
  5. Walk-forward expanding-window eval (logreg vs persistence)       -> walkforward_folds.csv

Seed 6320 everywhere. No network.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.compose import ColumnTransformer

import enso_common as ec

warnings.filterwarnings("ignore")
OUT = ec.ROOT / "outputs"
OUT.mkdir(exist_ok=True)
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]


# --------------------------------------------------------------- pipelines ----
def plain_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("pre", ec.make_preprocessor()),
        ("clf", LogisticRegression(C=C, max_iter=5000, multi_class="multinomial",
                                   solver="lbfgs", random_state=ec.SEED)),
    ])


def poly_pipeline(C: float, degree: int = 2) -> Pipeline:
    num = Pipeline([
        ("sc1", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("sc2", StandardScaler()),
    ])
    pre = ColumnTransformer([
        ("num", num, ec.NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", categories=[ec.CLASSES]),
         ec.CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(C=C, max_iter=5000, multi_class="multinomial",
                                   solver="lbfgs", random_state=ec.SEED)),
    ])


def fit_eval(pipe, tr, va, te):
    Xtr, ytr = tr, tr["target_state"]
    pipe.fit(Xtr, ytr)
    out = {}
    for name, s in [("train", tr), ("val", va), ("test", te)]:
        yp = pipe.predict(s)
        pp = pipe.predict_proba(s)
        out[name] = ec.metric_block(s["target_state"], yp)
        out[name]["log_loss"] = float(log_loss(s["target_state"], pp, labels=ec.CLASSES))
    return pipe, out


def predictions_frame(pipe, frame) -> pd.DataFrame:
    proba = pipe.predict_proba(frame)
    pred = pipe.predict(frame)
    df = pd.DataFrame({
        "date": frame["date"].values, "year": frame["year"].values,
        "decade": frame["decade"].values, "state_now": frame["state_now"].values,
        "regime": frame["regime"].values, "is_transition": frame["is_transition"].values,
        "true_label": frame["target_state"].values, "predicted_label": pred,
    })
    for i, c in enumerate(ec.CLASSES):
        df[f"p_{c.replace(' ', '_')}"] = proba[:, i]
    df["confidence"] = proba.max(axis=1)
    df["correct"] = df["true_label"] == df["predicted_label"]
    return df


# ----------------------------------------------------------- C / lc curves ----
def validation_curve_over_C(builder, tr, va, tag) -> tuple[pd.DataFrame, float]:
    rows = []
    for C in C_GRID:
        pipe = builder(C)
        pipe.fit(tr, tr["target_state"])
        ytr_p, yva_p = pipe.predict(tr), pipe.predict(va)
        rows.append({
            "C": C,
            "train_macro_f1": ec.macro_f1(tr["target_state"], ytr_p),
            "val_macro_f1": ec.macro_f1(va["target_state"], yva_p),
            "train_logloss": float(log_loss(tr["target_state"], pipe.predict_proba(tr), labels=ec.CLASSES)),
            "val_logloss": float(log_loss(va["target_state"], pipe.predict_proba(va), labels=ec.CLASSES)),
            "train_bal_acc": ec.balanced_acc(tr["target_state"], ytr_p),
            "val_bal_acc": ec.balanced_acc(va["target_state"], yva_p),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"logreg_{tag}_Ccurve.csv", index=False)
    Cstar = float(df.loc[df["val_macro_f1"].idxmax(), "C"])
    return df, Cstar


def learning_curve_chrono(C, tr, va) -> pd.DataFrame:
    """Chronological expanding fraction of TRAIN; evaluate on fixed VAL."""
    tr_sorted = tr.sort_values("t").reset_index(drop=True)
    rows = []
    for frac in [0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0]:
        k = max(40, int(len(tr_sorted) * frac))
        sub = tr_sorted.iloc[:k]
        pipe = plain_pipeline(C).fit(sub, sub["target_state"])
        rows.append({
            "train_fraction": frac, "train_rows": len(sub),
            "train_macro_f1": ec.macro_f1(sub["target_state"], pipe.predict(sub)),
            "val_macro_f1": ec.macro_f1(va["target_state"], pipe.predict(va)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "logreg_learning_curve.csv", index=False)
    return df


# --------------------------------------------------------------- walk fwd ----
def walk_forward(C, m) -> pd.DataFrame:
    """Expanding-window: 2-year test blocks from 2005; train on all earlier rows."""
    rows = []
    blocks = [(y, y + 1) for y in range(2005, 2025, 2)] + [(2025, 2025)]
    for (y0, y1) in blocks:
        train = m[m["year"] < y0]
        test = m[(m["year"] >= y0) & (m["year"] <= y1)]
        if len(test) < 8 or train["target_state"].nunique() < 3:
            continue
        pipe = plain_pipeline(C).fit(train, train["target_state"])
        yp = pipe.predict(test)
        rows.append({
            "fold": f"{y0}-{y1}", "train_rows": len(train), "test_rows": len(test),
            "model_macro_f1": ec.macro_f1(test["target_state"], yp),
            "model_bal_acc": ec.balanced_acc(test["target_state"], yp),
            "persist_macro_f1": ec.macro_f1(test["target_state"], ec.persistence_pred(test)),
            "persist_bal_acc": ec.balanced_acc(test["target_state"], ec.persistence_pred(test)),
        })
    df = pd.DataFrame(rows)
    df["model_minus_persist_f1"] = df["model_macro_f1"] - df["persist_macro_f1"]
    df.to_csv(OUT / "walkforward_folds.csv", index=False)
    return df


# ------------------------------------------------------------------- main ----
def main() -> None:
    m = ec.load_modeling_frame()
    tr, va, te = ec.split_frames(m)
    summary = {"seed": ec.SEED, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}

    # 1. baselines
    clim = ec.climatology_lookup(tr)
    base_rows = []
    for name, s in [("train", tr), ("val", va), ("test", te)]:
        for bname, yp in [("persistence", ec.persistence_pred(s)),
                          ("climatology", ec.climatology_pred(s, clim))]:
            mb = ec.metric_block(s["target_state"], yp)
            mb.update({"split": name, "model": bname})
            base_rows.append(mb)
    base = pd.DataFrame(base_rows)
    base.to_csv(OUT / "baselines_metrics.csv", index=False)
    test_persist_f1 = float(base[(base.split == "test") & (base.model == "persistence")]["macro_f1"].iloc[0])
    summary["test_persistence_macro_f1"] = test_persist_f1

    # 2. main model: plain logreg
    cdf, Cstar = validation_curve_over_C(plain_pipeline, tr, va, "plain")
    summary["logreg_plain_Cstar"] = Cstar
    pipe_main, main_metrics = fit_eval(plain_pipeline(Cstar), tr, va, te)
    lc = learning_curve_chrono(Cstar, tr, va)
    preds_test = predictions_frame(pipe_main, te)
    preds_test.to_csv(OUT / "test_predictions_logreg.csv", index=False)

    # 3. intervention: degree-2 poly + L2 strength selection
    pdf, Cstar_poly = validation_curve_over_C(poly_pipeline, tr, va, "poly")
    summary["logreg_poly_Cstar"] = Cstar_poly
    C_weak = 300.0  # weak regularization -> the "before" (overfit) condition
    _, before = fit_eval(poly_pipeline(C_weak), tr, va, te)
    _, after = fit_eval(poly_pipeline(Cstar_poly), tr, va, te)
    ba_rows = []
    for label, C, mm in [("poly_weakL2_before", C_weak, before),
                         ("poly_selL2_after", Cstar_poly, after)]:
        for split in ["train", "val", "test"]:
            r = {"config": label, "C": C, "split": split}
            r.update(mm[split]); ba_rows.append(r)
    pd.DataFrame(ba_rows).to_csv(OUT / "intervention_before_after.csv", index=False)

    # 4. GBT comparison (small; uses internal early stopping on a val fraction)
    gbt = HistGradientBoostingClassifier(
        max_depth=3, max_iter=300, learning_rate=0.05, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.2, n_iter_no_change=20,
        random_state=ec.SEED)
    gbt_pipe, gbt_metrics = fit_eval(
        Pipeline([("pre", ec.make_preprocessor()), ("clf", gbt)]), tr, va, te)
    predictions_frame(gbt_pipe, te).to_csv(OUT / "test_predictions_gbt.csv", index=False)
    summary["gbt_iterations"] = int(gbt_pipe.named_steps["clf"].n_iter_)

    # consolidated model metrics table
    rows = []
    for model, mm in [("logreg_plain", main_metrics),
                      ("logreg_poly_selL2", after),
                      ("gbt", gbt_metrics)]:
        for split in ["train", "val", "test"]:
            r = {"model": model, "split": split}; r.update(mm[split]); rows.append(r)
    # add baselines for the test row context
    for bname in ["persistence", "climatology"]:
        for split in ["train", "val", "test"]:
            br = base[(base.split == split) & (base.model == bname)].iloc[0].to_dict()
            rows.append({"model": bname, "split": split,
                         **{k: br[k] for k in br if k not in ("split", "model")}})
    pd.DataFrame(rows).to_csv(OUT / "model_metrics.csv", index=False)

    # 5. walk-forward
    wf = walk_forward(Cstar, m)
    summary["walkforward"] = {
        "n_folds": int(len(wf)),
        "model_macro_f1_mean": round(float(wf["model_macro_f1"].mean()), 3),
        "model_macro_f1_std": round(float(wf["model_macro_f1"].std()), 3),
        "persist_macro_f1_mean": round(float(wf["persist_macro_f1"].mean()), 3),
        "persist_macro_f1_std": round(float(wf["persist_macro_f1"].std()), 3),
        "mean_model_minus_persist": round(float(wf["model_minus_persist_f1"].mean()), 3),
        "folds_model_beats_persist": int((wf["model_minus_persist_f1"] > 0).sum()),
    }
    summary["test_logreg_macro_f1"] = round(main_metrics["test"]["macro_f1"], 3)
    summary["test_gbt_macro_f1"] = round(gbt_metrics["test"]["macro_f1"], 3)
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2))

    # console
    pd.set_option("display.width", 160)
    print("=== BASELINES (test) ===")
    print(base[base.split == "test"].to_string(index=False))
    print(f"\n=== PLAIN LOGREG validation curve over C (C*={Cstar}) ===")
    print(cdf.round(3).to_string(index=False))
    print("\n=== LEARNING CURVE (chronological train fraction) ===")
    print(lc.round(3).to_string(index=False))
    print(f"\n=== POLY (degree2) validation curve over C (C*={Cstar_poly}) ===")
    print(pdf.round(3).to_string(index=False))
    print("\n=== MODEL METRICS (key splits) ===")
    mm_df = pd.DataFrame(rows)
    print(mm_df[mm_df.split == "test"].round(3).to_string(index=False))
    print("\n=== WALK-FORWARD ===")
    print(wf.round(3).to_string(index=False))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
