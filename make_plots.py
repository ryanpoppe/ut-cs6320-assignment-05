#!/usr/bin/env python3
"""
Generate all Assignment 5 plots from the saved outputs/ artifacts.

Writes PNGs into outputs/plots/:
  split_target_balance.png        - class fractions by split (split-distribution)
  logreg_plain_Ccurve.png         - train vs val macro-F1 over L2 strength (plain)
  logreg_learning_curve.png       - train vs val macro-F1 over training-set size
  intervention_poly_Ccurve.png    - overfitting + L2 intervention (the before/after)
  confusion_logreg.png            - test confusion matrix
  per_class_recall.png            - per-class recall, logreg vs persistence
  slice_by_regime.png             - transition vs persistence-consistent
  walkforward.png                 - per-fold macro-F1, model vs persistence
  calibration_reliability.png     - reliability diagram, logreg vs gbt
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import enso_common as ec

OUT = ec.ROOT / "outputs"
P = OUT / "plots"
P.mkdir(parents=True, exist_ok=True)
BAR = "#2c6fbb"; ORANGE = "#e07b39"; GREY = "#888888"; GREEN = "#3a9b6e"
plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25,
                     "font.size": 10})


def split_balance():
    bal = pd.read_csv(OUT / "split_target_balance.csv")
    fr = bal[[f"{c}_frac" for c in ec.CLASSES]].to_numpy()
    splits = bal["split"].tolist()
    x = np.arange(len(splits)); w = 0.25
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, c in enumerate(ec.CLASSES):
        ax.bar(x + (i - 1) * w, fr[:, i], w, label=c)
    ax.set_xticks(x); ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylabel("fraction of split"); ax.set_ylim(0, 0.65)
    ax.set_title("Target (+3mo ENSO state) distribution by chronological split")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(P / "split_target_balance.png"); plt.close(fig)


def plain_ccurve():
    d = pd.read_csv(OUT / "logreg_plain_Ccurve.csv")
    cstar = d.loc[d["val_macro_f1"].idxmax(), "C"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogx(d["C"], d["train_macro_f1"], "o-", color=BAR, label="train macro-F1")
    ax.semilogx(d["C"], d["val_macro_f1"], "s-", color=ORANGE, label="validation macro-F1")
    ax.axvline(cstar, color=GREEN, ls="--", lw=1.5, label=f"selected C*={cstar}")
    ax.set_xlabel("L2 inverse strength  C  (small = stronger regularization)")
    ax.set_ylabel("macro-F1"); ax.set_ylim(0.4, 0.8)
    ax.set_title("Plain logistic regression: validation curve over L2 strength\n"
                 "(small train/val gap -> plausible generalization, not overfitting)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(P / "logreg_plain_Ccurve.png"); plt.close(fig)


def learning_curve():
    d = pd.read_csv(OUT / "logreg_learning_curve.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(d["train_rows"], d["train_macro_f1"], "o-", color=BAR, label="train macro-F1")
    ax.plot(d["train_rows"], d["val_macro_f1"], "s-", color=ORANGE, label="validation macro-F1")
    ax.set_xlabel("training rows (chronological, earliest first)")
    ax.set_ylabel("macro-F1"); ax.set_ylim(0.4, 0.85)
    ax.set_title("Learning curve over training-set size (validation fixed)\n"
                 "validation rises and converges toward train -> more data still helps")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(P / "logreg_learning_curve.png"); plt.close(fig)


def poly_intervention():
    d = pd.read_csv(OUT / "logreg_poly_Ccurve.csv")
    cstar = d.loc[d["val_macro_f1"].idxmax(), "C"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    a1.semilogx(d["C"], d["train_macro_f1"], "o-", color=BAR, label="train")
    a1.semilogx(d["C"], d["val_macro_f1"], "s-", color=ORANGE, label="validation")
    a1.axvline(cstar, color=GREEN, ls="--", lw=1.5, label=f"selected C*={cstar}")
    a1.set_xlabel("L2 inverse strength C"); a1.set_ylabel("macro-F1"); a1.set_ylim(0.5, 0.85)
    a1.set_title("Degree-2 model: macro-F1\n(train >> val as L2 weakens = overfitting)")
    a1.legend(fontsize=8)
    a2.semilogx(d["C"], d["train_logloss"], "o-", color=BAR, label="train")
    a2.semilogx(d["C"], d["val_logloss"], "s-", color=ORANGE, label="validation")
    a2.axvline(cstar, color=GREEN, ls="--", lw=1.5, label=f"selected C*={cstar}")
    a2.set_xlabel("L2 inverse strength C"); a2.set_ylabel("log-loss")
    a2.set_title("Degree-2 model: log-loss\n(val loss climbs as L2 weakens; L2 fixes it)")
    a2.legend(fontsize=8)
    fig.suptitle("Intervention — L2 weight decay on a capacity-expanded (degree-2) model",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(P / "intervention_poly_Ccurve.png"); plt.close(fig)


def confusion_plot():
    cm = pd.read_csv(OUT / "confusion_logreg.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(cm.to_numpy(), cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(ec.CLASSES, rotation=20)
    ax.set_yticks(range(3)); ax.set_yticklabels(ec.CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (+3mo)")
    for i in range(3):
        for j in range(3):
            v = cm.to_numpy()[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.to_numpy().max() / 2 else "black", fontsize=12)
    ax.set_title("Test confusion — logistic regression\n(22 La Nina -> Neutral: the key failure)")
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    fig.savefig(P / "confusion_logreg.png"); plt.close(fig)


def per_class_recall():
    d = pd.read_csv(OUT / "per_class_logreg_vs_persist.csv")
    piv = d.pivot(index="class", columns="model", values="recall").reindex(ec.CLASSES)
    x = np.arange(3); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.bar(x - w/2, piv["persistence"], w, color=GREY, label="persistence")
    ax.bar(x + w/2, piv["logreg"], w, color=BAR, label="logreg")
    ax.set_xticks(x); ax.set_xticklabels(ec.CLASSES)
    ax.set_ylabel("recall"); ax.set_ylim(0, 1.0)
    ax.set_title("Per-class recall: logreg vs persistence\n"
                 "(logreg wins El Nino/Neutral; LOSES on La Nina recall)")
    for i in range(3):
        ax.text(x[i]-w/2, piv["persistence"].iloc[i]+0.02, f"{piv['persistence'].iloc[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i]+w/2, piv["logreg"].iloc[i]+0.02, f"{piv['logreg'].iloc[i]:.2f}", ha="center", fontsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(P / "per_class_recall.png"); plt.close(fig)


def slice_regime():
    d = pd.read_csv(OUT / "slice_by_regime.csv")
    x = np.arange(len(d)); w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.bar(x - w/2, d["persist_macro_f1"], w, color=GREY, label="persistence")
    ax.bar(x + w/2, d["logreg_macro_f1"], w, color=BAR, label="logreg")
    ax.set_xticks(x); ax.set_xticklabels([f"{r}\n(n={n})" for r, n in zip(d["regime"], d["n"])])
    ax.set_ylabel("macro-F1"); ax.set_ylim(0, 1.05)
    ax.set_title("Where the edge comes from: regime-transition slice\n"
                 "(model catches ~half of transitions persistence misses entirely)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(P / "slice_by_regime.png"); plt.close(fig)


def walkforward_plot():
    d = pd.read_csv(OUT / "walkforward_folds.csv")
    x = np.arange(len(d)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.bar(x - w/2, d["persist_macro_f1"], w, color=GREY, label="persistence")
    ax.bar(x + w/2, d["model_macro_f1"], w, color=BAR, label="logreg")
    ax.axhline(d["model_macro_f1"].mean(), color=BAR, ls="--", lw=1,
               label=f"logreg mean={d['model_macro_f1'].mean():.2f}")
    ax.axhline(d["persist_macro_f1"].mean(), color=GREY, ls="--", lw=1,
               label=f"persist mean={d['persist_macro_f1'].mean():.2f}")
    ax.set_xticks(x); ax.set_xticklabels(d["fold"], rotation=35, fontsize=8)
    ax.set_ylabel("macro-F1"); ax.set_ylim(0, 0.9)
    ax.set_title("Walk-forward (expanding window): logreg beats persistence every fold,\n"
                 "but fold-to-fold variance is large (std 0.15) — single split is optimistic")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(P / "walkforward.png"); plt.close(fig)


def calibration_plot():
    lg = pd.read_csv(OUT / "calibration_logreg.csv").dropna()
    gb = pd.read_csv(OUT / "calibration_gbt.csv").dropna()
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="perfect calibration")
    ax.plot(lg["avg_confidence"], lg["accuracy"], "o-", color=BAR, label="logreg (ECE 0.083)")
    ax.plot(gb["avg_confidence"], gb["accuracy"], "s-", color=ORANGE, label="gbt (ECE 0.093)")
    ax.set_xlabel("mean predicted confidence (bin)"); ax.set_ylabel("empirical accuracy (bin)")
    ax.set_xlim(0.2, 1); ax.set_ylim(0.2, 1)
    ax.set_title("Reliability diagram (test top-class confidence)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(P / "calibration_reliability.png"); plt.close(fig)


def main():
    split_balance(); plain_ccurve(); learning_curve(); poly_intervention()
    confusion_plot(); per_class_recall(); slice_regime(); walkforward_plot()
    calibration_plot()
    print("wrote plots:", sorted(p.name for p in P.glob("*.png")))


if __name__ == "__main__":
    main()
