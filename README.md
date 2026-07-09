# CS 6320 Assignment 5 — Ryan Poppe

**Generalization and Trustworthy Evaluation — NOAA ENSO +3-month forecasting (portfolio work).**

This is **portfolio work**, not practice work. It evaluates the *initial model
candidate* that my Assignment 4 charter scheduled for this assignment:
multinomial logistic regression (with a small gradient-boosted tree comparison)
on the locked ENSO lagged-feature table, against the persistence and climatology
baselines, using the chronological split fixed in Assignment 4.

Writeup: `writeups/Ryan-Poppe-assignment-5-writeup.md` (Part A + Part B).

## Layout

```
ut-cs6320-assignment-05/
├── enso_common.py            # load locked table, feature set, splits, metrics, baselines, ECE
├── split_audit.py            # split counts/balance/ranges/coverage + leakage re-check  -> outputs/
├── train_models.py           # baselines, logreg, validation+learning curves, L2 intervention, GBT, walk-forward
├── error_calibration.py      # confusion, per-class, regime/decade slices, calibration  -> outputs/
├── make_plots.py             # all 9 PNGs                                               -> outputs/plots/
├── data/
│   ├── enso_features_monthly.csv   # verbatim copy of the A4 locked feature table (917 rows)
│   └── DATA_DICTIONARY.md
├── outputs/                  # all metric CSVs, JSON summaries, predictions, plots/
└── writeups/Ryan-Poppe-assignment-5-writeup.md
```

## Run evidence

```bash
cd ut-cs6320-assignment-05
python3 split_audit.py          # -> outputs/split_*.csv, leakage_recheck.json
python3 train_models.py         # -> outputs/{baselines,model}_metrics.csv, *_Ccurve.csv,
                                #    logreg_learning_curve.csv, intervention_before_after.csv,
                                #    test_predictions_{logreg,gbt}.csv, walkforward_folds.csv, run_summary.json
python3 error_calibration.py    # -> outputs/{confusion,per_class,slice_*,calibration_*}.csv, high_confidence_errors.csv
python3 make_plots.py           # -> outputs/plots/*.png
```

A full captured console log of the three analysis scripts is in
`outputs/run_log.txt`.

- **Data split:** strictly chronological (from the A4 `split` column): train ≤ 2004
  (648 months), validation 2005–2014 (120), test ≥ 2015 (131). Never shuffled.
- **Seed:** `6320` (`enso_common.SEED`); set on every estimator. lbfgs logistic
  regression is deterministic; `HistGradientBoostingClassifier` uses the seed for
  its internal early-stopping validation split, so runs reproduce exactly.
- **Environment:** Python 3, scikit-learn 1.7, numpy 2.2, pandas 2.3, matplotlib.
  No network; everything reads `data/enso_features_monthly.csv`.

## Headline result

| model | test macro-F1 | test bal-acc | beats persistence? |
|---|---|---|---|
| persistence (baseline) | 0.516 | 0.514 | — |
| climatology (baseline) | 0.314 | 0.395 | no |
| **logistic regression (reported)** | **0.649** | **0.641** | **yes (+0.133)** |
| gradient-boosted tree | 0.600 | 0.601 | yes |
| degree-2 logreg + L2 (intervention probe) | 0.568 | 0.567 | yes, but worse than plain |

Walk-forward (11 expanding-window folds): logreg macro-F1 **0.527 ± 0.145** vs
persistence **0.336 ± 0.094**; logreg wins **every fold**, mean margin **+0.191**.
The single-split 0.649 is optimistic relative to the 0.527 fold mean.
