# Ryan Poppe

# Assignment 5 — Generalization and Trustworthy Evaluation

This document has two labeled parts. **Part A** evaluates my portfolio project's
*initial model candidate* and its generalization behavior. **Part B** traces the
evidence back to my Assignment 4 charter and dataset audit and makes a bounded
reliability judgment.

This is **portfolio work, not practice work.** My Assignment 4 charter scheduled
exactly this step for Assignment 5: "multinomial logistic regression and a small
gradient-boosted tree on lagged features; chronological + first walk-forward
evaluation against both baselines; per-class recall and confusion matrices;
calibration check." Nothing about the dataset, target, split, metric, or baseline
has changed from Assignment 4; I reuse the locked feature table and split verbatim.
The model here is an **initial candidate, not the final recommendation.**

---

## Run evidence and reproducibility

**Dataset.** The locked Assignment 4 feature table
`data/enso_features_monthly.csv` (917 monthly rows 1950-01 → 2026-05, copied
verbatim from `ut-cs6320-assignment-04/datasets/processed/`). Modeling rows are
the 899 months with full core features and a known +3-month target; of these the
chronological split assigns **648 train / 120 validation / 131 test**.

**Task / target.** Given ENSO index values available at issue month `t`, predict
the 3-class ENSO state at `t+3` (El Niño / La Niña / Neutral), labeled from NOAA's
±0.5 °C ONI thresholds (`target_state`).

**Model evaluated.** Multinomial logistic regression (L2-penalized, lbfgs) on 12
leakage-controlled numeric features plus the one-hot current-state categorical
`state_now`. A `HistGradientBoostingClassifier` is the charter's "small GBT"
comparison. Features are standardized on **train statistics only** inside a
scikit-learn `Pipeline`; the one-hot encoder is fixed to the three known classes.
MEI.v2 is deliberately held back (blank before 1979) and is named as the next
feature to test, not part of this candidate.

**Seed / determinism.** Seed `6320` on every estimator. lbfgs logistic regression
is deterministic; the GBT uses the seed for its internal early-stopping split, so
all numbers reproduce exactly.

**Commands.**

```bash
cd ut-cs6320-assignment-05
python3 split_audit.py        # split evidence + leakage re-check
python3 train_models.py       # baselines, logreg, curves, L2 intervention, GBT, walk-forward
python3 error_calibration.py  # confusion, per-class, slices, calibration
python3 make_plots.py         # all PNGs
```

**Artifacts** (all under `outputs/`): `split_*.csv`, `leakage_recheck.json`,
`baselines_metrics.csv`, `model_metrics.csv`, `logreg_plain_Ccurve.csv`,
`logreg_poly_Ccurve.csv`, `logreg_learning_curve.csv`,
`intervention_before_after.csv`, `walkforward_folds.csv`,
`test_predictions_{logreg,gbt}.csv`, `confusion_logreg.csv`,
`per_class_logreg_vs_persist.csv`, `slice_by_{regime,decade}.csv`,
`calibration_{logreg,gbt}.csv`, `calibration_summary.json`,
`high_confidence_errors.csv`, `run_summary.json`, `run_log.txt`, and nine plots in
`outputs/plots/`.

---

# Part A — Model Evaluation and Generalization Evidence

## A1. What is being evaluated

The task is a 3-class temporal forecast (above). The aggregate metrics, fixed in
the Assignment 4 charter, are **macro-F1** and **balanced accuracy** (not raw
accuracy, because the classes are imbalanced toward Neutral and the planner cares
about the minority El Niño / La Niña events), plus **per-class recall**. Every
number is reported against two non-trivial baselines: **persistence**
(predict `state(t+3) = state(now)`, strong because the indices are
autocorrelated) and **seasonal climatology** (per-month base rate from train).

## A2. Split strategy and why it fits the intended use

The intended user is a seasonal climate-risk planner who, at month `t`, wants an
early read on the tropical Pacific three months out. The honest test of that is:
*train on the past, forecast the future you have not seen.* The split is therefore
**strictly chronological** — train ≤ 2004, validation 2005–2014, test ≥ 2015 — and
is **never shuffled.**

This is not a stylistic choice; it is forced by the dominant risk in the audit.
Adjacent months are highly autocorrelated, so a random split would place month
`t-1` in train and month `t` in test and leak the answer. A chronological split is
the only one whose error estimate corresponds to how the model would actually be
used. It also matches the entity structure: there are no repeated entities or
groups to overlap (one row per month), so the relevant leakage axis is purely
temporal. The test set was deliberately chosen to cover the recent strong events
(2015–16 El Niño, 2020–23 La Niña), which is where a forecaster is judged.

**Where the split is still weak:** the test block is one contiguous decade, so a
single test macro-F1 reflects whatever events happened to fall in 2015–2025. I
address this directly in A5 with walk-forward folds, which is the right way to see
through a lucky or unlucky single split.

## A3. Evidence that the split is valid

Beyond the rationale, here is the audit (`split_audit.py` →
`outputs/split_*.csv`, `leakage_recheck.json`).

**Counts and how created.** The `split` column was created in Assignment 4 by a
fixed date rule (train ≤ 2004, val 2005–2014, test ≥ 2015) and is reused
unchanged:

| split | rows | percent | months | first | last |
|---|---|---|---|---|---|
| train | 648 | 72.1% | 1951-01 | 1951-01 | 2004-12 |
| val | 120 | 13.3% | — | 2005-01 | 2014-12 |
| test | 131 | 14.6% | — | 2015-01 | 2025-11 |

**Target distribution by split** (the plausibility check):

| split | El Niño | La Niña | Neutral | (fractions) |
|---|---|---|---|---|
| train | 186 | 162 | 300 | .29 / .25 / .46 |
| val | 19 | 40 | 61 | .16 / .33 / .51 |
| test | 40 | 39 | 52 | .31 / .30 / .40 |

![Target distribution by split](../outputs/plots/split_target_balance.png)

All three classes appear in every split, and `state_now` category coverage shows
**zero unseen categories** in val or test — so the model is never asked to score a
state it never trained on. The class mix does drift: validation is unusually
El-Niño-poor (16%) and Neutral-heavy, while test is the most balanced block. This
is expected for chronological climate splits (different decades had different ENSO
activity) and is itself a representativeness finding I carry into Part B.

**Leakage re-check.** `leakage_recheck.json` re-runs the Assignment 4 assertions
against this table and all pass: targets equal the true `t+3` values
(`target_n34=t+3`, `target_oni=t+3`), the rolling mean is strictly trailing
(`roll3_is_trailing`), lags use past-only data (`lag3_is_past`), and the forbidden
columns (`oni_center`, all `target_*`) are confirmed **absent from the feature
set** (`no_forbidden_features`). `"all_passed": true`.

## A4. Aggregate metrics versus baselines

Test-split results (`outputs/model_metrics.csv`):

| model | accuracy | balanced acc | **macro-F1** | recall ElNiño | recall LaNiña | recall Neutral | log-loss |
|---|---|---|---|---|---|---|---|
| persistence (baseline) | 0.504 | 0.514 | 0.516 | 0.625 | 0.513 | 0.404 | — |
| climatology (baseline) | 0.443 | 0.395 | 0.314 | 0.300 | 0.000 | 0.885 | — |
| **logistic regression (reported)** | **0.656** | **0.641** | **0.649** | 0.725 | 0.410 | 0.788 | 0.700 |
| gradient-boosted tree | 0.618 | 0.601 | 0.600 | 0.725 | 0.308 | 0.769 | 0.737 |

The reported logistic regression beats persistence by **+0.133 macro-F1** (0.649
vs 0.516) and clears the charter's success target of macro-F1 ≳ 0.57. It also beats
climatology decisively. The GBT also beats persistence but trails logistic
regression and is more overconfident (A8), so logistic regression is the candidate
I carry forward. The aggregate score looks good — but the rest of Part A is about
not trusting it on its own, which is exactly where it gets interesting.

## A5. Training-versus-validation behavior, and the diagnosis

I compared training and validation behavior two ways, because logistic regression
is not trained "over epochs" in a way that makes an epoch curve meaningful, but it
*is* naturally traced **over the regularization setting** and **over training-set
size** — both of which the assignment explicitly accepts.

**Validation curve over L2 strength** (`logreg_plain_Ccurve.csv`). I swept the
inverse-strength `C` from 0.001 (very strong regularization) to 300 (almost none),
recording train and validation macro-F1 at each.

![Plain validation curve](../outputs/plots/logreg_plain_Ccurve.png)

Training macro-F1 is essentially flat at ≈0.71–0.73 across the whole range;
validation rises from 0.45 at extreme regularization, peaks at **0.680 at C=0.03**,
and then sits at ≈0.672 for all weaker regularization. The **train/validation gap
is small (≈0.03–0.06) and stable.** That shape is the signature of **plausible
generalization with a mild bias floor**, *not* overfitting: if the plain model
were overfitting, weak regularization (large C) would drive training up and
validation down, and it does not. I selected **C\* = 0.03** on validation macro-F1
(per the charter's metric plan) and note the model is robust — any C in [0.03, 300]
gives essentially the same validation score.

**Learning curve over training-set size** (`logreg_learning_curve.csv`), built
chronologically (earliest months first) with the validation split fixed:

![Learning curve](../outputs/plots/logreg_learning_curve.png)

Validation macro-F1 climbs from 0.57 at 20% of train to 0.69 near full train, while
training macro-F1 stays ≈0.72–0.79 and the two converge toward each other. A still-
rising validation curve that is approaching (not far below) the training curve says
the model is **slightly data-limited, not variance-limited** — more history would
likely help a little, and the remaining gap is small. This corroborates the
"plausible generalization / mild bias" diagnosis from the C curve.

**Walk-forward robustness.** A single contiguous test block (A2's weakness) can be
lucky or unlucky, so I also ran an **expanding-window walk-forward**
(`walkforward_folds.csv`): 11 two-year test blocks from 2005 to 2025, each trained
only on the months strictly before it, scoring the model and persistence on the
same block.

![Walk-forward](../outputs/plots/walkforward.png)

The model beats persistence in **all 11 folds** (mean margin +0.191 macro-F1), so
the edge is not a single-split artifact. But the fold-to-fold spread is **large** —
model macro-F1 **0.527 ± 0.145** (range 0.28–0.78) versus persistence
**0.336 ± 0.094** — and the single-split test score (0.649) sits well *above* the
fold mean (0.527). The right reading is therefore "robustly beats persistence, but
the *level* is uncertain and the single number is optimistic" — a direct view of
the small-effective-sample instability the audit warned about, and exactly why I do
not trust one aggregate score.

**Diagnosis.** For the plain 12-feature model the evidence points to **plausible
generalization**: small, stable train/validation gap; flat response to
regularization; a learning curve that converges rather than diverges; and a
consistent (if variable) walk-forward win over persistence. The binding constraint
is not overfitting but (a) the irreducible difficulty of a +3-month forecast and
(b) the small number of independent ENSO events. There is no leakage signal — the
metrics are *plausible*, not implausibly good (contrast the Assignment 4 Case 3
leak, which produced a fictional 33-second error).

## A6. Generalization intervention: L2 weight decay on a capacity probe

Because the plain model is not overfitting, applying regularization *to it* would
be a near no-op and would not demonstrate anything. So I made the intervention
diagnostic: I **deliberately added capacity** — a degree-2 polynomial expansion of
the 12 numeric features (≈90 features, interactions + squares) — to create a model
that *can* overfit 648 rows, and then used my one focused intervention, **L2 weight
decay strength selected on validation**, to control it. This mirrors Assignment 4
Case 2 (capacity + features → overfit → weight decay) and directly tests the
audit's small-effective-sample risk.

![Intervention: L2 on degree-2 model](../outputs/plots/intervention_poly_Ccurve.png)

**Before (weak L2, C = 300).** The degree-2 model overfits exactly as predicted:
training macro-F1 rises to **0.806** while validation sits at **0.627**, and the
right panel shows the textbook signature — training log-loss falls to **0.447**
while **validation log-loss climbs to 0.932** as L2 is removed. On test this is the
worst calibration of any model: **test log-loss 1.104.**

**After (validation-selected L2, C = 1.0).** The intervention reins it in:
validation log-loss drops **0.932 → 0.830**, **test log-loss drops 1.104 → 0.973**
(−12%), and validation macro-F1 improves **0.627 → 0.663**, while training barely
moves (0.806 → 0.800). The train/validation macro-F1 gap narrows from 0.18 to 0.14.

**What changed, and the real lesson.** L2 did what regularization should: it
mostly fixed the *probability quality* (log-loss) and the overfit gap, with a
smaller macro-F1 gain — a good example of an intervention that improves
trustworthiness (calibrated probabilities, smaller gap) more than it moves the
headline metric. But the decisive comparison is across models, not within the
degree-2 family: even the **regularized** degree-2 model reaches only **test
macro-F1 0.568**, well below the **plain** model's **0.649**. The added capacity
buys nothing here. The trustworthy conclusion is **model simplification**: the
simple 12-feature model is the right capacity for this small-effective-sample
problem, and that is the model I report. (Note one honest nuance: validation
*macro-F1* selects C=1.0, while validation *log-loss* would prefer ≈C=0.03 — i.e.
slightly stronger regularization; both agree the weak-L2 end is overfit.)

## A7. Error analysis beyond the aggregate

The aggregate macro-F1 (0.649) hides where the model works and where it fails.

**Confusion matrix** (`confusion_logreg.csv`, test):

![Confusion matrix](../outputs/plots/confusion_logreg.png)

|  | pred El Niño | pred La Niña | pred Neutral |
|---|---|---|---|
| **true El Niño** | 29 | 0 | 11 |
| **true La Niña** | 1 | **16** | **22** |
| **true Neutral** | 7 | 4 | 41 |

The dominant error is unmistakable: **22 of 39 La Niña months are predicted as
Neutral.** The model systematically *under-calls La Niña*, defaulting to Neutral.

**Per-class, model vs persistence** (`per_class_logreg_vs_persist.csv`):

![Per-class recall](../outputs/plots/per_class_recall.png)

| class | logreg recall | persist recall | logreg precision | logreg F1 | persist F1 |
|---|---|---|---|---|---|
| El Niño | **0.725** | 0.625 | 0.784 | 0.753 | 0.649 |
| La Niña | **0.410** | 0.513 | 0.800 | 0.542 | 0.500 |
| Neutral | **0.788** | 0.404 | 0.554 | 0.651 | 0.400 |

This is the single most important finding in Part A: **the model's macro-F1 win is
real but uneven.** It beats persistence handily on El Niño and Neutral, but it is
*worse than persistence at catching La Niña* (recall 0.41 vs 0.51) — it is highly
precise when it does say La Niña (0.80) but fires too rarely. A reviewer who looked
only at macro-F1 (0.649 vs 0.516) would miss that the model degrades the minority
class the planner most needs to anticipate. (It still beats *climatology*, whose La
Niña recall is 0.000, so the charter's "above climatology" bar is met — but the
honest bar is persistence, and there it loses on La Niña.)

**Regime-transition slice** (`slice_by_regime.csv`) — the charter explicitly asked
for error analysis around transitions, and it explains the whole result. I split
the test set into months where the +3-month state *equals* the current state
("persistence-consistent") versus months where it *changed* ("transition"):

![Regime slice](../outputs/plots/slice_by_regime.png)

| slice | n | logreg macro-F1 | persistence macro-F1 |
|---|---|---|---|
| persistence-consistent | 66 | 0.808 | **1.000** (trivially) |
| transition | 65 | **0.434** | **0.000** (trivially) |

Persistence is by definition perfect on stable months and useless on transitions.
The model's entire edge is that it **correctly anticipates ~51% of the regime
transitions persistence misses entirely** — at the cost of ~20% **false alarms on
stable months** (it gets 0.80, not 1.00, because it sometimes "corrects" a state
that did not actually change). That trade is net-positive here, but stating it this
way is far more trustworthy than "macro-F1 0.649": the model is a *transition
detector with a false-alarm cost*, and most of its missed transitions are La Niña
onsets.

**By decade** (`slice_by_decade.csv`): logreg beats persistence in both test
decades — 2010s 0.533 vs 0.376, 2020s 0.737 vs 0.568 — with the 2010s clearly
harder (it contains the drawn-out 2014–15 El Niño onset).

**Concrete error examples** (`high_confidence_errors.csv`): of the 22 confident
misses (confidence ≥ 0.60), most are La-Niña-related onset months the model called
Neutral — e.g. 2017-08/09/10, 2020-05/06, 2025-09 (true La Niña → predicted
Neutral), consistent with the confusion matrix.

## A8. Calibration and confidence

Calibration is meaningful here: the model outputs class probabilities and a planner
would reasonably read "65% La Niña" as a confidence, so I checked whether the
predicted top-class confidence matches empirical accuracy
(`calibration_summary.json`, `calibration_logreg.csv`).

![Reliability diagram](../outputs/plots/calibration_reliability.png)

Logistic regression is **reasonably calibrated**: **ECE = 0.083**, mean confidence
0.647 almost exactly matches accuracy 0.656, and confidence is weakly but correctly
discriminative (mean confidence 0.677 when right vs 0.588 when wrong). Most
predictions land in the 0.5–0.7 band — appropriate humility for a +3-month forecast
— and the small high-confidence bin (≥0.9, n=15, the strong persistent events) is
essentially perfectly calibrated. The mild miscalibration is slight
*overconfidence* in the 0.6–0.7 bin (accuracy 0.54 vs confidence 0.65). The GBT is
**worse calibrated** (ECE 0.093, mean confidence 0.711 vs accuracy 0.618 —
systematically overconfident), which is a second reason to prefer logistic
regression as the candidate. Good calibration matters for trust: a planner can take
the probabilities roughly at face value rather than treating a confident La Niña
miss as a sure thing.

## A9. What Part A supports

The reported model is a logistic regression that **beats both baselines on the
aggregate metric, generalizes plausibly (no overfitting, no leakage), is reasonably
calibrated, and earns its edge specifically by anticipating about half of ENSO
regime transitions.** Its clear, named weakness is **La Niña recall**, where it
trails persistence. The capacity probe confirms more model complexity does not help
on this small effective sample. None of this rests on a single score.

---

# Part B — Portfolio Audit Update and Reliability Judgment

## B1. Trace from Assignment 4 audit to Week 5 evidence

I pull five items forward from the Assignment 4 charter and dataset audit (the
assignment asks for at least three) and connect each to the evidence above.

| # | A4 risk / assumption / criterion | Week 5 evidence | Status |
|---|---|---|---|
| 1 | **Temporal leakage / autocorrelation is the dominant risk; only chronological evaluation is valid** | Chronological split reused unchanged; `leakage_recheck.json` all-pass; metrics are *plausible* (0.649), not implausibly good; calibrated probabilities | **Confirmed-controlled (risk reduced)** |
| 2 | **Small number of independent ENSO events → results will be noisy across splits; effective sample ≪ row count** | Walk-forward macro-F1 **0.527 ± 0.145** across 11 folds (range 0.28–0.78); single test split 0.649 is well above the fold mean | **Confirmed** |
| 3 | **Success criterion: beat persistence on macro-F1 by a clear margin (target ≳0.57) and beat climatology, with El Niño & La Niña recall above climatology** | Test macro-F1 0.649 vs 0.516 (+0.133); walk-forward beats persistence **11/11 folds** (+0.191 mean); beats climatology; El Niño & La Niña recall both above climatology | **Confirmed (with a caveat — see #4)** |
| 4 | **Class imbalance toward Neutral; the planner most needs the minority El Niño / La Niña events** | Used macro-F1 + balanced accuracy + per-class recall, not accuracy; revealed La Niña recall 0.410 **< persistence 0.513** (22 La Niña → Neutral) | **Contradicted in part / newly sharpened** |
| 5 | **Capacity + sparse features were an overfitting accelerant (A4 Case 2); avoid high capacity on this sample** | Degree-2 capacity probe overfits (train F1 0.806 vs val 0.627; val log-loss 0.93) and, even regularized, trails the simple model (0.568 vs 0.649) | **Confirmed** |
| 6 | **Representativeness: a 1950–2026 record may not capture climate-change-shifted future ENSO** | Class mix drifts across splits (val 16% El Niño vs test 31%); cannot be tested on held-out future | **Still untested** |

## B2. Confirmed, reduced, contradicted, newly discovered, still untested

**Confirmed.** The autocorrelation/leakage risk (#1) was handled correctly and the
re-check passes; the small-effective-sample noise (#2) showed up exactly as
predicted, with large fold-to-fold variance; the overfitting-from-capacity risk
(#5) reproduced cleanly.

**Reduced.** Leakage risk (#1) is now backed by evidence (assertions + plausible,
calibrated metrics), not just design intent.

**Confirmed but qualified.** The headline success criterion (#3) is met on the
aggregate and across all walk-forward folds — the model genuinely beats persistence
— but the *level* is uncertain: the single-split 0.649 overstates the
walk-forward-mean 0.527.

**Contradicted / newly sharpened (the most important update).** The assumption that
a macro-F1 win means the model serves the minority classes is **contradicted for La
Niña** (#4): the model is *worse than persistence at catching La Niña* despite the
better aggregate. This is a new, concrete failure mode discovered only by going
beyond the aggregate — it is the headline for the next iteration.

**Still untested.** Non-stationarity / representativeness under a warming climate
(#6) cannot be evaluated from this record; the MEI.v2 second feature was held back
and is untested; the regression variant (predict the `t+3` Niño 3.4 anomaly) is
untested.

## B3. Reliability judgment (bounded)

**Is the model reliable enough for the intended use at this stage? Partly — and
only for a clearly bounded use.**

- **Supported now:** as an *educational baseline-beating demonstrator*, the model
  is reliable enough. It robustly beats persistence and climatology (every
  walk-forward fold), generalizes without overfitting or leakage, produces
  reasonably calibrated probabilities, and its edge has a defensible mechanism
  (transition detection). For a "is there learnable +3-month signal beyond
  persistence?" question, the answer is a confident, evidenced *yes*.
- **Not supported:** any **client-facing or decision-driving** use. The model is
  worse than persistence at La Niña, which is precisely a state a water or
  agricultural planner needs; the single-split score overstates typical
  performance by ~0.12 macro-F1; and roughly half of all transitions — the events
  that matter — are still missed. Per the charter's responsible-use limit, this
  must not be presented as, or substituted for, operational NOAA/IRI guidance.

This is the intended outcome for an *initial candidate*: a real, bounded positive
result with a clearly named weakness, not a deployment claim.

## B4. Evidence needed before any deployment or client-facing recommendation

1. **Fix or quantify the La Niña gap** — the binding blocker. Re-evaluate with
   class-weighted / cost-sensitive training or an adjusted decision threshold, and
   require La Niña recall to at least match persistence *without* erasing the El
   Niño/Neutral gains.
2. **Report performance as a distribution, not a point** — walk-forward mean ±
   spread (and ideally per-class recall per fold), since the single split is
   optimistic.
3. **Test robustness to the held-back inputs and variant** — add MEI.v2 (handling
   the pre-1979 gap) and try the Niño 3.4 regression target, to see whether the La
   Niña weakness is feature-limited or intrinsic.
4. **A non-stationarity check** — e.g. train-on-early / test-on-late stress beyond
   the current split, acknowledging it can only ever be partial.
5. **A final leakage re-verification** on whatever feature set is ultimately used.

## B5. How this guides the next staged model improvement

The charter's next stage was "a small one-hidden-layer MLP **if** justified by the
evidence, otherwise an explicit justification that the simpler model is right." The
Week 5 evidence answers that: **a bigger model is not the priority.** The degree-2
capacity probe shows added complexity overfits and underperforms on this small
effective sample, so jumping to an MLP would chase the wrong problem. The next
iteration should instead (a) keep the simple logistic regression as the backbone
and (b) **target the La Niña failure directly** via class weighting / threshold
adjustment, then (c) test MEI.v2 and the regression variant. An MLP is only worth
revisiting if class-aware training plus the extra feature still leaves a clear,
reproducible gap that more flexible decision boundaries could plausibly close — and
even then it must be judged on walk-forward per-class recall, not aggregate
macro-F1.

**Practice-model note:** not applicable. This is portfolio work on the locked
Assignment 4 ENSO dataset, target, split, metrics, and baselines; no practice
substitute or scope change was used.

## Sources

- Assignment 4 charter and dataset audit:
  `../../ut-cs6320-assignment-04/writeups/Ryan-Poppe-assignment-4-writeup.md`,
  `Ryan-Poppe-assignment-4-dataset-audit.md`.
- Locked dataset + data dictionary: `data/enso_features_monthly.csv`,
  `data/DATA_DICTIONARY.md` (copied from the A4 locked snapshot).
- Evidence artifacts: `outputs/` (metrics CSVs, `run_summary.json`,
  `run_log.txt`, and `outputs/plots/`).
