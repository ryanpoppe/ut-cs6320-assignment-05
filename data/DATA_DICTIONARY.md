# Data dictionary — `enso_features_monthly.csv`

Monthly modeling table for +3-month ENSO forecasting. One row per calendar month,
1950-01 through 2026-05 (917 rows, 28 columns). Built by
`../scripts/build_features.py` and checked by `../scripts/verify_features.py`.

**Forecast framing.** Each row is a forecast *issued at month `t`* (using only
data available through month `t`) for the ENSO state at month `t+3`. Features are
the `t`-and-earlier block; targets are the `t+3` block.

## Identifiers

| column | meaning |
|---|---|
| `date` | issue month `t`, `YYYY-MM` |
| `year`, `month` | calendar year and month (1–12) of `t` |

## Raw values at month `t`

| column | meaning |
|---|---|
| `n34_anom` | monthly Niño 3.4 SST anomaly at `t` (ERSSTv5, 1991–2020 base) |
| `oni_center` | ONI value for the 3-month season **centered** on `t`. **Label source only — not a feature** (a centered mean embeds `t+1`, so using it as an input would leak one month ahead). |
| `mei` | MEI.v2 for the bimonth ending at `t` (blank before 1979) |

## Features (use only data through `t` — safe inputs)

| column | meaning |
|---|---|
| `n34_lag1`,`n34_lag2`,`n34_lag3`,`n34_lag6`,`n34_lag12` | Niño 3.4 anomaly at `t−k` |
| `n34_roll3` | trailing 3-month mean of Niño 3.4 (`t−2..t`) — leakage-safe analog of ONI |
| `n34_roll5` | trailing 5-month mean (`t−4..t`) |
| `n34_trend1` | `n34_anom(t) − n34_anom(t−1)` |
| `n34_trend3` | `n34_anom(t) − n34_anom(t−3)` |
| `month_sin`, `month_cos` | cyclic encoding of `month` (ENSO phase-locks to the seasonal cycle) |
| `mei_lag1`, `mei_lag3` | MEI.v2 at `t−1`, `t−3` |
| `state_now` | leakage-safe current ENSO state = `enso_state(n34_roll3)` (±0.5 thresholds) |

`n34_anom` itself is also a valid feature (the current observation).

## Targets (at `t+3`)

| column | meaning |
|---|---|
| `target_state` | **classification target**: ENSO 3-class state at `t+3`, from `oni_center(t+3)` (El Niño ≥ +0.5, La Niña ≤ −0.5, else Neutral) |
| `target_oni_t3` | ONI value centered at `t+3` (numeric source of `target_state`) |
| `target_n34_anom_t3` | **regression target**: monthly Niño 3.4 anomaly at `t+3` |

## Baseline

| column | meaning |
|---|---|
| `persist_pred_state` | persistence prediction = `state_now` (predict `state(t+3) = state(now)`) |

## Meta / split

| column | meaning |
|---|---|
| `has_core_features` | all Niño 3.4 features present (false for the first 12 months) |
| `mei_available` | MEI present at `t` (false before 1979) |
| `has_target` | `target_state` present (false for the last 6 months, where ONI `t+3` doesn't yet exist) |
| `split` | `train` (≤2004), `val` (2005–2014), `test` (≥2015), or `none` (incomplete features/target). Chronological — never shuffle. |

## Conventions and caveats

- **Thresholds**: per-season ±0.5 °C on ONI. Sustained-event logic (5 consecutive
  seasons) is left as a modeling choice; this table labels each season independently.
- **Publication lag**: the +3-month horizon exceeds the ~1-month index release lag,
  so the month-`t` feature block is genuinely available at issue time; no extra lag
  is applied. If you shorten the horizon, revisit this.
- **MEI**: only 563 of 899 modeling rows have MEI (1979+). Models using MEI must
  handle the missing pre-1979 block (impute or restrict the sample).
- **Don't use** `oni_center`, `target_*` as features.

## Baselines to beat (from `verify_features.py`)

| split | persistence acc / macro-F1 | climatology acc / macro-F1 |
|---|---|---|
| train | 0.571 / 0.569 | 0.471 / 0.323 |
| val | 0.508 / 0.472 | 0.533 / 0.365 |
| test | 0.504 / 0.516 | 0.443 / 0.314 |

Persistence is the stronger baseline (≈0.50 accuracy / 0.52 macro-F1 on test at
+3 months); a model is only interesting if it beats it.
