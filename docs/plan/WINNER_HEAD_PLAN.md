# Plan — a winner model for the pre-weekend forecast (`world_v1_win`)

> **Status:** adopted. **W1, W2 and W3 passed**, W3 narrowly. `world_v1_win` sets the published
> C1 race forecast; C4 and qualifying are unchanged. The gates were committed before any run on
> select. Results are in the last section.

## Why

`field_v2` improved the full order and made the C1 winner forecast worse
(`FIELD_V2_PLAN.md`). Both it and `world_v1` are trained on the *whole* finishing order, where
the winner is one of about 17 places. This plan trains a model on the winner alone.

## What the tuning seasons show

Winner log-loss, rolling origin, each season forecast from earlier seasons only. Eight model
variants and three averages were compared. 2006–2013 is a second, separate block that the longer
lap history makes possible. Select and the holdout were not used.

| C1 forecast | 2006–2013 (147 races) | 2014–2021 (160 races) |
|---|---|---|
| `world_v1` features, whole order (reference) | 1.978 | 1.515 |
| Wide features, whole order | +0.006 (−0.027…+0.039) | −0.023 (−0.059…+0.013) |
| Trained on the top three | +0.020 (+0.006…+0.033) | +0.006 (−0.012…+0.022) |
| Trained on the winner, same features | −0.015 (−0.035…+0.008) | −0.018 (−0.040…+0.006) |
| **Trained on the winner, 6 features** | **−0.035 (−0.066…−0.004)** | **−0.038 (−0.068…−0.007)** |

- **C1 has a real lead.** The same model gains about the same amount in two separate blocks,
  and both intervals exclude 0.
- **The reference is under-confident at C1.** On 2014–2021 its favourite gets 40% on average
  and wins 47% of the time; the winner model's gets 44% and wins 45%. Rescaling the
  reference's confidence recovers only 0.006, so most of the gain is not a rescaling.
- **C4 has no lead.** Once the grid is known, no variant beats the reference significantly in
  either block, and the 7-feature winner model is slightly worse in both. C4 is out of scope.
- Picking the best of these variants makes its gain look larger than it is. Expect less than
  0.037 on new races.

These figures ignore retirements for every model; step 1 below repeats them with the real
forecast.

## Design

1. **Winner head** (`models/winner_head.py`): a conditional logit, "which of the starters wins",
   on `rating`, `lap_pace`, `race_pace_fast`, `quali_pace_fast`, `points_share` and
   `finish_logit` from `field_features`. Trained on the 16 seasons before, refitted once a
   season. Ridge 10 towards the whole-order weights on the same columns, so it moves away from
   the order model only where winners say so.
2. **One coherent forecast.** The simulated finishing orders are reweighted so that first
   place matches the head's P(win). Given the winner, the rest of the order stays
   `world_v1`'s, and every position still sums to 1.
3. **C1 race only.** C4 and qualifying forecasts do not change.
4. **Web app.** The What-if Lab recomputes odds in the browser from log-strengths, so it needs
   the head's P(win) as well. That is done only if the model is adopted.

No other feature set, ridge or window will be tried.

## Can it be proven?

Race winners are noisy: the per-race difference between the two models has a standard
deviation of about 0.195. If the true gain were the full 0.037:

| Races | Smallest gain detected 80% of the time (95% CI) |
|---|---|
| Select, 44 | 0.082 |
| Holdout, 71 | 0.065 |
| Both, 115 | 0.051 |

Select alone cannot confirm a gain this size, so it is used as a safety check and the decision
is made on both splits together. Even then a true gain of 0.037 passes rule W3 only about two
times in three. A failure would mean "not proven", not "no gain".

## Decision rules

- **W1 — tune (stop early).** With the real `world_v1`, retirements included, C1 winner
  log-loss improves by at least 0.02 on average over 2006–2021. Otherwise stop.
- **W2 — select (safety).** One run. C1 winner log-loss is not worse on average, and podium and
  points Brier are not significantly worse. Otherwise stop, and the holdout stays unspent.
- **W3 — holdout (decision).** One run, only with the owner's go-ahead. Over select and holdout
  together (115 races), the C1 winner gain has a one-sided 95% bound below 0, and podium and
  points Brier are not significantly worse.

Passing W3 makes the model eligible. The owner decides whether to publish it.

Select has been looked at once before, for `field_v2`. That result is what prompted this plan,
which is another reason W2 is only a safety check.

## Steps

1. Build the winner head and the reweighting, with tests: P(win) matches the head, positions
   sum to 1, the order given the winner is unchanged, and no future data is read.
2. Run W1.
3. Commit, then run W2 once.
4. Report, and ask before W3.

## Results

Real forecasts, C1, change against `world_v1` (paired bootstrap, 95% CI). Negative is better,
except for favourite hits.

| | W1: 2006–2021 (307 races) | W2: 2022–2023 (44 races) |
|---|---|---|
| Winner log-loss | 1.734 → 1.700, **−0.034 (−0.054…−0.013)** | 1.211 → 1.136, −0.075 (−0.148…+0.003) |
| Favourite wins | 39.4% → 37.8% (n.s.) | 70.5% → 70.5% |
| Podium Brier | −0.0002 (−0.0004…−0.0000) | −0.0001 (−0.0008…+0.0005) |
| Points Brier | −0.0001 (−0.0001…−0.0000) | −0.0002 (−0.0003…−0.0000) |

- **W1 passes** (0.034 against the 0.02 required). By block: −0.029 (−0.058…+0.001) on
  2006–2013 and −0.039 (−0.066…−0.009) on 2014–2021.
- **W2 passes:** better on average, and neither Brier score is worse.
- **What improves is the odds, not the pick.** The favourite does not win more often.
- The full-order score is identical by construction.
- W1 starts its history in 1998, like the planning figures, so the first seasons train on fewer
  than 16.
- W3 pools select with the holdout, and select's gain is already in that sum. The holdout's own
  result is therefore reported beside the pooled one.

### W3: the holdout, scored once (2026-12-22)

| C1, change against `world_v1` | Holdout alone, 2024–2026 (71 races) | Select + holdout (115 races), the decision |
|---|---|---|
| Winner log-loss | 1.792 → 1.773, −0.019 (−0.070…+0.033) | 1.570 → 1.529, **−0.041 (−0.083…+0.003)** |
| One-sided 95% bound | — | **−0.004** (must be below 0) |
| Favourite wins | 31.0% → 26.8% (n.s.) | 46.1% → 43.5% (n.s.) |
| Podium Brier | +0.0000 (n.s.) | −0.0000 (n.s.) |
| Points Brier | −0.0000 (n.s.) | −0.0001 (n.s.) |

- **W3 passes as written, narrowly.** The two-sided 95% interval still includes 0.
- **Most of the pooled gain comes from select.** The holdout alone points the same way but is
  not significant. By season: +0.006 in 2024, −0.012 in 2025, −0.052 in 2026.
- **Expect about 0.02 on new races**, roughly 1% of the winner log-loss, not 0.041.
- The favourite won 3 fewer of the 71 holdout races. That is within noise, but the model is not
  a better picker of winners.

### What adoption changes

- `f1p model publish` and `f1p model forecast` use `world_v1_win` for the race at C1. When there
  are too few past races to fit it, they use `world_v1`.
- The What-if Lab gets each car's *win tilt*, log(published P(win) / `world_v1`'s P(win)). It
  multiplies the odds it recomputes by that and reweights its sampled orders to match. CI checks
  that the browser and Python agree.
- Title projections and the race simulators still use `world_v1` or their own model. The gates
  did not test the winner model there.
