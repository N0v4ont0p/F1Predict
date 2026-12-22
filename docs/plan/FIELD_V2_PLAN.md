# Plan — the data and model rebuild (`field_v2`)

> **Outcome:** `field_v2` **failed its gate and is not adopted**; `world_v1` stays the published
> model. The lap history from 1996 passed and is kept. The gates were committed before the
> select run, and the holdout (2024–2026) has not been scored.

## Why

`world_v1` sees two numbers per car at C1 and four at C4, and its lap-level pace model starts
in 2018. Neither limit is necessary any more:

- **Data.** Jolpica publishes a bulk dump of its whole database. It holds every race lap since
  1996 in one ~15 MB download, against ~200,000 laps from 2018 fetched one race at a time.
- **Models.** Frontier tabular models were tried directly on the race order: a tabular
  foundation model (TabICL v2) and a set transformer, next to the linear Plackett-Luce.

## What changes

1. **Lap history from 1996** (`sources/jolpica_dump.py`, `lake/laps_bulk.py`). The pace model
   uses all of it. The simulators and `lapseq` keep learning from 2018 on, because refuelling
   and tyre-war races are a different game (`lap_model.detailed_laps`).
2. **A wide causal feature table** (`models/field_features.py`): 17 columns per car at C1 and
   25 at C4, plus 7 race-level columns.
3. **`field_v2`** (`models/field_v2.py`), the mean of two members on that table:
   - a linear staged Plackett-Luce (16 seasons, ridge 20);
   - a set transformer: attention across the cars of a race, trained on the staged
     Plackett-Luce likelihood itself. It starts at the linear fit, so it only learns
     what the linear model misses. 2 layers, width 32, an ensemble of 8.

   P(finish) is `world_v1`'s, unchanged.

## How the design was chosen (tune, 2014–2021, 160 races)

Order is the finishers' log-likelihood per car (higher is better); winner is log-loss (lower is
better). This benchmark divides order by one fewer car than the harness, so compare within the
table only.

| Model | C1 order | C1 winner | C4 order | C4 winner |
|---|---|---|---|---|
| `world_v1` features, full laps | −1.6232 | 1.5148 | −1.5723 | 1.2848 |
| Wide linear | −1.6118 | 1.4915 | −1.5372 | 1.2745 |
| Set transformer | −1.5947 | 1.4970 | −1.5314 | 1.2760 |
| **Mean of the two (`field_v2`)** | **−1.5931** | **1.4921** | **−1.5212** | **1.2726** |
| TabICL v2, wide features (scaled) | −1.6666 | 1.5611 | −1.5688 | 1.2878 |

- Against `world_v1` with full laps, the mean's order gain is +0.030 (95% CI +0.014…+0.047) at
  C1 and +0.051 (+0.031…+0.073) at C4. Its winner gain is not significant at either.
- About 20 transformer settings and five blend weights were compared on these same races, so
  these tune gains are optimistic. The select run is the test.
- The equal blend was kept over weights that scored a little better at C1.
- **TabICL got no weight** in any pool that also held a wide-feature model, so it is not a
  member.
- **Qualifying is unchanged.** On the qualifying order the transformer was worse than the
  current features at both checkpoints. The wide linear model was better at C1 (−1.670 against
  −1.689) and worse at C2 (−1.584 against −1.577).

`world_v1` itself gains from the longer lap history (harness units, paired bootstrap):

| Checkpoint | Δ order | Δ winner log-loss |
|---|---|---|
| C1 | +0.040 (+0.025…+0.054) | −0.016 (−0.068…+0.038) |
| C4 | +0.029 (+0.016…+0.043) | +0.003 (−0.036…+0.045) |

## Decision rules

One run on select (2022–2023, 44 races), paired bootstrap, C1 and C4. No setting changes
after it.

**D1 — lap history from 1996 (`world_v1`, against laps from 2018).** Kept if neither order nor
winner log-loss is significantly worse at either checkpoint. If it fails, the pace model goes
back to 2018 laps.

**D2 — `field_v2` (against `world_v1`, both with full laps).** Eligible to replace it if all hold:

1. C4 order is better, with a 95% CI excluding 0.
2. C1 order is not worse (mean difference ≥ 0).
3. Winner log-loss: mean difference ≤ +0.02 at both checkpoints, and not significantly worse.
4. Podium and points Brier are not significantly worse at either checkpoint.

Passing D2 makes `field_v2` *eligible*. It does not switch the published model: that is the
owner's decision, along with spending the holdout's one scoring on it.

## Results

One run on select, 44 races. Positive order and negative log-loss/Brier are improvements.

| Checkpoint | Model | Order | Winner | Podium Brier | Points Brier |
|---|---|---|---|---|---|
| C1 | `world_v1`, laps from 2018 | −1.6257 | **1.1559** | 0.0836 | 0.1717 |
| C1 | `world_v1`, laps from 1996 | −1.6214 | 1.2113 | **0.0814** | 0.1734 |
| C1 | `field_v2_linear` | −1.6182 | 1.2957 | 0.0830 | 0.1697 |
| C1 | `field_v2` | **−1.6101** | 1.3065 | 0.0826 | **0.1693** |
| C4 | `world_v1`, laps from 2018 | −1.5165 | **1.0040** | **0.0676** | 0.1598 |
| C4 | `world_v1`, laps from 1996 | −1.5325 | 1.0674 | 0.0681 | 0.1632 |
| C4 | `field_v2_linear` | −1.5269 | 1.0465 | 0.0712 | 0.1595 |
| C4 | `field_v2` | **−1.5063** | 1.0685 | 0.0709 | **0.1585** |

**D1 — lap history from 1996: passes as written, but the evidence is mixed.**

- Order: +0.004 (−0.023…+0.031) at C1 and −0.016 (−0.038…+0.002) at C4.
- Winner log-loss: +0.056 (−0.055…+0.161) at C1 and +0.063 (−0.007…+0.138) at C4.
- Nothing the rule names is significantly worse, so it is kept. But three of the four point
  estimates are worse, and C4 points Brier, which the rule did not name, is significantly
  worse (+0.0033, +0.0011…+0.0055). The large gain on tune did not repeat.
- It barely matters to current forecasts. `world_v1` trains on the eight seasons before, so
  for 2026 both histories cover almost the same races: across the 46 forecasts of 2026 no
  car's P(win) moves by more than 0.8 percentage points.

**D2 — `field_v2`: fails.**

| Condition | Result | |
|---|---|---|
| 1. C4 order better, CI excludes 0 | +0.026 (−0.002…+0.055) | ✗ |
| 2. C1 order not worse | +0.011 (−0.008…+0.030) | ✓ |
| 3. Winner log-loss ≤ +0.02 and not significantly worse | C1 **+0.095 (+0.022…+0.163)**; C4 +0.001 (−0.118…+0.115) | ✗ |
| 4. Podium and points Brier not significantly worse | podium +0.001 / +0.003 (n.s.); points −0.004 / −0.005 | ✓ |

- The wide features and the network help the *whole order* and the points places, and hurt the
  *winner* at C1. The linear member alone has the same C1 winner loss (+0.084), so the cause is
  the wide features, not the network.
- The network does add order over the linear member at C4 (+0.021, +0.004…+0.040), at a small
  winner cost (+0.022).
- `field_v2` and `field_v2_linear` stay registered as challengers
  (`f1p eval run --models world_v1,field_v2`). Select has now been used for this design; a
  follow-up needs its own hypothesis and gates.
