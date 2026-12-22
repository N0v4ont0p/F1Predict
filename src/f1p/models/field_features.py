"""The wide causal feature table behind ``field_v2``: everything public about each car at a
checkpoint, one row per car.

Every column is oriented so that **larger is better** where it has a direction, and a column
that needs data not public yet (qualifying before it is run, laps before 1996) is 0 with an
explicit ``has_*`` race-level flag, so a model can tell "average" from "unknown".

Groups:

* **beliefs** — the rating filters (races only, and with qualifying), their spread, and the
  driver and team parts;
* **pace** — the lap-level pace model and its uncertainty, and exponentially weighted race
  and qualifying deficits at a fast and a slow decay (form and class);
* **results** — recent finishing scores of the driver and the team, championship points;
* **weekend** — practice, sprint qualifying, sprint, qualifying (order and % gap to pole),
  the grid and places lost to penalties;
* **race level** — the same value for the whole field: rain, how much the grid decides at
  this circuit, field size, season progress, regulation reset. These cannot rank cars by
  themselves; models use them to change how much the other columns matter.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from f1p.core.regulations import MAJOR_RESETS
from f1p.eval.baselines import grid_ranks, quali_ranks, standings_ranks
from f1p.eval.context import EventContext
from f1p.models.features import (
    circuit_affinity,
    practice_pace,
    quali_pace,
    quali_pace_signal,
    race_pace_signal,
    sprint_quali_ranks,
)
from f1p.models.lap_model import car_pace
from f1p.models.ratings import predictive_log_strength

FloatArray = NDArray[np.float64]

BASE = (
    "rating",
    "rating_q",
    "rating_sd",
    "lap_pace",
    "lap_pace_sd",
    "race_pace_fast",
    "race_pace_slow",
    "quali_pace_fast",
    "quali_pace_slow",
    "driver_form",
    "team_form",
    "points_share",
    "standings",
    "team_affinity",
    "driver_affinity",
    "finish_logit",
    "experience",
)
WEEKEND = ("practice", "sprint_quali", "sprint")
GRID = ("quali", "quali_gap", "grid", "grid_loss", "front_row")
RACE = ("rain", "grid_decides", "field", "progress", "reset", "has_laps", "has_sprint")

CAR_FEATURES: dict[str, tuple[str, ...]] = {
    "C1": BASE,
    "C4": (*BASE, *WEEKEND, *GRID),
}


def names(checkpoint: str) -> tuple[str, ...]:
    return (*CAR_FEATURES[checkpoint], *RACE)


def _log_rank(r: FloatArray | None, n: int) -> FloatArray:
    return np.zeros(n) if r is None else -np.log(r)


def _centre(x: FloatArray) -> FloatArray:
    return x - x.mean()


def form(ctx: EventContext, *, window: int = 10, decay: float = 0.75) -> tuple[FloatArray, ...]:
    """(driver, team) exponentially weighted finishing score over the last ``window`` races:
    1 for the winner to 0 for the last classified car. Retirements are left out (they say
    little about speed); newcomers get the field mean."""
    r = ctx.known("results").filter((pl.col("session") == "race") & pl.col("classified"))
    last = r.select("event_id", "season", "round").unique().sort("season", "round").tail(window)
    if last.is_empty():
        return np.zeros(ctx.n), np.zeros(ctx.n)
    k = last.height
    last = last.with_columns((decay ** (k - 1 - pl.int_range(k))).alias("w"))
    cs = ctx.tables["constructor_seasons"].select("season", "constructor_id", "lineage_id")
    r = (
        r.join(last.select("event_id", "w"), on="event_id")
        .join(cs, on=["season", "constructor_id"], how="left")
        .with_columns(
            pl.coalesce("lineage_id", "constructor_id").alias("team"),
            (1.0 - (pl.col("position") - 1) / pl.len().over("event_id")).alias("score"),
        )
    )
    lineage = {c: (lin or c) for _, c, lin in cs.filter(pl.col("season") == ctx.season).iter_rows()}
    out = []
    for key, ids in (
        ("driver_id", list(ctx.drivers)),
        ("team", [lineage.get(c, c) for c in ctx.constructors]),
    ):
        agg = r.group_by(key).agg((pl.col("score") * pl.col("w")).sum() / pl.col("w").sum())
        got = dict(agg.iter_rows())
        vals = [got.get(i) for i in ids]
        known = [v for v in vals if v is not None]
        fill = float(np.mean(known)) if known else 0.0
        out.append(_centre(np.array([fill if v is None else v for v in vals], dtype=float)))
    return tuple(out)


def points_share(ctx: EventContext) -> FloatArray:
    """Championship points this season as a share of the leader's (0 before round 2)."""
    s = ctx.known("driver_standings").filter(pl.col("season") == ctx.season)
    if s.is_empty():
        return np.zeros(ctx.n)
    s = s.filter(pl.col("round") == s["round"].max())
    pts = dict(s.select("driver_id", "points").iter_rows())
    top = max([p for p in pts.values() if p is not None] or [0.0])
    if not top:
        return np.zeros(ctx.n)
    return _centre(np.array([(pts.get(d) or 0.0) / top for d in ctx.drivers]))


def experience(ctx: EventContext) -> FloatArray:
    """log(1 + Grands Prix started)."""
    r = ctx.known("results").filter(
        (pl.col("session") == "race") & pl.col("driver_id").is_in(list(ctx.drivers))
    )
    n = dict(r.group_by("driver_id").len().iter_rows())
    return _centre(np.log1p([float(n.get(d, 0)) for d in ctx.drivers]))


def sprint_result(ctx: EventContext) -> FloatArray | None:
    """This weekend's sprint order, once public."""
    r = ctx.known("results").filter(
        (pl.col("event_id") == ctx.event_id) & (pl.col("session") == "sprint")
    )
    if r.is_empty():
        return None
    order = {d: float(i + 1) for i, d in enumerate(r.sort("display_order")["driver_id"])}
    back = float(len(order) + 1)
    return np.array([order.get(d, back) for d in ctx.drivers])


def grid_decides(ctx: EventContext, *, visits: int = 6, prior: float = 0.62) -> float:
    """How closely past races here followed the grid: the mean Pearson correlation of grid
    slot and finishing position among classified cars over the last ``visits`` races at this
    circuit, shrunk (two pseudo-visits) towards the sport's average. Monaco is high."""
    ev = ctx.tables["events"].select("event_id", "circuit_id")
    r = (
        ctx.known("results")
        .filter((pl.col("session") == "race") & pl.col("classified"))
        .join(ev.filter(pl.col("circuit_id") == ctx.circuit_id), on="event_id")
    )
    if r.is_empty():
        return prior
    last = r.select("event_id", "season", "round").unique().sort("season", "round").tail(visits)
    g = (
        ctx.known("grid")
        .filter(pl.col("session") == "race")
        .select("event_id", "driver_id", "grid_position")
    )
    c = (
        r.join(last.select("event_id"), on="event_id")
        .join(g, on=["event_id", "driver_id"])
        .drop_nulls("grid_position")
        .group_by("event_id")
        .agg(pl.corr("grid_position", "position").alias("c"), pl.len().alias("n"))
        .filter((pl.col("n") >= 6) & pl.col("c").is_finite())
    )
    return (float(c["c"].to_numpy().sum()) + 2.0 * prior) / (c.height + 2.0)


def _lap_columns(ctx: EventContext, world: Any) -> tuple[FloatArray, FloatArray, bool]:
    fitted = world._laps.fit_for(ctx)
    if fitted is None:
        return np.zeros(ctx.n), np.zeros(ctx.n), False
    mean, var = car_pace(fitted, ctx, world._laps.priors)
    if np.all(np.isnan(mean)):
        return np.zeros(ctx.n), np.zeros(ctx.n), False
    pace = np.where(np.isnan(mean), np.nanmean(mean), mean)
    sd = np.sqrt(np.where(np.isnan(var), np.nanmax(var), var))
    return -100.0 * _centre(pace), 100.0 * sd, True


def columns(ctx: EventContext, world: Any) -> dict[str, FloatArray]:
    """Every feature for ``ctx``'s checkpoint; ``world`` is a :class:`WorldV1` whose filters
    and lap-model cache are read."""
    from f1p.models.world_v1 import _logit, rain_signal

    n = ctx.n
    cp = ctx.checkpoint
    out: dict[str, FloatArray] = {}
    mu, var = world.beliefs(ctx)
    out["rating"] = predictive_log_strength(mu, var, world.params.beta)
    mu_q, var_q = world.beliefs(ctx, quali=True)
    out["rating_q"] = predictive_log_strength(mu_q, var_q, world.params.beta)
    out["rating_sd"] = np.sqrt(var)
    out["lap_pace"], out["lap_pace_sd"], has_laps = _lap_columns(ctx, world)
    out["race_pace_fast"] = race_pace_signal(ctx, decay=0.6, window=6)
    out["race_pace_slow"] = race_pace_signal(ctx, decay=0.93, window=24)
    out["quali_pace_fast"] = quali_pace_signal(ctx, decay=0.6, window=6)
    out["quali_pace_slow"] = quali_pace_signal(ctx, decay=0.93, window=24)
    out["driver_form"], out["team_form"] = form(ctx)
    out["points_share"] = points_share(ctx)
    out["standings"] = _log_rank(standings_ranks(ctx), n)
    lineage = world._state(ctx.tables).lineage
    out["team_affinity"] = circuit_affinity(ctx, by="team", lineage=lineage)
    out["driver_affinity"] = circuit_affinity(ctx, by="driver")
    out["finish_logit"] = _logit(world.raw_p_finish(ctx))
    out["experience"] = experience(ctx)
    sprint = None
    if cp != "C1":
        out["practice"] = practice_pace(ctx)
        out["sprint_quali"] = _log_rank(sprint_quali_ranks(ctx), n)
        sprint = sprint_result(ctx)
        out["sprint"] = _log_rank(sprint, n)
    if cp == "C4":
        q, g = quali_ranks(ctx), grid_ranks(ctx)
        gap = quali_pace(ctx)
        out["quali"] = _log_rank(q, n)
        out["quali_gap"] = np.zeros(n) if gap is None else gap
        out["grid"] = _log_rank(g, n)
        out["grid_loss"] = np.zeros(n) if q is None or g is None else np.clip(q - g, -20, 5) / 10
        out["front_row"] = np.zeros(n) if g is None else (g <= 2).astype(float)
    total = ctx.tables["events"].filter(pl.col("season") == ctx.season).height
    race = {
        "rain": rain_signal(ctx),
        "grid_decides": grid_decides(ctx),
        "field": n / 20.0,
        "progress": ctx.round / max(total, 1),
        "reset": float(ctx.season in MAJOR_RESETS) * float(np.exp(-(ctx.round - 1) / 6.0)),
        "has_laps": float(has_laps),
        "has_sprint": float(sprint is not None),
    }
    out |= {k: np.full(n, float(v)) for k, v in race.items()}
    return out


def matrix(ctx: EventContext, world: Any) -> FloatArray:
    """The features in :func:`names` order, with anything non-finite set to 0."""
    cols = columns(ctx, world)
    return np.nan_to_num(np.column_stack([cols[k] for k in names(ctx.checkpoint)]))
