"""``laps`` and ``race_pace`` for every race since 1996 from the Jolpica dump, in seconds.

The same columns and definitions as :mod:`f1p.lake.laps` and :mod:`f1p.lake.race_pace`, as
whole-table expressions rather than one race at a time:

* **in- and out-laps** come from the pit-stop table;
* **neutralised laps** (safety car, VSC, red flag, a downpour) are the laps the whole field ran
  more than ``FIELD_SLOW`` slower than the race's norm — the rule the per-race Jolpica path uses;
* the **interval to the car ahead** is the difference of cumulative race times at the line,
  among the cars that completed the lap;
* **compounds** are unknown here (OpenF1 has them from 2023, see ``laps.build``); tyre age is
  counted from the last stop.
"""

from __future__ import annotations

import polars as pl

from f1p.lake import schema as S
from f1p.lake.race_pace import FIELD_SLOW, MIN_CLEAN_LAPS, SLOW_LAP

SOURCE = "jolpica_dump"


def match_events(raw: pl.DataFrame, tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Dump laps with the lake's ``event_id`` (race date within a day) and ``driver_id`` (car
    number in that race's results)."""
    events = tables["events"].select("event_id", "race_date")
    days = raw.select("race_date").unique()
    near = (
        days.join(events, how="cross", suffix="_ev")
        .with_columns(
            (pl.col("race_date") - pl.col("race_date_ev")).dt.total_days().abs().alias("d")
        )
        .filter(pl.col("d") <= 1)
        .sort("d")
        .unique("race_date", keep="first")
        .select("race_date", "event_id")
    )
    res = (
        tables["results"]
        .filter((pl.col("session") == "race") & pl.col("car_number").is_not_null())
        .select("event_id", pl.col("car_number").cast(pl.String), "driver_id", "observed_at")
        .unique(["event_id", "car_number"], keep="first", maintain_order=True)
    )
    return raw.join(near, on="race_date").join(res, on=["event_id", "car_number"])


def build(raw: pl.DataFrame, tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The ``laps`` table from the dump's race laps (``jolpica_dump.race_laps``)."""
    car = ["event_id", "driver_id"]
    stops = (
        tables["pit_stops"].select(*car, "lap").unique().with_columns(pl.lit(True).alias("in_lap"))
    )
    df = (
        match_events(raw, tables)
        .join(stops, on=[*car, "lap"], how="left")
        .with_columns(pl.col("in_lap").fill_null(False))
        .sort("event_id", "driver_id", "lap")
        .with_columns(
            pl.col("in_lap").shift(1).fill_null(False).over(car).alias("out_lap"),
            pl.col("lap_ms").cum_sum().over(car).alias("elapsed"),
            # a missing lap would shift every later cumulative time
            (pl.col("lap").cum_count().over(car) == pl.col("lap")).alias("whole"),
        )
        .with_columns(
            (pl.col("out_lap").cast(pl.Int32).cum_sum().over(car) + 1).alias("stint"),
        )
        .with_columns(
            pl.col("lap").cum_count().over([*car, "stint"]).cast(pl.Int32).alias("tyre_age")
        )
    )
    field = (
        df.filter(pl.col("lap") > 1)
        .group_by("event_id", "lap")
        .agg(pl.col("lap_ms").median().alias("med"))
        .with_columns(pl.col("med").median().over("event_id").alias("norm"))
        .select("event_id", "lap", (pl.col("med") > FIELD_SLOW * pl.col("norm")).alias("neutral"))
    )
    gaps = (
        df.filter(pl.col("whole"))
        .sort("event_id", "lap", "elapsed")
        .select(
            *car,
            "lap",
            (
                (pl.col("elapsed") - pl.col("elapsed").shift(1).over("event_id", "lap")) / 1000.0
            ).alias("gap_ahead_s"),
        )
    )
    usable = (pl.col("lap") > 1) & ~pl.col("in_lap") & ~pl.col("out_lap") & ~pl.col("neutral")
    out = (
        df.join(field, on=["event_id", "lap"], how="left")
        .with_columns(pl.col("neutral").fill_null(False))
        .join(gaps, on=[*car, "lap"], how="left")
        .with_columns(usable.alias("usable"))
        .with_columns(
            pl.col("lap_ms").filter(pl.col("usable")).median().over(car).alias("own_median")
        )
        .with_columns(
            (pl.col("usable") & (pl.col("lap_ms") <= SLOW_LAP * pl.col("own_median")))
            .fill_null(False)
            .alias("clean"),
            pl.lit(None, dtype=pl.String).alias("compound"),
            pl.lit(SOURCE).alias("source"),
        )
    )
    # when one race's publication time is recorded per driver, the last one is when it was public
    out = out.with_columns(pl.col("observed_at").max().over("event_id"))
    df = S.conform(out, S.LAPS).sort("event_id", "driver_id", "lap")
    S.validate(df, S.LAPS)
    return df


def race_pace(laps: pl.DataFrame) -> pl.DataFrame:
    """The ``race_pace`` table (median clean lap and % deficit to the fastest car) from
    ``laps`` — so both tables always agree on what a clean lap is."""
    car = ["event_id", "driver_id"]
    df = (
        laps.filter(pl.col("clean"))
        .group_by(car)
        .agg(
            pl.col("car_number").first(),
            pl.len().alias("clean_laps"),
            pl.col("lap_ms").median().alias("median"),
            pl.col("source").first(),
            pl.col("observed_at").first(),
        )
        .filter(pl.col("clean_laps") >= MIN_CLEAN_LAPS)
        .with_columns(
            pl.col("median").round().cast(pl.Int64).alias("median_lap_ms"),
            (100.0 * (pl.col("median") / pl.col("median").min().over("event_id") - 1.0)).alias(
                "pace_deficit_pct"
            ),
        )
    )
    df = S.conform(df, S.RACE_PACE).sort("event_id", "pace_deficit_pct")
    S.validate(df, S.RACE_PACE)
    return df
