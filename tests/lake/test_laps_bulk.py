from __future__ import annotations

import io
import os
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from f1p.lake import laps_bulk
from f1p.lake.laps import with_tyres
from f1p.lake.pipeline import _fill
from f1p.sources import jolpica_dump
from f1p.sources.http import FetchError
from f1p.sources.openf1 import Stint

LAPS = 12
PIT = 6  # car 1 stops at the end of lap 6
SAFETY_CAR = 9


def _time(ms: int) -> str:
    return f"00:{ms // 60000:02d}:{ms % 60000 / 1000:09.6f}"


def _lap_ms(car: int, lap: int) -> int:
    base = 90_000 + 1_000 * (car - 1)  # each car a second a lap slower than the one before
    if lap == SAFETY_CAR:
        return 140_000
    return base + (20_000 if car == 1 and lap in (PIT, PIT + 1) else 0)


def dump_bytes() -> bytes:
    """A dump with one race (three cars) and one qualifying session."""
    lap = ["session_entry_id,number,position,time"]
    lap += [f"{c},{n},{c},{_time(_lap_ms(c, n))}" for c in (1, 2, 3) for n in range(1, LAPS + 1)]
    lap += ["9,1,1,00:01:10.000000", "1,,1,00:01:10.000000"]  # qualifying; a lap with no number
    files = {
        "lap": lap,
        "session": ["id,type,round_id", "100,R,7", "101,Q1,7"],
        "round": ["id,date", "7,2005-05-08"],
        "sessionentry": [
            "id,session_id,round_entry_id",
            *(f"{c},100,{c}0" for c in (1, 2, 3)),
            "9,101,10",
        ],
        "roundentry": ["id,car_number", "10,5", "20,6", "30,7"],
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, rows in files.items():
            z.writestr(f"formula_one_{name}.csv", "\n".join(rows) + "\n")
    return out.getvalue()


@pytest.fixture
def dump(tmp_path: Path) -> Path:
    path = tmp_path / "dump.zip"
    path.write_bytes(dump_bytes())
    return path


@pytest.fixture
def tables() -> dict[str, pl.DataFrame]:
    seen = datetime(2005, 5, 8, 18)
    return {
        # the lake's race date is a day off the dump's
        "events": pl.DataFrame({"event_id": ["2005-R05"], "race_date": [date(2005, 5, 9)]}),
        "results": pl.DataFrame(
            {
                "event_id": ["2005-R05"] * 3,
                "session": ["race"] * 3,
                "car_number": ["5", "6", "7"],
                "driver_id": ["a", "b", "c"],
                "observed_at": [seen, seen, seen + timedelta(hours=1)],
            }
        ).with_columns(pl.col("observed_at").dt.replace_time_zone("UTC")),
        "pit_stops": pl.DataFrame({"event_id": ["2005-R05"], "driver_id": ["a"], "lap": [PIT]}),
    }


def test_race_laps_reads_only_the_race(dump: Path) -> None:
    raw = jolpica_dump.race_laps(dump)
    assert raw.height == 3 * LAPS
    first = raw.row(0, named=True)
    assert first["race_date"] == date(2005, 5, 8)
    assert (first["car_number"], first["lap"], first["lap_ms"]) == ("5", 1, 90_000)


def test_build_marks_stops_safety_car_and_gaps(dump: Path, tables: dict[str, pl.DataFrame]) -> None:
    laps = laps_bulk.build(jolpica_dump.race_laps(dump), tables)
    assert laps["event_id"].unique().to_list() == ["2005-R05"]
    a = laps.filter(pl.col("driver_id") == "a").sort("lap")
    assert a.filter("in_lap")["lap"].to_list() == [PIT]
    assert a.filter("out_lap")["lap"].to_list() == [PIT + 1]
    assert a["stint"].to_list() == [1] * PIT + [2] * (LAPS - PIT)
    assert a["tyre_age"].to_list() == [*range(1, PIT + 1), *range(1, LAPS - PIT + 1)]
    assert laps.filter("neutral")["lap"].unique().to_list() == [SAFETY_CAR]
    clean = a.filter("clean")["lap"].to_list()
    assert clean == [n for n in range(2, LAPS + 1) if n not in (PIT, PIT + 1, SAFETY_CAR)]
    # b loses a second a lap to a, so it is 3 s behind after lap 3
    b = laps.filter((pl.col("driver_id") == "b") & (pl.col("lap") == 3))
    assert b["gap_ahead_s"].item() == pytest.approx(3.0)
    assert a.filter(pl.col("lap") == 3)["gap_ahead_s"].item() is None  # the leader
    # public only once the last car's result was
    assert laps["observed_at"].n_unique() == 1
    assert laps["observed_at"][0].hour == 19


def test_race_pace_follows_the_clean_laps(
    dump: Path, tables: dict[str, pl.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    laps = laps_bulk.build(jolpica_dump.race_laps(dump), tables)
    monkeypatch.setattr(laps_bulk, "MIN_CLEAN_LAPS", 5)
    pace = laps_bulk.race_pace(laps)
    assert pace["driver_id"].to_list() == ["a", "b", "c"]
    assert pace["median_lap_ms"].to_list() == [90_000, 91_000, 92_000]
    assert pace["pace_deficit_pct"].to_list() == pytest.approx([0.0, 100 / 90, 200 / 90])


def test_openf1_tyres_replace_the_counted_stints(
    dump: Path, tables: dict[str, pl.DataFrame]
) -> None:
    laps = laps_bulk.build(jolpica_dump.race_laps(dump), tables)
    a = laps.filter(pl.col("driver_id") == "a").sort("lap")
    assert with_tyres(a, None).equals(a)
    # OpenF1 stints share the pit lap, which is run on the old set
    stints: dict[str, list[Stint]] = {"5": [(1, 4, "SOFT", 3), (4, LAPS, "HARD", 0)]}
    out = with_tyres(a, stints)
    assert out.columns == a.columns
    assert out["compound"].to_list() == ["SOFT"] * 4 + ["HARD"] * (LAPS - 4)
    assert out["stint"].to_list() == [1] * 4 + [2] * (LAPS - 4)


def test_fill_adds_only_the_missing_races() -> None:
    have = pl.DataFrame({"event_id": ["B"], "driver_id": ["x"], "lap": [1], "src": ["feed"]})
    bulk = pl.DataFrame(
        {"event_id": ["A", "B"], "driver_id": ["x", "x"], "lap": [1, 1], "src": ["dump", "dump"]}
    )
    assert _fill(have, bulk).rows() == [("A", "x", 1, "dump"), ("B", "x", 1, "feed")]


class _Http:
    def __init__(self, body: bytes | None) -> None:
        self.body, self.calls = body, 0

    def get(self, url: str, *_: Any, **__: Any) -> Any:
        self.calls += 1
        if self.body is None:
            raise FetchError(url, 503, "down")
        return SimpleNamespace(body=self.body)


def test_fetch_caches_refreshes_and_survives_an_outage(tmp_path: Path) -> None:
    down: Any = _Http(None)
    assert jolpica_dump.fetch(down, tmp_path) is None
    junk: Any = _Http(b"<html>maintenance</html>")
    assert jolpica_dump.fetch(junk, tmp_path) is None
    good: Any = _Http(dump_bytes())
    path = jolpica_dump.fetch(good, tmp_path)
    assert path is not None
    assert jolpica_dump.fetch(good, tmp_path) == path
    assert good.calls == 1  # fresh: not asked again
    old = time.time() - 10 * 86_400
    os.utime(path, (old, old))
    assert jolpica_dump.fetch(junk, tmp_path) == path  # stale, refresh is junk: the old copy
    assert path.read_bytes() == dump_bytes()
