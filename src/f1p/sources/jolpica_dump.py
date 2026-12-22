"""Jolpica's bulk database dump (https://api.jolpi.ca/data/dumps/): one ~15 MB zip with every
race lap since 1996, instead of a dozen rate-limited requests per race.

The free dump is published 14 days late, for **non-commercial use**, without a key. It is
cached under ``data/raw/jolpica_dump`` and refreshed when it is older than :data:`MAX_AGE`;
a failed refresh falls back to the cached copy. Races of the last two weeks are not in it yet:
the lap pipeline fetches those one by one, as before.
"""

from __future__ import annotations

import io
import time
import zipfile
from datetime import timedelta
from pathlib import Path

import polars as pl

from f1p.core.logging import get_logger
from f1p.sources.http import FetchError, HttpClient

log = get_logger("sources.jolpica_dump")

URL = "https://api.jolpi.ca/data/dumps/download/delayed/"
FIRST_SEASON = 1996  # the first season with lap times
MAX_AGE = timedelta(days=3)
ATTRIBUTION = "Lap times from the Jolpica-F1 database dump (https://github.com/jolpica/jolpica-f1)."
_PREFIX = "formula_one_"
_NEEDED = ("lap", "sessionentry", "session", "roundentry", "round")


def dump_path(raw_dir: Path) -> Path:
    return raw_dir / "jolpica_dump" / "jolpica-f1-csv.zip"


def _valid(body: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            names = set(z.namelist())
    except zipfile.BadZipFile:
        return False
    return all(f"{_PREFIX}{n}.csv" in names for n in _NEEDED)


def fetch(http: HttpClient, raw_dir: Path, *, max_age: timedelta = MAX_AGE) -> Path | None:
    """The cached dump, refreshed when stale; ``None`` if there is none and it cannot be had."""
    path = dump_path(raw_dir)
    if path.exists() and time.time() - path.stat().st_mtime < max_age.total_seconds():
        return path
    try:
        body = http.get(URL, {"dump_type": "csv"}, use_cache=False, store=False).body
        if not _valid(body):
            raise FetchError(URL, None, "not a Jolpica CSV dump")
    except FetchError as exc:
        log.warning(
            "Jolpica dump unavailable (%s)%s", exc, "; using the old copy" if path.exists() else ""
        )
        return path if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(path)
    return path


def _table(z: zipfile.ZipFile, name: str, columns: dict[str, str]) -> pl.DataFrame:
    """The ``columns`` (file name → output name) of one dump table, as strings."""
    raw = z.read(f"{_PREFIX}{name}.csv")
    df = pl.read_csv(io.BytesIO(raw), columns=list(columns), infer_schema_length=0)
    return df.rename(columns)


def _duration_ms(col: str) -> pl.Expr:
    """``HH:MM:SS.ffffff`` → milliseconds."""
    parts = pl.col(col).str.split(":")
    return (
        (
            parts.list.get(0).cast(pl.Float64) * 3_600_000
            + parts.list.get(1).cast(pl.Float64) * 60_000
            + parts.list.get(2).cast(pl.Float64) * 1000
        )
        .round()
        .cast(pl.Int64)
    )


def race_laps(path: Path) -> pl.DataFrame:
    """Every Grand Prix lap: ``race_date, car_number, lap, lap_ms, position``."""
    with zipfile.ZipFile(path) as z:
        sessions = _table(z, "session", {"id": "session_id", "type": "type", "round_id": "round"})
        rounds = _table(z, "round", {"id": "round", "date": "race_date"})
        entries = _table(
            z,
            "sessionentry",
            {"id": "entry", "session_id": "session_id", "round_entry_id": "round_entry"},
        )
        cars = _table(z, "roundentry", {"id": "round_entry", "car_number": "car_number"})
        laps = _table(
            z,
            "lap",
            {"session_entry_id": "entry", "number": "lap", "position": "position", "time": "time"},
        )
    races = sessions.filter(pl.col("type") == "R").join(rounds, on="round")
    return (
        laps.filter(pl.col("lap").is_not_null() & pl.col("time").is_not_null())
        .join(entries, on="entry")
        .join(races.select("session_id", "race_date"), on="session_id")
        .join(cars, on="round_entry")
        .select(
            pl.col("race_date").str.to_date(),
            "car_number",
            pl.col("lap").cast(pl.Int32),
            _duration_ms("time").alias("lap_ms"),
            pl.col("position").cast(pl.Int32),
        )
        .filter(pl.col("lap_ms") > 0)
        .unique(["race_date", "car_number", "lap"], keep="first")
        .sort("race_date", "car_number", "lap")
    )
