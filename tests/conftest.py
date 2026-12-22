from __future__ import annotations

import gzip
import shutil
from collections.abc import Iterator
from datetime import UTC, datetime, tzinfo
from pathlib import Path

import pytest

from f1p.core.config import Settings, get_settings
from f1p.lake import quality
from f1p.lake.curate_f1db import Curated, curate

FIXTURES = Path(__file__).parent / "fixtures"
NOW = datetime(2026, 10, 14, 12, tzinfo=UTC)  # after the fixture's last race (2026-R17)


class _FixtureClock(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        return NOW.astimezone(tz)


@pytest.fixture(scope="session", autouse=True)
def _quality_clock() -> Iterator[None]:
    """The coverage gate asks which races should have results by today. The fixture stops at
    2026-R17, so the gate reads a clock from that week: otherwise these tests start failing as
    the real season goes on."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(quality, "datetime", _FixtureClock)
        yield


@pytest.fixture(scope="session")
def f1db_fixture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real F1DB subset (2021 + 2026 seasons plus edge-case events), decompressed."""
    dest = tmp_path_factory.mktemp("f1db") / "f1db.db"
    with gzip.open(FIXTURES / "f1db_subset.db.gz", "rb") as fin, dest.open("wb") as fout:
        shutil.copyfileobj(fin, fout)
    return dest


@pytest.fixture(scope="session")
def curated(f1db_fixture: Path) -> Curated:
    return curate(f1db_fixture)


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    """Settings rooted in a temporary directory (and the cached instance reset)."""
    monkeypatch.setenv("F1P_PATHS__ROOT", str(tmp_path))
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()
